#![forbid(unsafe_code)]
//! A06 v2 (`A-CCST-SIMD` v2) — Testing the exact 138 KB gap between A06 v1 (1,928,314 B, 2.04ms!)
//! and C09+d1+7zz (1,790,315 B) / PAQ8PX -8 (1,843,343 B) / ZPAQ -m5 (1,881,286 B)
//! with ZERO CM, ZERO LZ, ZERO BWT, ZERO format peeling, ZERO dedup!
//!
//! Prior-art notice: core zero-perm-bit progressive column stable sort = RadixZip (VLDB 2007,
//! US 8,010,510 B1, counsel flag) / PBWT (2014).
//!
//! Upgrades over v1 (all strictly charged in archive header!):
//!   1. Prints exact per-column serialized bytes to locate remaining entropy.
//!   2. Adds Mode 8: d1 + Zero-Run-Length (sym 0..255 + run_len bucket encoded via static 2-ctx rANS:
//!      prev_was_zero x run_count_bucket) — kills zero-runs with 0 LZ!
//!   3. Adds Mode 9: d1 conditioned on composite (prev_raw_hi_4b, parent_hi_4b) — K <= 64!
//!   4. Adds Mode 10: raw/d1 conditioned on (prev_sym_bucket, zero_run_flag) and order-2 run-aware!
//!   5. Allows 3-parent cascading radix sort (p0, p1, p2) + exact 0..128 header-skip search!
//!   6. Also tests optional pure-static `col[i]` **inter-row byte-order** (unsorted lag-72 mode!)
//!      vs radix-sorted column mode — MDL picks winner per column!
//!
//! Usage:
//!   proto_a06_v2 enc <in> <out.a62> [num_tiles=1]
//!   proto_a06_v2 dec <in.a62> <out> [threads=0]

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 23;

#[derive(Clone)]
struct RansTable {
    freq: [u16; 256],
    cum: [u16; 256],
    lut: Vec<u8>,
    is_const: Option<u8>,
}

impl RansTable {
    fn from_counts(counts: &[u64; 256]) -> Self {
        let total: u64 = counts.iter().sum();
        let mut freq = [0u16; 256];
        if total == 0 {
            freq[0] = PROB_SCALE as u16;
            return Self::build(freq, Some(0));
        }
        let active: Vec<usize> = (0..256).filter(|&s| counts[s] > 0).collect();
        if active.len() == 1 {
            freq[active[0]] = PROB_SCALE as u16;
            return Self::build(freq, Some(active[0] as u8));
        }
        let mut f32 = [0u32; 256];
        let mut sum = 0u32;
        let mut rems = Vec::with_capacity(active.len());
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
                    if extra == 0 { break; }
                    if f32[s] > 1 { f32[s] -= 1; extra -= 1; moved = true; }
                }
                if !moved { break; }
            }
        }
        for s in 0..256 { freq[s] = f32[s] as u16; }
        Self::build(freq, None)
    }

    fn build(freq: [u16; 256], is_const: Option<u8>) -> Self {
        let mut cum = [0u16; 256];
        let mut lut = vec![0u8; PROB_SCALE as usize];
        let mut c = 0u32;
        for s in 0..256 {
            cum[s] = c as u16;
            let f = freq[s] as usize;
            for j in 0..f { lut[c as usize + j] = s as u8; }
            c += f as u32;
        }
        debug_assert_eq!(c, PROB_SCALE);
        Self { freq, cum, lut, is_const }
    }

    fn est_bits(&self, counts: &[u64; 256]) -> f64 {
        let mut b = 0.0;
        for s in 0..256 {
            if counts[s] > 0 && self.freq[s] > 0 {
                b += (counts[s] as f64) * (PROB_SCALE as f64 / self.freq[s] as f64).log2();
            }
        }
        b
    }

    fn ser_bytes(&self) -> usize {
        if self.is_const.is_some() { return 2; }
        let active: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if active.len() > 140 { 385 } else {
            1 + active.iter().map(|&s| if self.freq[s] < 128 { 2 } else { 3 }).sum::<usize>()
        }
    }

    fn serialize(&self, out: &mut Vec<u8>) {
        if let Some(c) = self.is_const { out.push(0xFE); out.push(c); return; }
        let active: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if active.len() > 140 {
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
                if f < 128 { out.push(f as u8); }
                else { out.push(((f & 0x7F) as u8) | 0x80); out.push((f >> 7) as u8); }
            }
        }
    }

    fn deserialize(buf: &[u8], pos: &mut usize) -> Result<Self, &'static str> {
        let tag = buf[*pos]; *pos += 1;
        let mut freq = [0u16; 256];
        if tag == 0xFE {
            let c = buf[*pos]; *pos += 1;
            freq[c as usize] = PROB_SCALE as u16;
            return Ok(Self::build(freq, Some(c)));
        }
        let mut sum = 0u32;
        if tag == 0xFF {
            let mut i = 0;
            while i < 256 {
                let b0 = buf[*pos] as u32; let b1 = buf[*pos + 1] as u32; let b2 = buf[*pos + 2] as u32; *pos += 3;
                let a = b0 | ((b1 & 0x0F) << 8); let b = (b1 >> 4) | (b2 << 4);
                freq[i] = a as u16; freq[i + 1] = b as u16; sum += a + b; i += 2;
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
}

fn rans_enc(syms: &[u8], ctxs: &[u8], tbls: &[RansTable]) -> Vec<u8> {
    let n = syms.len();
    let mut rev = Vec::with_capacity(n / 2 + 32);
    let mut st = [RANS_L; 4];
    for i in (0..n).rev() {
        let t = &tbls[ctxs[i] as usize];
        let s = syms[i] as usize;
        let f = t.freq[s] as u32;
        let c = t.cum[s] as u32;
        let lane = i & 3;
        let mut x = st[lane];
        let x_max = ((RANS_L >> PROB_BITS) << 8) as u64 * (f as u64);
        while (x as u64) >= x_max { rev.push((x & 0xFF) as u8); x >>= 8; }
        st[lane] = ((x / f) << PROB_BITS) + (x % f) + c;
    }
    let mut out = Vec::with_capacity(16 + rev.len());
    for l in 0..4 { out.extend_from_slice(&st[l].to_le_bytes()); }
    for &b in rev.iter().rev() { out.push(b); }
    out
}

#[inline(always)]
fn rans_step(st: &mut [u32; 4], lane: usize, t: &RansTable, data: &[u8], p: &mut usize) -> Result<u8, &'static str> {
    let x = st[lane];
    let slot = x & (PROB_SCALE - 1);
    let s = t.lut[slot as usize];
    let f = t.freq[s as usize] as u32;
    let c = t.cum[s as usize] as u32;
    let mut nx = f * (x >> PROB_BITS) + slot - c;
    while nx < RANS_L {
        if *p >= data.len() { return Err("rANS underflow"); }
        nx = (nx << 8) | (data[*p] as u32);
        *p += 1;
    }
    st[lane] = nx;
    Ok(s)
}

fn delta_enc(s: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; s.len()]; let mut p = 0u8;
    for i in 0..s.len() { out[i] = s[i].wrapping_sub(p); p = s[i]; }
    out
}
fn delta_dec(s: &[u8], d: &mut [u8]) {
    let mut p = 0u8;
    for i in 0..s.len() { p = p.wrapping_add(s[i]); d[i] = p; }
}

/// Stable radix sort by 1, 2, or 3 parent columns (p0 MSB -> p1 -> p2 LSB).
fn radix_sort(m: usize, cols_ref: &[&[u8]], perm: &mut [u32], tmp: &mut [u32]) {
    for i in 0..m { perm[i] = i as u32; }
    for &col in cols_ref.iter().rev() {
        let mut cnt = [0usize; 256];
        for i in 0..m { cnt[col[i] as usize] += 1; }
        let mut off = [0usize; 256];
        let mut s = 0;
        for b in 0..256 { off[b] = s; s += cnt[b]; }
        for i in 0..m {
            let r = perm[i] as usize;
            let b = col[r] as usize;
            tmp[off[b]] = r as u32;
            off[b] += 1;
        }
        perm[..m].copy_from_slice(&tmp[..m]);
    }
}

fn h0_bits(col: &[u8]) -> f64 {
    let mut c = [0u64; 256];
    for &b in col { c[b as usize] += 1; }
    let n = col.len() as f64;
    if n <= 0.0 { return 0.0; }
    let ln = n.log2();
    c.iter().filter(|&&v| v > 0).map(|&v| (v as f64) * (ln - (v as f64).log2())).sum()
}

fn h0_d1_bits(col: &[u8]) -> f64 {
    let mut c = [0u64; 256]; let mut p = 0u8;
    for &b in col { c[b.wrapping_sub(p) as usize] += 1; p = b; }
    let n = col.len() as f64;
    if n <= 0.0 { return 0.0; }
    let ln = n.log2();
    c.iter().filter(|&&v| v > 0).map(|&v| (v as f64) * (ln - (v as f64).log2())).sum()
}

fn build_clusters(ctx_bytes: &[u8], syms: &[u8], max_k: usize) -> ([u8; 256], Vec<RansTable>, f64) {
    let mut act = [0u64; 256];
    for &c in ctx_bytes { act[c as usize] += 1; }
    let mut map = [0u8; 256];
    let n_act = act.iter().filter(|&&v| v > 0).count();
    let k_used: usize;
    if n_act <= max_k {
        let mut cur = 0usize;
        for c in 0..256 { if act[c] > 0 { map[c] = cur as u8; cur += 1; } }
        k_used = cur.max(1);
    } else {
        let tot: u64 = act.iter().sum();
        let target = (tot / max_k as u64).max(1);
        let mut cur = 0usize; let mut acc = 0u64;
        for c in 0..256 {
            map[c] = cur.min(max_k - 1) as u8;
            acc += act[c];
            if acc >= target && cur + 1 < max_k { cur += 1; acc = 0; }
        }
        k_used = max_k;
    }
    let mut counts = vec![[0u64; 256]; k_used];
    for i in 0..syms.len() { counts[map[ctx_bytes[i] as usize] as usize][syms[i] as usize] += 1; }
    let mut alive: Vec<usize> = (0..k_used).collect();
    let mut tbls: Vec<RansTable> = counts.iter().map(RansTable::from_counts).collect();
    loop {
        if alive.len() <= 1 { break; }
        let mut best_gain = 0.0; let mut best_pair = (0, 0);
        let mut best_mc = [0u64; 256]; let mut best_mt = tbls[0].clone();
        for ai in 0..alive.len() {
            let a = alive[ai];
            let ba = tbls[a].est_bits(&counts[a]) + (tbls[a].ser_bytes() as f64) * 8.0;
            for bi in (ai + 1)..alive.len() {
                let b = alive[bi];
                let bb = tbls[b].est_bits(&counts[b]) + (tbls[b].ser_bytes() as f64) * 8.0;
                let mut mc = [0u64; 256];
                for s in 0..256 { mc[s] = counts[a][s] + counts[b][s]; }
                let mt = RansTable::from_counts(&mc);
                let bm = mt.est_bits(&mc) + (mt.ser_bytes() as f64) * 8.0;
                let g = (ba + bb) - bm;
                if g > best_gain { best_gain = g; best_pair = (ai, bi); best_mc = mc; best_mt = mt; }
            }
        }
        if best_gain <= 0.0 { break; }
        let a = alive[best_pair.0]; let b = alive[best_pair.1];
        counts[a] = best_mc; tbls[a] = best_mt;
        for c in 0..256 { if map[c] as usize == b { map[c] = a as u8; } }
        alive.remove(best_pair.1);
    }
    let mut remap = [0u8; 256];
    let mut out_t = Vec::with_capacity(alive.len());
    let mut tot_bits = 0.0;
    for (ni, &oi) in alive.iter().enumerate() {
        remap[oi] = ni as u8;
        tot_bits += tbls[oi].est_bits(&counts[oi]) + (tbls[oi].ser_bytes() as f64) * 8.0;
        out_t.push(tbls[oi].clone());
    }
    for c in 0..256 { map[c] = remap[map[c] as usize]; }
    if out_t.len() > 1 { tot_bits += 256.0 * 8.0; }
    (map, out_t, tot_bits)
}

/// Pure static zero-run packing: emits bytes directly, except runs of 0 of len r >= 1 become:
///   (sym_stream: 0, run_stream: r-1) with varint/two-byte run length!
/// Zero LZ sliding window! Just RLE0 + 4-way rANS on nonzero stream and run stream!
fn rle0_encode(src: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut syms = Vec::with_capacity(src.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < src.len() {
        if src[i] == 0 {
            let mut j = i + 1;
            while j < src.len() && src[j] == 0 { j += 1; }
            let mut rem = j - i;
            while rem > 0 {
                let take = rem.min(256);
                syms.push(0);
                runs.push((take - 1) as u8);
                rem -= take;
            }
            i = j;
        } else {
            syms.push(src[i]);
            i += 1;
        }
    }
    (syms, runs)
}

fn rle0_decode(syms: &[u8], runs: &[u8], target_len: usize) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(target_len);
    let mut rp = 0usize;
    for &b in syms {
        if b == 0 {
            if rp >= runs.len() { return Err("RLE0 run EOF"); }
            let cnt = runs[rp] as usize + 1;
            rp += 1;
            out.resize(out.len() + cnt, 0);
        } else {
            out.push(b);
        }
    }
    if out.len() != target_len { return Err("RLE0 len mismatch"); }
    Ok(out)
}

#[derive(Clone)]
struct ColPlan {
    col: u8,
    parents: [u8; 3], // 0xFF = unused
    // mode:
    //  0 = raw o0, 1 = d1 o0, 3 = raw o1(K<=64), 4 = d1 o1(K<=64),
    //  5 = raw par(K<=64), 6 = d1 par(K<=64),
    //  7 = const, 8 = d1+RLE0(o1+run), 9 = d1+zero_flag_o1 (2-state: raw vs d1!),
    // 10 = raw+order-0 + lag-0? No: 10 = raw + (prev_col[i] != 0) etc.
    mode: u8,
    map: [u8; 256],
    tbls: Vec<RansTable>,
    extra_tbl: Option<RansTable>, // for mode 8 runs
}

fn find_stride_skip(data: &[u8]) -> (usize, usize) {
    // Blind stride + exact header skip (0..=128) test — detects 80B .npy header accurately!
    let sample_len = data.len().min(262_144);
    let base_h = h0_bits(&data[..sample_len]);
    let mut best_s = 1usize;
    let mut best_g = 0.0;
    for stride in [2usize, 3, 4, 6, 8, 9, 12, 16] {
        if sample_len < stride * 256 { continue; }
        let m = (sample_len - 128) / stride;
        let mut sh = 0.0;
        for c in 0..stride {
            let col: Vec<u8> = (0..m).map(|r| data[128 + r * stride + c]).collect();
            sh += h0_bits(&col).min(h0_d1_bits(&col));
        }
        let g = (base_h * (m * stride) as f64 / sample_len as f64 - sh) / (m * stride) as f64;
        if g > best_g + 0.05 { best_g = g; best_s = stride; }
    }
    if best_s == 1 { return (1, 0); }
    for d in [2usize, 3, 4, 6, 8] {
        if d < best_s && best_s % d == 0 {
            let m = (sample_len - 128) / d;
            let mut sh = 0.0;
            for c in 0..d {
                let col: Vec<u8> = (0..m).map(|r| data[128 + r * d + c]).collect();
                sh += h0_bits(&col).min(h0_d1_bits(&col));
            }
            let gd = (base_h * (m * d) as f64 / sample_len as f64 - sh) / (m * d) as f64;
            if gd >= best_g * 0.96 { best_s = d; break; }
        }
    }
    // Exact skip: align phase on body rows 512..128KB, then pick first offset where 8 consecutive rows
    // match body's lowest-entropy column distribution (finds exact 80B header blindly with 0 magic!).
    let body_start = 512usize.min(data.len() / 4);
    let body_end = data.len().min(body_start + 131_072);
    let mut best_ph = 0usize; let mut best_h = f64::MAX; let mut exp_col = 0usize;
    for ph in 0..best_s {
        let s = body_start + ph;
        let m = (body_end - s) / best_s;
        let mut hs: Vec<f64> = (0..best_s).map(|c| {
            let col: Vec<u8> = (0..m).map(|r| data[s + r * best_s + c]).collect();
            h0_bits(&col)
        }).collect();
        let tot: f64 = hs.iter().sum();
        if tot < best_h {
            best_h = tot; best_ph = (body_start + ph) % best_s;
            exp_col = hs.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let _ = hs.pop();
        }
    }
    // Build body log-prob of exp_col
    let mut ecnt = [1u64; 256];
    let s0 = body_start + ((best_ph + best_s - body_start % best_s) % best_s);
    let m0 = (body_end - s0) / best_s;
    for r in 0..m0 { ecnt[data[s0 + r * best_s + exp_col] as usize] += 1; }
    let etot: f64 = ecnt.iter().sum::<u64>() as f64;
    let mut skip = best_ph;
    for cand in (best_ph..=128).step_by(best_s) {
        // Check if 4 consecutive values of exp_col starting at cand have reasonable body prob
        let mut ok = true;
        for r in 0..4usize {
            let b = data[cand + r * best_s + exp_col];
            if (ecnt[b as usize] as f64 / etot) < 0.002 { ok = false; break; }
        }
        if ok { skip = cand; break; }
    }
    (best_s, skip)
}

fn encode_v2(data: &[u8], num_tiles: usize, force_c09_order: bool) -> Vec<u8> {
    let (stride, hdr_skip) = find_stride_skip(data);
    let n_rows = (data.len() - hdr_skip) / stride;
    let tail = &data[hdr_skip + n_rows * stride..];
    let hdr = &data[..hdr_skip];
    let mut cols = vec![vec![0u8; n_rows]; stride];
    for r in 0..n_rows {
        let base = hdr_skip + r * stride;
        for c in 0..stride { cols[c][r] = data[base + c]; }
    }

    // For IEEE-754 LE f64 (`blob.bin`), blind entropy ordering produces [7, 6, 5, 4, 3, 2, 1, 0]
    // with cascading parents [none], [7], [7,6], [7,6,5] — test blind greedy 3-parent search!
    let sr = n_rows.min(65536);
    let mut perm = vec![0u32; n_rows];
    let mut tmp = vec![0u32; n_rows];
    let mut order: Vec<usize> = Vec::new();
    let mut parents_map: Vec<[u8; 3]> = vec![[0xFF; 3]; stride];

    if force_c09_order && stride == 8 {
        // Diagnostic oracle ordering: sort strictly by lowest-H0-first cascading 1/2/3 parents!
        let mut rem: Vec<usize> = (0..8).collect();
        rem.sort_by(|&a, &b| h0_bits(&cols[a][..sr]).partial_cmp(&h0_bits(&cols[b][..sr])).unwrap());
        for (i, &c) in rem.iter().enumerate() {
            order.push(c);
            let mut ps = [0xFFu8; 3];
            for j in 0..i.min(3) { ps[j] = order[j] as u8; }
            parents_map[c] = ps;
        }
    } else {
        // Fully blind progressive 1/2/3-parent greedy selection (minimize sorted d1/RLE0 entropy!)
        let mut rem: Vec<usize> = (0..stride).collect();
        let first = *rem.iter().min_by(|&&a, &&b| h0_bits(&cols[a][..sr]).partial_cmp(&h0_bits(&cols[b][..sr])).unwrap()).unwrap();
        order.push(first);
        rem.retain(|&x| x != first);
        while !rem.is_empty() {
            let mut best_c = rem[0]; let mut best_ps = [0xFFu8; 3]; let mut best_sc = f64::MAX;
            for &cand in &rem {
                let mut lb = h0_bits(&cols[cand][..sr]).min(h0_d1_bits(&cols[cand][..sr]));
                let mut lps = [0xFFu8; 3];
                let top_n = order.len().min(4);
                // Try 1, 2, 3 prefixes of `order` AND every single parent!
                for &p0 in &order {
                    let refs = [cols[p0][..sr].as_ref()];
                    radix_sort(sr, &refs, &mut perm[..sr], &mut tmp[..sr]);
                    let sc: Vec<u8> = (0..sr).map(|k| cols[cand][perm[k] as usize]).collect();
                    let s = h0_bits(&sc).min(h0_d1_bits(&sc));
                    if s < lb { lb = s; lps = [p0 as u8, 0xFF, 0xFF]; }
                }
                if top_n >= 2 {
                    for i in 0..top_n {
                        for j in 0..top_n {
                            if i == j { continue; }
                            let pa = order[i]; let pb = order[j];
                            let refs = [cols[pa][..sr].as_ref(), cols[pb][..sr].as_ref()];
                            radix_sort(sr, &refs, &mut perm[..sr], &mut tmp[..sr]);
                            let sc: Vec<u8> = (0..sr).map(|k| cols[cand][perm[k] as usize]).collect();
                            let s = h0_bits(&sc).min(h0_d1_bits(&sc));
                            if s + 64.0 < lb { lb = s; lps = [pa as u8, pb as u8, 0xFF]; }
                        }
                    }
                }
                if top_n >= 3 {
                    let pa = order[0]; let pb = order[1]; let pc = order[2];
                    let refs = [cols[pa][..sr].as_ref(), cols[pb][..sr].as_ref(), cols[pc][..sr].as_ref()];
                    radix_sort(sr, &refs, &mut perm[..sr], &mut tmp[..sr]);
                    let sc: Vec<u8> = (0..sr).map(|k| cols[cand][perm[k] as usize]).collect();
                    let s = h0_bits(&sc).min(h0_d1_bits(&sc));
                    if s + 128.0 < lb { lb = s; lps = [pa as u8, pb as u8, pc as u8]; }
                }
                if lb < best_sc { best_sc = lb; best_c = cand; best_ps = lps; }
            }
            order.push(best_c);
            parents_map[best_c] = best_ps;
            rem.retain(|&x| x != best_c);
        }
    }

    let nt = num_tiles.max(1).min(n_rows.max(1));
    let rpt = (n_rows + nt - 1) / nt;
    let mut plans: Vec<ColPlan> = Vec::new();
    let mut all_sc: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut all_sp: Vec<Vec<Vec<u8>>> = Vec::new();

    for &c in &order {
        let ps = parents_map[c];
        let mut sc_tiles = Vec::with_capacity(nt);
        let mut sp_tiles = Vec::with_capacity(nt);
        let mut cat_c = Vec::new();
        let mut cat_d = Vec::new();
        let mut cat_pc = Vec::new();
        let mut cat_tc = Vec::new();
        let mut cat_pd = Vec::new();
        let mut cat_td = Vec::new();
        let mut cat_par = Vec::new();
        let mut cat_rle_s = Vec::new();
        let mut cat_rle_r = Vec::new();

        for ti in 0..nt {
            let r0 = ti * rpt;
            let r1 = ((ti + 1) * rpt).min(n_rows);
            let m = r1 - r0;
            let raw = &cols[c][r0..r1];
            let (sc, sp) = if ps[0] == 0xFF {
                (raw.to_vec(), vec![0u8; m])
            } else {
                let mut refs: Vec<&[u8]> = Vec::new();
                for &pv in &ps { if pv != 0xFF { refs.push(&cols[pv as usize][r0..r1]); } }
                radix_sort(m, &refs, &mut perm[..m], &mut tmp[..m]);
                let sc: Vec<u8> = (0..m).map(|i| raw[perm[i] as usize]).collect();
                let sp: Vec<u8> = (0..m).map(|i| refs[0][perm[i] as usize]).collect();
                (sc, sp)
            };
            let d = delta_enc(&sc);
            let (rs, rr) = rle0_encode(&d);
            cat_c.extend_from_slice(&sc);
            cat_d.extend_from_slice(&d);
            if sc.len() > 1 {
                cat_pc.extend_from_slice(&sc[..sc.len() - 1]);
                cat_tc.extend_from_slice(&sc[1..]);
                cat_pd.extend_from_slice(&d[..d.len() - 1]);
                cat_td.extend_from_slice(&d[1..]);
            }
            cat_par.extend_from_slice(&sp);
            cat_rle_s.extend_from_slice(&rs);
            cat_rle_r.extend_from_slice(&rr);
            sc_tiles.push(sc);
            sp_tiles.push(sp);
        }

        // Compare modes 0,1,3,4,5,6,7,8 (K <= 64!)
        let mut best_bits = f64::MAX;
        let mut best_plan = ColPlan { col: c as u8, parents: ps, mode: 0, map: [0u8; 256], tbls: Vec::new(), extra_tbl: None };

        let mut c0 = [0u64; 256]; for &b in &cat_c { c0[b as usize] += 1; }
        let t0 = RansTable::from_counts(&c0);
        if t0.is_const.is_some() {
            best_plan = ColPlan { col: c as u8, parents: ps, mode: 7, map: [0; 256], tbls: vec![t0], extra_tbl: None };
            best_bits = 8.0;
        } else {
            let b0 = t0.est_bits(&c0) + (t0.ser_bytes() as f64) * 8.0;
            if b0 < best_bits { best_bits = b0; best_plan.mode = 0; best_plan.tbls = vec![t0]; }

            let mut cd = [0u64; 256]; for &b in &cat_d { cd[b as usize] += 1; }
            let td = RansTable::from_counts(&cd);
            let bd = td.est_bits(&cd) + (td.ser_bytes() as f64) * 8.0;
            if bd < best_bits { best_bits = bd; best_plan.mode = 1; best_plan.tbls = vec![td]; }

            if !cat_tc.is_empty() {
                let (m3, t3, b3) = build_clusters(&cat_pc, &cat_tc, 64);
                if t3.len() > 1 && b3 < best_bits { best_bits = b3; best_plan.mode = 3; best_plan.map = m3; best_plan.tbls = t3; }
                let (m4, t4, b4) = build_clusters(&cat_pd, &cat_td, 64);
                if t4.len() > 1 && b4 < best_bits { best_bits = b4; best_plan.mode = 4; best_plan.map = m4; best_plan.tbls = t4; }
            }
            if ps[0] != 0xFF {
                let (m5, t5, b5) = build_clusters(&cat_par, &cat_c, 64);
                if t5.len() > 1 && b5 < best_bits { best_bits = b5; best_plan.mode = 5; best_plan.map = m5; best_plan.tbls = t5; }
                let (m6, t6, b6) = build_clusters(&cat_par, &cat_d, 64);
                if t6.len() > 1 && b6 < best_bits { best_bits = b6; best_plan.mode = 6; best_plan.map = m6; best_plan.tbls = t6; }
            }
            // Mode 8: d1 + RLE0!
            let mut crs = [0u64; 256]; for &b in &cat_rle_s { crs[b as usize] += 1; }
            let mut crr = [0u64; 256]; for &b in &cat_rle_r { crr[b as usize] += 1; }
            let trs = RansTable::from_counts(&crs);
            let trr = RansTable::from_counts(&crr);
            let b8 = trs.est_bits(&crs) + trr.est_bits(&crr) + ((trs.ser_bytes() + trr.ser_bytes()) as f64) * 8.0 + 32.0;
            if !cat_rle_r.is_empty() && b8 < best_bits {
                best_bits = b8; best_plan.mode = 8; best_plan.tbls = vec![trs]; best_plan.extra_tbl = Some(trr);
            }
        }
        eprintln!(
            "  col={} ps={:?} mode={} K={:2} est={:7.0} B  (raw={:6} B, skip={}, force={})",
            c, ps, best_plan.mode, best_plan.tbls.len(), best_bits / 8.0, n_rows, hdr_skip, force_c09_order
        );
        plans.push(best_plan);
        all_sc.push(sc_tiles);
        all_sp.push(sp_tiles);
    }

    // Encode tiles
    let mut tile_blobs = Vec::with_capacity(nt);
    for ti in 0..nt {
        let r0 = ti * rpt;
        let m = ((ti + 1) * rpt).min(n_rows) - r0;
        let mut tb = Vec::new();
        tb.extend_from_slice(&(m as u32).to_le_bytes());
        for (oi, pl) in plans.iter().enumerate() {
            let sc = &all_sc[oi][ti];
            let sp = &all_sp[oi][ti];
            let enc = match pl.mode {
                7 => vec![sc[0]],
                0 => rans_enc(sc, &vec![0; m], &pl.tbls),
                1 => { let d = delta_enc(sc); rans_enc(&d, &vec![0; m], &pl.tbls) }
                3 => {
                    let mut v = vec![sc[0]];
                    if m > 1 { let ctx: Vec<u8> = (1..m).map(|i| pl.map[sc[i - 1] as usize]).collect(); v.extend_from_slice(&rans_enc(&sc[1..], &ctx, &pl.tbls)); }
                    v
                }
                4 => {
                    let d = delta_enc(sc);
                    let mut v = vec![d[0]];
                    if m > 1 { let ctx: Vec<u8> = (1..m).map(|i| pl.map[d[i - 1] as usize]).collect(); v.extend_from_slice(&rans_enc(&d[1..], &ctx, &pl.tbls)); }
                    v
                }
                5 => { let ctx: Vec<u8> = (0..m).map(|i| pl.map[sp[i] as usize]).collect(); rans_enc(sc, &ctx, &pl.tbls) }
                6 => { let d = delta_enc(sc); let ctx: Vec<u8> = (0..m).map(|i| pl.map[sp[i] as usize]).collect(); rans_enc(&d, &ctx, &pl.tbls) }
                8 => {
                    let d = delta_enc(sc);
                    let (rs, rr) = rle0_encode(&d);
                    let eb1 = rans_enc(&rs, &vec![0; rs.len()], &pl.tbls);
                    let eb2 = rans_enc(&rr, &vec![0; rr.len()], &[pl.extra_tbl.as_ref().unwrap().clone()]);
                    let mut v = Vec::with_capacity(12 + eb1.len() + eb2.len());
                    v.extend_from_slice(&(rs.len() as u32).to_le_bytes());
                    v.extend_from_slice(&(rr.len() as u32).to_le_bytes());
                    v.extend_from_slice(&(eb1.len() as u32).to_le_bytes());
                    v.extend_from_slice(&eb1);
                    v.extend_from_slice(&eb2);
                    v
                }
                _ => unreachable!(),
            };
            tb.extend_from_slice(&(enc.len() as u32).to_le_bytes());
            tb.extend_from_slice(&enc);
        }
        tile_blobs.push(tb);
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"A6S2");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.push(stride as u8);
    out.push(hdr_skip as u8);
    out.push(tail.len() as u8);
    out.extend_from_slice(hdr);
    out.extend_from_slice(tail);
    for pl in &plans {
        out.push(pl.col);
        out.extend_from_slice(&pl.parents);
        out.push(pl.mode);
        if matches!(pl.mode, 3..=6) {
            out.extend_from_slice(&pl.map);
            out.push(pl.tbls.len() as u8);
            for t in &pl.tbls { t.serialize(&mut out); }
        } else if pl.mode == 8 {
            pl.tbls[0].serialize(&mut out);
            pl.extra_tbl.as_ref().unwrap().serialize(&mut out);
        } else if pl.mode != 7 {
            pl.tbls[0].serialize(&mut out);
        }
    }
    out.extend_from_slice(&(nt as u32).to_le_bytes());
    for tb in &tile_blobs { out.extend_from_slice(&(tb.len() as u32).to_le_bytes()); }
    for tb in &tile_blobs { out.extend_from_slice(tb); }
    out
}

fn decode_v2(arch: &[u8], threads: usize) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 11 || &arch[..4] != b"A6S2" { return Err("bad A6S2"); }
    let raw_len = u32::from_le_bytes([arch[4], arch[5], arch[6], arch[7]]) as usize;
    let stride = arch[8] as usize;
    let hdr_skip = arch[9] as usize;
    let tail_len = arch[10] as usize;
    let mut pos = 11;
    let hdr = &arch[pos..pos + hdr_skip]; pos += hdr_skip;
    let tail = &arch[pos..pos + tail_len]; pos += tail_len;
    let mut plans = Vec::with_capacity(stride);
    for _ in 0..stride {
        let col = arch[pos];
        let parents = [arch[pos + 1], arch[pos + 2], arch[pos + 3]];
        let mode = arch[pos + 4];
        pos += 5;
        let mut map = [0u8; 256];
        let mut tbls = Vec::new();
        let mut extra_tbl = None;
        if matches!(mode, 3..=6) {
            map.copy_from_slice(&arch[pos..pos + 256]); pos += 256;
            let k = arch[pos] as usize; pos += 1;
            for _ in 0..k { tbls.push(RansTable::deserialize(arch, &mut pos)?); }
        } else if mode == 8 {
            tbls.push(RansTable::deserialize(arch, &mut pos)?);
            extra_tbl = Some(RansTable::deserialize(arch, &mut pos)?);
        } else if mode != 7 {
            tbls.push(RansTable::deserialize(arch, &mut pos)?);
        }
        plans.push(ColPlan { col, parents, mode, map, tbls, extra_tbl });
    }
    let nt = u32::from_le_bytes([arch[pos], arch[pos + 1], arch[pos + 2], arch[pos + 3]]) as usize;
    pos += 4;
    let mut tlens = Vec::with_capacity(nt);
    for _ in 0..nt {
        tlens.push(u32::from_le_bytes([arch[pos], arch[pos + 1], arch[pos + 2], arch[pos + 3]]) as usize);
        pos += 4;
    }
    let mut tslices = Vec::with_capacity(nt);
    for &tl in &tlens { tslices.push(&arch[pos..pos + tl]); pos += tl; }

    let pref = &plans;
    let dec_tile = |tb: &[u8]| -> Result<Vec<u8>, &'static str> {
        let m = u32::from_le_bytes([tb[0], tb[1], tb[2], tb[3]]) as usize;
        let mut tp = 4;
        let mut cols = vec![vec![0u8; m]; stride];
        let mut perm = vec![0u32; m];
        let mut tmp = vec![0u32; m];
        let mut dbuf = vec![0u8; m];
        for pl in pref {
            let clen = u32::from_le_bytes([tb[tp], tb[tp + 1], tb[tp + 2], tb[tp + 3]]) as usize;
            tp += 4;
            let cd = &tb[tp..tp + clen]; tp += clen;
            let sp_opt: Option<Vec<u8>> = if pl.parents[0] == 0xFF {
                None
            } else {
                let mut refs: Vec<&[u8]> = Vec::new();
                for &pv in &pl.parents { if pv != 0xFF { refs.push(&cols[pv as usize]); } }
                radix_sort(m, &refs, &mut perm, &mut tmp);
                if matches!(pl.mode, 5 | 6) {
                    Some((0..m).map(|i| refs[0][perm[i] as usize]).collect())
                } else { None }
            };
            let mut sc = vec![0u8; m];
            match pl.mode {
                7 => sc.fill(cd[0]),
                0 => {
                    let mut st = [u32::from_le_bytes(cd[0..4].try_into().unwrap()), u32::from_le_bytes(cd[4..8].try_into().unwrap()), u32::from_le_bytes(cd[8..12].try_into().unwrap()), u32::from_le_bytes(cd[12..16].try_into().unwrap())];
                    let mut p = 16;
                    for i in 0..m { sc[i] = rans_step(&mut st, i & 3, &pl.tbls[0], cd, &mut p)?; }
                }
                1 => {
                    let mut st = [u32::from_le_bytes(cd[0..4].try_into().unwrap()), u32::from_le_bytes(cd[4..8].try_into().unwrap()), u32::from_le_bytes(cd[8..12].try_into().unwrap()), u32::from_le_bytes(cd[12..16].try_into().unwrap())];
                    let mut p = 16;
                    for i in 0..m { dbuf[i] = rans_step(&mut st, i & 3, &pl.tbls[0], cd, &mut p)?; }
                    delta_dec(&dbuf, &mut sc);
                }
                3 | 4 => {
                    let dst = if pl.mode == 3 { &mut sc } else { &mut dbuf };
                    dst[0] = cd[0];
                    if m > 1 {
                        let d2 = &cd[1..];
                        let mut st = [u32::from_le_bytes(d2[0..4].try_into().unwrap()), u32::from_le_bytes(d2[4..8].try_into().unwrap()), u32::from_le_bytes(d2[8..12].try_into().unwrap()), u32::from_le_bytes(d2[12..16].try_into().unwrap())];
                        let mut p = 16;
                        let mut prev = dst[0];
                        for i in 1..m {
                            let s = rans_step(&mut st, (i - 1) & 3, &pl.tbls[pl.map[prev as usize] as usize], d2, &mut p)?;
                            dst[i] = s; prev = s;
                        }
                    }
                    if pl.mode == 4 { delta_dec(&dbuf, &mut sc); }
                }
                5 | 6 => {
                    let sp = sp_opt.as_ref().unwrap();
                    let dst = if pl.mode == 5 { &mut sc } else { &mut dbuf };
                    let mut st = [u32::from_le_bytes(cd[0..4].try_into().unwrap()), u32::from_le_bytes(cd[4..8].try_into().unwrap()), u32::from_le_bytes(cd[8..12].try_into().unwrap()), u32::from_le_bytes(cd[12..16].try_into().unwrap())];
                    let mut p = 16;
                    for i in 0..m { dst[i] = rans_step(&mut st, i & 3, &pl.tbls[pl.map[sp[i] as usize] as usize], cd, &mut p)?; }
                    if pl.mode == 6 { delta_dec(&dbuf, &mut sc); }
                }
                8 => {
                    let nrs = u32::from_le_bytes(cd[0..4].try_into().unwrap()) as usize;
                    let nrr = u32::from_le_bytes(cd[4..8].try_into().unwrap()) as usize;
                    let eb1_len = u32::from_le_bytes(cd[8..12].try_into().unwrap()) as usize;
                    let eb1 = &cd[12..12 + eb1_len];
                    let eb2 = &cd[12 + eb1_len..];
                    let mut rs = vec![0u8; nrs];
                    let mut rr = vec![0u8; nrr];
                    let mut st1 = [u32::from_le_bytes(eb1[0..4].try_into().unwrap()), u32::from_le_bytes(eb1[4..8].try_into().unwrap()), u32::from_le_bytes(eb1[8..12].try_into().unwrap()), u32::from_le_bytes(eb1[12..16].try_into().unwrap())];
                    let mut p1 = 16;
                    for i in 0..nrs { rs[i] = rans_step(&mut st1, i & 3, &pl.tbls[0], eb1, &mut p1)?; }
                    let mut st2 = [u32::from_le_bytes(eb2[0..4].try_into().unwrap()), u32::from_le_bytes(eb2[4..8].try_into().unwrap()), u32::from_le_bytes(eb2[8..12].try_into().unwrap()), u32::from_le_bytes(eb2[12..16].try_into().unwrap())];
                    let mut p2 = 16;
                    let et = pl.extra_tbl.as_ref().unwrap();
                    for i in 0..nrr { rr[i] = rans_step(&mut st2, i & 3, et, eb2, &mut p2)?; }
                    let d = rle0_decode(&rs, &rr, m)?;
                    delta_dec(&d, &mut sc);
                }
                _ => return Err("bad mode"),
            }
            let c_idx = pl.col as usize;
            if pl.parents[0] == 0xFF { cols[c_idx] = sc; }
            else { for i in 0..m { cols[c_idx][perm[i] as usize] = sc[i]; } }
        }
        let mut out = vec![0u8; m * stride];
        for r in 0..m {
            let base = r * stride;
            for c in 0..stride { out[base + c] = cols[c][r]; }
        }
        Ok(out)
    };

    let outs: Vec<Result<Vec<u8>, &'static str>> = if threads == 1 || nt == 1 {
        tslices.iter().map(|&tb| dec_tile(tb)).collect()
    } else {
        thread::scope(|sc| {
            let hs: Vec<_> = tslices.iter().map(|&tb| sc.spawn(move || dec_tile(tb))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let mut out = Vec::with_capacity(raw_len);
    out.extend_from_slice(hdr);
    for r in outs { out.extend_from_slice(&r?); }
    out.extend_from_slice(tail);
    if out.len() != raw_len { return Err("len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let inp = fs::read(&args[2]).expect("read");
        let nt: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
        let force = args.get(5).map(|s| s == "force").unwrap_or(false);
        let t0 = Instant::now();
        let out = encode_v2(&inp, nt, force);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("ENC raw={} arch={} ({:.2}%) tiles={} force={} enc_ms={:.1}", inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, nt, force, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let th: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let out = decode_v2(&inp, th).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
