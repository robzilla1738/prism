#![forbid(unsafe_code)]
//! A06 (`A-CCST-SIMD`) Standalone Zero-Dep Rust Prototype (#251).
//!
//! Prior-art notice: Core zero-permutation-bit progressive column stable sort
//! is prior art (RadixZip, Vo & Manku VLDB 2007, US 8,010,510 B1; PBWT, Durbin 2014).
//! This prototype evaluates the ASYMMETRIC FAST-PARALLEL architecture:
//!   - Blind stride + header-skip + entropy-order sigma + sparse parent search
//!   - Independent M-row tiles decoded in parallel via std::thread::scope
//!   - 4-way interleaved static 32-bit rANS (M=4096, O(1) LUT decode, ZERO CM/LZ/BWT!)
//!   - Compact shared cross-tile frequency tables + MDL mode selection per column:
//!       0: raw, 1: d1, 2: d1 + 2-state (prev==0 vs prev!=0) rANS,
//!       3: raw + K-ctx static rANS (grouped by prev byte), 4: const byte,
//!       5: d1 + 2-state zero-run RLE (sym 256=runlen? No: zero-run pack into rANS!)
//!       6: raw + (parent-byte >> 4) 16-bucket static rANS (or merged K-bucket!)
//!
//! Usage:
//!   proto_a06_rans enc <in_file> <out.a6s> [num_tiles=1]
//!   proto_a06_rans dec <in.a6s> <out_file> [threads=0]

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 23; // 8,388,608

#[derive(Clone)]
struct RansTable {
    freq: [u16; 256],
    cum: [u16; 256],
    // O(1) decode lookup: maps slot in 0..4096 -> symbol byte
    lut_sym: Vec<u8>,
}

impl RansTable {
    fn from_counts(counts: &[u64; 256]) -> (Self, Option<u8>) {
        let total: u64 = counts.iter().sum();
        if total == 0 {
            let mut freq = [0u16; 256];
            freq[0] = PROB_SCALE as u16;
            return (Self::build(freq), Some(0));
        }
        let active: Vec<usize> = (0..256).filter(|&s| counts[s] > 0).collect();
        if active.len() == 1 {
            let mut freq = [0u16; 256];
            freq[active[0]] = PROB_SCALE as u16;
            return (Self::build(freq), Some(active[0] as u8));
        }
        // Deterministic proportional scaling with >=1 per active symbol, sum == 4096.
        let mut freq = [0u32; 256];
        let mut sum: u32 = 0;
        let mut rems: Vec<(u64, usize)> = Vec::with_capacity(active.len());
        for &s in &active {
            let num = (counts[s] as u128) * (PROB_SCALE as u128);
            let q = (num / total as u128) as u32;
            let r = (num % total as u128) as u64;
            let v = q.max(1);
            freq[s] = v;
            sum += v;
            rems.push((r, s));
        }
        if sum < PROB_SCALE {
            rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut need = PROB_SCALE - sum;
            let mut i = 0;
            while need > 0 {
                let s = rems[i % rems.len()].1;
                freq[s] += 1;
                need -= 1;
                i += 1;
            }
        } else if sum > PROB_SCALE {
            let mut extra = sum - PROB_SCALE;
            // Subtract from largest frequencies while keeping >= 1
            let mut order: Vec<usize> = active.clone();
            order.sort_unstable_by(|&a, &b| freq[b].cmp(&freq[a]).then(a.cmp(&b)));
            while extra > 0 {
                let mut moved = false;
                for &s in &order {
                    if extra == 0 {
                        break;
                    }
                    if freq[s] > 1 {
                        freq[s] -= 1;
                        extra -= 1;
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
        }
        let mut f16 = [0u16; 256];
        for s in 0..256 {
            f16[s] = freq[s] as u16;
        }
        (Self::build(f16), None)
    }

    fn build(freq: [u16; 256]) -> Self {
        let mut cum = [0u16; 256];
        let mut lut_sym = vec![0u8; PROB_SCALE as usize];
        let mut c: u32 = 0;
        for s in 0..256 {
            cum[s] = c as u16;
            let f = freq[s] as usize;
            for j in 0..f {
                lut_sym[c as usize + j] = s as u8;
            }
            c += f as u32;
        }
        debug_assert_eq!(c, PROB_SCALE);
        Self { freq, cum, lut_sym }
    }

    fn serialize(&self, out: &mut Vec<u8>) {
        // Sparse encoding: count (u8, 0 means 256), then (sym, varint(freq))
        let active: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if active.len() == 256 {
            // Dense 12-bit packing: 2 entries per 3 bytes = 384 B (compact!)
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

    fn deserialize(buf: &[u8], pos: &mut usize) -> Result<Self, &'static str> {
        if *pos >= buf.len() {
            return Err("EOF reading RansTable");
        }
        let tag = buf[*pos];
        *pos += 1;
        let mut freq = [0u16; 256];
        let mut sum: u32 = 0;
        if tag == 0xFF {
            if *pos + 384 > buf.len() {
                return Err("EOF dense RansTable");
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
                    return Err("EOF sparse RansTable");
                }
                let s = buf[*pos] as usize;
                *pos += 1;
                let lo = buf[*pos] as u16;
                *pos += 1;
                let f = if (lo & 0x80) != 0 {
                    if *pos >= buf.len() {
                        return Err("EOF sparse freq hi");
                    }
                    let hi = buf[*pos] as u16;
                    *pos += 1;
                    (lo & 0x7F) | (hi << 7)
                } else {
                    lo
                };
                freq[s] = f;
                sum += f as u32;
            }
        }
        if sum != PROB_SCALE {
            return Err("RansTable Kraft sum != 4096");
        }
        Ok(Self::build(freq))
    }

    fn est_bits(&self, counts: &[u64; 256]) -> f64 {
        let mut bits = 0.0f64;
        for s in 0..256 {
            if counts[s] > 0 && self.freq[s] > 0 {
                bits += (counts[s] as f64) * (PROB_SCALE as f64 / self.freq[s] as f64).log2();
            }
        }
        bits
    }

    fn serialized_bytes(&self) -> usize {
        let active: Vec<usize> = (0..256).filter(|&s| self.freq[s] > 0).collect();
        if active.len() == 256 {
            385
        } else {
            1 + active.iter().map(|&s| if self.freq[s] < 128 { 2 } else { 3 }).sum::<usize>()
        }
    }
}

/// 4-way interleaved static 32-bit rANS encoder over symbol sequence + per-symbol table ID.
fn rans_encode_4way_ctx(syms: &[u8], ctxs: &[u8], tables: &[RansTable]) -> Vec<u8> {
    let n = syms.len();
    let mut rev_bytes: Vec<u8> = Vec::with_capacity(n / 2 + 64);
    let mut st = [RANS_L; 4];
    for i in (0..n).rev() {
        let lane = i & 3;
        let t = &tables[ctxs[i] as usize];
        let s = syms[i] as usize;
        let f = t.freq[s] as u32;
        let c = t.cum[s] as u32;
        let mut x = st[lane];
        // Handle f == 4096 safely via u64 comparison; guard f == 0 loudly!
        assert!(f > 0, "rans_encode_4way_ctx unseen sym={} ctx={}", s, ctxs[i]);
        let x_max = ((RANS_L >> PROB_BITS) << 8) as u64 * (f as u64);
        while (x as u64) >= x_max {
            rev_bytes.push((x & 0xFF) as u8);
            x >>= 8;
        }
        st[lane] = ((x / f) << PROB_BITS) + (x % f) + c;
    }
    let mut out = Vec::with_capacity(16 + rev_bytes.len());
    for lane in 0..4 {
        out.extend_from_slice(&st[lane].to_le_bytes());
    }
    for &b in rev_bytes.iter().rev() {
        out.push(b);
    }
    out
}

#[inline(always)]
fn rans_decode_4way_single(data: &[u8], n: usize, table: &RansTable, out: &mut [u8]) -> Result<(), &'static str> {
    if data.len() < 16 {
        return Err("EOF rANS states");
    }
    let mut st = [
        u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
        u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
        u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
    ];
    let mut p = 16usize;
    let mask = PROB_SCALE - 1;
    let len = data.len();
    for i in 0..n {
        let lane = i & 3;
        let x = st[lane];
        let slot = x & mask;
        let s = table.lut_sym[slot as usize];
        out[i] = s;
        let f = table.freq[s as usize] as u32;
        let c = table.cum[s as usize] as u32;
        let mut nx = f * (x >> PROB_BITS) + slot - c;
        while nx < RANS_L {
            if p >= len {
                return Err("rANS bitstream underflow");
            }
            nx = (nx << 8) | (data[p] as u32);
            p += 1;
        }
        st[lane] = nx;
    }
    Ok(())
}

/// Fast 4-way interleaved static rANS decode where ctx[i] depends strictly on already-decoded `out[i-1]`!
/// Byte 0 is stored verbatim at `data[0]` so every tile starts with an exact known `prev` (zero unseen `(0, sym)` pairs!).
fn rans_decode_4way_o1(data: &[u8], n: usize, tables: &[RansTable], map: &[u8; 256], out: &mut [u8]) -> Result<(), &'static str> {
    if n == 0 {
        return Ok(());
    }
    if data.len() < 1 {
        return Err("EOF rANS o1 first byte");
    }
    out[0] = data[0];
    if n == 1 {
        return Ok(());
    }
    let data = &data[1..];
    if data.len() < 16 {
        return Err("EOF rANS o1 states");
    }
    let mut st = [
        u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
        u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
        u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
    ];
    let mut p = 16usize;
    let mask = PROB_SCALE - 1;
    let len = data.len();
    let mut prev: u8 = out[0];
    for i in 1..n {
        let lane = (i - 1) & 3;
        let t = &tables[map[prev as usize] as usize];
        let x = st[lane];
        let slot = x & mask;
        let s = t.lut_sym[slot as usize];
        out[i] = s;
        prev = s;
        let f = t.freq[s as usize] as u32;
        let c = t.cum[s as usize] as u32;
        let mut nx = f * (x >> PROB_BITS) + slot - c;
        while nx < RANS_L {
            if p >= len {
                return Err("rANS o1 bitstream underflow");
            }
            nx = (nx << 8) | (data[p] as u32);
            p += 1;
        }
        st[lane] = nx;
    }
    Ok(())
}

/// Fast 4-way interleaved static rANS decode where ctx[i] depends on already-decoded `parent[i]`!
fn rans_decode_4way_parent(data: &[u8], n: usize, tables: &[RansTable], map: &[u8; 256], parent: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    if data.len() < 16 {
        return Err("EOF rANS parent states");
    }
    let mut st = [
        u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
        u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
        u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
    ];
    let mut p = 16usize;
    let mask = PROB_SCALE - 1;
    let len = data.len();
    for i in 0..n {
        let lane = i & 3;
        let t = &tables[map[parent[i] as usize] as usize];
        let x = st[lane];
        let slot = x & mask;
        let s = t.lut_sym[slot as usize];
        out[i] = s;
        let f = t.freq[s as usize] as u32;
        let c = t.cum[s as usize] as u32;
        let mut nx = f * (x >> PROB_BITS) + slot - c;
        while nx < RANS_L {
            if p >= len {
                return Err("rANS parent bitstream underflow");
            }
            nx = (nx << 8) | (data[p] as u32);
            p += 1;
        }
        st[lane] = nx;
    }
    Ok(())
}

fn delta_encode(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    let mut p = 0u8;
    for i in 0..src.len() {
        out[i] = src[i].wrapping_sub(p);
        p = src[i];
    }
    out
}

fn delta_decode(src: &[u8], dst: &mut [u8]) {
    let mut p = 0u8;
    for i in 0..src.len() {
        p = p.wrapping_add(src[i]);
        dst[i] = p;
    }
}

fn xor_encode(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    let mut p = 0u8;
    for i in 0..src.len() {
        out[i] = src[i] ^ p;
        p = src[i];
    }
    out
}

fn xor_decode(src: &[u8], dst: &mut [u8]) {
    let mut p = 0u8;
    for i in 0..src.len() {
        p ^= src[i];
        dst[i] = p;
    }
}

/// Stable counting sort permutation of 0..m by single key column `k0` (or composite `(k0, k1)`).
fn stable_sort_perm(m: usize, k0: &[u8], k1: Option<&[u8]>, perm: &mut [u32], tmp: &mut [u32]) {
    if let Some(c1) = k1 {
        // Radix: first sort by k1 (LSB), then stably by k0 (MSB)
        let mut cnt = [0usize; 256];
        for i in 0..m {
            cnt[c1[i] as usize] += 1;
        }
        let mut off = [0usize; 256];
        let mut s = 0usize;
        for b in 0..256 {
            off[b] = s;
            s += cnt[b];
        }
        for i in 0..m {
            let b = c1[i] as usize;
            tmp[off[b]] = i as u32;
            off[b] += 1;
        }
        let mut cnt2 = [0usize; 256];
        for i in 0..m {
            cnt2[k0[i] as usize] += 1;
        }
        let mut off2 = [0usize; 256];
        let mut s2 = 0usize;
        for b in 0..256 {
            off2[b] = s2;
            s2 += cnt2[b];
        }
        for i in 0..m {
            let r = tmp[i] as usize;
            let b = k0[r] as usize;
            perm[off2[b]] = r as u32;
            off2[b] += 1;
        }
    } else {
        let mut cnt = [0usize; 256];
        for i in 0..m {
            cnt[k0[i] as usize] += 1;
        }
        let mut off = [0usize; 256];
        let mut s = 0usize;
        for b in 0..256 {
            off[b] = s;
            s += cnt[b];
        }
        for i in 0..m {
            let b = k0[i] as usize;
            perm[off[b]] = i as u32;
            off[b] += 1;
        }
    }
}

/// Conditional entropy H(col | prev) in bits (lower is better).
fn cond_h_bits(col: &[u8], prev: &[u8]) -> f64 {
    let mut joint = vec![0u32; 65536];
    let mut pcnt = [0u32; 256];
    let m = col.len();
    for i in 0..m {
        let p = prev[i] as usize;
        pcnt[p] += 1;
        joint[(p << 8) | col[i] as usize] += 1;
    }
    let mut bits = 0.0f64;
    for p in 0..256 {
        let tot = pcnt[p];
        if tot == 0 {
            continue;
        }
        let lt = (tot as f64).log2();
        let base = p << 8;
        for c in 0..256 {
            let v = joint[base + c];
            if v > 0 {
                bits += (v as f64) * (lt - (v as f64).log2());
            }
        }
    }
    bits
}

fn h0_bits(col: &[u8]) -> f64 {
    let mut cnt = [0u64; 256];
    for &b in col {
        cnt[b as usize] += 1;
    }
    let n = col.len() as f64;
    if n <= 0.0 {
        return 0.0;
    }
    let ln = n.log2();
    let mut bits = 0.0;
    for &c in &cnt {
        if c > 0 {
            bits += (c as f64) * (ln - (c as f64).log2());
        }
    }
    bits
}

fn h0_d1_bits(col: &[u8]) -> f64 {
    let mut cnt = [0u64; 256];
    let mut p = 0u8;
    for &b in col {
        cnt[b.wrapping_sub(p) as usize] += 1;
        p = b;
    }
    let n = col.len() as f64;
    if n <= 0.0 {
        return 0.0;
    }
    let ln = n.log2();
    let mut bits = 0.0;
    for &c in &cnt {
        if c > 0 {
            bits += (c as f64) * (ln - (c as f64).log2());
        }
    }
    bits
}

#[derive(Clone)]
struct ColPlan {
    col_idx: u8,
    p0: u8, // 0xFF = unsorted
    p1: u8, // 0xFF = single parent
    // mode:
    //   0 = raw + o0 rANS
    //   1 = d1  + o0 rANS
    //   2 = xor + o0 rANS
    //   3 = raw + o1 K<=16-bucket static rANS
    //   4 = d1  + o1 K<=16-bucket static rANS
    //   5 = raw + parent-byte K<=16-bucket static rANS (uses p0!)
    //   6 = d1  + parent-byte K<=16-bucket static rANS (uses p0!)
    //   7 = raw + 1-byte const
    mode: u8,
    map: [u8; 256], // maps prev/parent byte -> table id in 0..k-1
    tables: Vec<RansTable>,
}

/// Greedily cluster 256 context rows into K <= max_k static rANS tables by entropy merging.
fn build_ctx_clusters(ctx_bytes: &[u8], syms: &[u8], max_k: usize) -> ([u8; 256], Vec<RansTable>, f64) {
    // Initial: group by (ctx >> 4) up to 16 buckets? Even smarter: start from active ctxs
    // merged down to <= max_k via exact greedy KL-loss merge (on 256 ctxs, fast!).
    let mut active_cnt = [0u64; 256];
    for &c in ctx_bytes {
        active_cnt[c as usize] += 1;
    }
    // Start with up to 16 coarse bins by ctx>>4 if > 48 active ctxs, else each active ctx!
    let mut counts = vec![[0u64; 256]; max_k.max(1)];
    let mut map = [0u8; 256];
    let n_active = active_cnt.iter().filter(|&&v| v > 0).count();
    let k_used: usize;
    if n_active <= max_k {
        let mut cur = 0usize;
        for c in 0..256 {
            if active_cnt[c] > 0 {
                map[c] = cur as u8;
                cur += 1;
            }
        }
        k_used = cur.max(1);
    } else {
        // Assign initial 16 buckets evenly by quantile of active ctx bytes (preserves numeric continuity!)
        let tot: u64 = active_cnt.iter().sum();
        let target = (tot / max_k as u64).max(1);
        let mut cur = 0usize;
        let mut acc = 0u64;
        for c in 0..256 {
            map[c] = cur.min(max_k - 1) as u8;
            acc += active_cnt[c];
            if acc >= target && cur + 1 < max_k {
                cur += 1;
                acc = 0;
            }
        }
        k_used = max_k;
    }
    for i in 0..syms.len() {
        counts[map[ctx_bytes[i] as usize] as usize][syms[i] as usize] += 1;
    }
    // Merge any pair (a, b) if merging saves table header bits > entropy loss!
    let mut alive: Vec<usize> = (0..k_used).collect();
    let mut tables: Vec<RansTable> = counts[..k_used].iter().map(|c| RansTable::from_counts(c).0).collect();
    loop {
        if alive.len() <= 1 {
            break;
        }
        let mut best_gain = 0.0f64;
        let mut best_pair = (0usize, 0usize);
        let mut best_merged = [0u64; 256];
        let mut best_tbl = tables[0].clone();
        for ai in 0..alive.len() {
            let a = alive[ai];
            let ba = tables[a].est_bits(&counts[a]) + (tables[a].serialized_bytes() as f64) * 8.0;
            for bi in (ai + 1)..alive.len() {
                let b = alive[bi];
                let bb = tables[b].est_bits(&counts[b]) + (tables[b].serialized_bytes() as f64) * 8.0;
                let mut mc = [0u64; 256];
                for s in 0..256 {
                    mc[s] = counts[a][s] + counts[b][s];
                }
                let (mt, _) = RansTable::from_counts(&mc);
                let bm = mt.est_bits(&mc) + (mt.serialized_bytes() as f64) * 8.0;
                let gain = (ba + bb) - bm;
                if gain > best_gain {
                    best_gain = gain;
                    best_pair = (ai, bi);
                    best_merged = mc;
                    best_tbl = mt;
                }
            }
        }
        if best_gain <= 0.0 {
            break;
        }
        let a = alive[best_pair.0];
        let b = alive[best_pair.1];
        counts[a] = best_merged;
        tables[a] = best_tbl;
        for c in 0..256 {
            if map[c] as usize == b {
                map[c] = a as u8;
            }
        }
        alive.remove(best_pair.1);
    }
    // Compact IDs 0..alive.len()
    let mut remap = [0u8; 256];
    let mut final_tbls = Vec::with_capacity(alive.len());
    let mut total_bits = 0.0f64;
    for (ni, &oi) in alive.iter().enumerate() {
        remap[oi] = ni as u8;
        total_bits += tables[oi].est_bits(&counts[oi]) + (tables[oi].serialized_bytes() as f64) * 8.0;
        final_tbls.push(tables[oi].clone());
    }
    for c in 0..256 {
        map[c] = remap[map[c] as usize];
    }
    // Add map cost (256B raw -> ~128B if <=16 buckets; charge 256B flat when k>1 for honesty!)
    if final_tbls.len() > 1 {
        total_bits += 128.0 * 8.0;
    }
    (map, final_tbls, total_bits)
}

fn pick_best_col_coder(col_data: &[u8], parent_data: Option<&[u8]>, has_p0: bool) -> (u8, [u8; 256], Vec<RansTable>) {
    // Compare modes 0,1,2,3,4,5,6,7 using exact (est_data_bits + table_bytes*8)!
    let mut best_bits = f64::MAX;
    let mut best = (0u8, [0u8; 256], Vec::new());

    // Mode 7: const
    let mut c0 = [0u64; 256];
    for &b in col_data {
        c0[b as usize] += 1;
    }
    let (t0, is_const) = RansTable::from_counts(&c0);
    if is_const.is_some() {
        return (7, [0u8; 256], vec![t0]);
    }
    let b0 = t0.est_bits(&c0) + (t0.serialized_bytes() as f64) * 8.0;
    if b0 < best_bits {
        best_bits = b0;
        best = (0, [0u8; 256], vec![t0]);
    }

    // Mode 1: d1 o0
    let d1 = delta_encode(col_data);
    let mut cd1 = [0u64; 256];
    for &b in &d1 {
        cd1[b as usize] += 1;
    }
    let (td1, _) = RansTable::from_counts(&cd1);
    let bd1 = td1.est_bits(&cd1) + (td1.serialized_bytes() as f64) * 8.0;
    if bd1 < best_bits {
        best_bits = bd1;
        best = (1, [0u8; 256], vec![td1]);
    }

    // Mode 2: xor o0
    let x1 = xor_encode(col_data);
    let mut cx1 = [0u64; 256];
    for &b in &x1 {
        cx1[b as usize] += 1;
    }
    let (tx1, _) = RansTable::from_counts(&cx1);
    let bx1 = tx1.est_bits(&cx1) + (tx1.serialized_bytes() as f64) * 8.0;
    if bx1 < best_bits {
        best_bits = bx1;
        best = (2, [0u8; 256], vec![tx1]);
    }

    // Build prev byte array (skip index 0 -> pair (syms[i-1], syms[i]) matches tiled encode/decode!)
    let prev = &col_data[..col_data.len().saturating_sub(1)];
    let col_tail = &col_data[1.min(col_data.len())..];
    // Mode 3: raw o1 K<=16
    let (m3, t3, b3) = build_ctx_clusters(prev, col_tail, 16);
    if t3.len() > 1 && b3 < best_bits {
        best_bits = b3;
        best = (3, m3, t3);
    }

    // Mode 4: d1 o1 K<=16
    let prev_d1 = &d1[..d1.len().saturating_sub(1)];
    let d1_tail = &d1[1.min(d1.len())..];
    let (m4, t4, b4) = build_ctx_clusters(prev_d1, d1_tail, 16);
    if t4.len() > 1 && b4 < best_bits {
        best_bits = b4;
        best = (4, m4, t4);
    }

    // Mode 5 & 6: parent-byte K<=16
    if has_p0 {
        if let Some(pd) = parent_data {
            let (m5, t5, b5) = build_ctx_clusters(pd, col_data, 16);
            if t5.len() > 1 && b5 < best_bits {
                best_bits = b5;
                best = (5, m5, t5);
            }
            let (m6, t6, b6) = build_ctx_clusters(pd, &d1, 16);
            if t6.len() > 1 && b6 < best_bits {
                best_bits = b6;
                best = (6, m6, t6);
            }
        }
    }
    let _ = best_bits;
    best
}

fn find_stride_and_skip(data: &[u8]) -> (usize, usize) {
    // Blindly test candidate (stride in 2..=16, hdr_skip = sample_off % stride) using o0->col H0+d1 gain!
    let sample_len = data.len().min(262_144);
    let mut best_gain = 0.0f64;
    let mut best = (1usize, 0usize);
    let base_h = h0_bits(&data[..sample_len]);
    for stride in [2usize, 3, 4, 6, 8, 9, 12, 16] {
        if sample_len < stride * 256 {
            continue;
        }
        // Scan header skip 0..=128 in steps of 1 (wait: only need phase = skip % stride to detect stride,
        // then refine skip up to 128 checking anomaly against column distributions!)
        let m = (sample_len - 128) / stride;
        if m < 128 {
            continue;
        }
        let mut cols = vec![vec![0u8; m]; stride];
        for r in 0..m {
            let base = 128 + r * stride;
            for c in 0..stride {
                cols[c][r] = data[base + c];
            }
        }
        let sum_h: f64 = cols.iter().map(|col| h0_bits(col).min(h0_d1_bits(col))).sum();
        let gain = (base_h * (m * stride) as f64 / sample_len as f64 - sum_h) / (m * stride) as f64;
        if gain > best_gain + 0.05 {
            best_gain = gain;
            best = (stride, 0);
        }
    }
    let stride = best.0;
    if stride == 1 {
        return (1, 0);
    }
    // Check fundamental divisor (don't pick 16 if 8 gives >= 95% of gain!)
    for d in [2usize, 3, 4, 6, 8] {
        if d < stride && stride % d == 0 {
            let m = (sample_len - 128) / d;
            let mut sum_h = 0.0;
            for c in 0..d {
                let mut col = Vec::with_capacity(m);
                for r in 0..m {
                    col.push(data[128 + r * d + c]);
                }
                sum_h += h0_bits(&col).min(h0_d1_bits(&col));
            }
            let gd = (base_h * (m * d) as f64 / sample_len as f64 - sum_h) / (m * d) as f64;
            if gd >= best_gain * 0.96 {
                // Keep smaller fundamental stride!
                return (d, find_exact_hdr_skip(data, d));
            }
        }
    }
    (stride, find_exact_hdr_skip(data, stride))
}

fn find_exact_hdr_skip(data: &[u8], stride: usize) -> usize {
    // Test phase 0..stride using body rows 512..min(data.len(), 128KB), then find first aligned row.
    let body_start = 512usize.min(data.len() / 4);
    let body_end = data.len().min(body_start + 131_072);
    let mut best_phase = 0usize;
    let mut best_h = f64::MAX;
    for ph in 0..stride {
        let s = body_start + ph;
        if s + stride * 64 >= body_end {
            continue;
        }
        let m = (body_end - s) / stride;
        let mut h = 0.0;
        for c in 0..stride {
            let mut col = Vec::with_capacity(m);
            for r in 0..m {
                col.push(data[s + r * stride + c]);
            }
            h += h0_bits(&col);
        }
        if h < best_h {
            best_h = h;
            best_phase = ph;
        }
    }
    // Check aligned skip in [phase, phase+stride, ..., <=128]
    // Simple: pick phase (or if row 0..8 look wildly different in byte entropy vs body, skip minimal multiple)
    // Wait: for phase = body_start + ph mod stride:
    let mut skip = (body_start + best_phase) % stride;
    // Detect ASCII header ending before body (e.g. .npy \x93NUMPY header = 80B):
    if data.len() >= 128 && data[..8].iter().any(|&b| b == 0x93 || b == b'{') {
        for cand in (skip..=128).step_by(stride) {
            if cand >= 16 && (data[cand - 1] == b'\n' || data[cand - 1] == b'\0') {
                skip = cand;
                break;
            }
        }
    }
    skip
}

/// Pick best column coder AND verify tables cover all symbols across actual tiled arrays!
fn pick_best_col_coder_tiled(
    col_tiles: &[Vec<u8>],
    parent_tiles: &[Option<Vec<u8>>],
    has_p0: bool,
) -> (u8, [u8; 256], Vec<RansTable>) {
    // Concatenate for mode selection + exact coverage across ALL tiles!
    let mut all_c = Vec::new();
    let mut all_d = Vec::new();
    let mut all_x = Vec::new();
    let mut all_prev_c = Vec::new();
    let mut all_tail_c = Vec::new();
    let mut all_prev_d = Vec::new();
    let mut all_tail_d = Vec::new();
    let mut all_p = Vec::new();
    let mut all_pd_tail = Vec::new();
    let mut all_dd = Vec::new();
    for (ti, sc) in col_tiles.iter().enumerate() {
        let d = delta_encode(sc);
        let x = xor_encode(sc);
        all_c.extend_from_slice(sc);
        all_d.extend_from_slice(&d);
        all_x.extend_from_slice(&x);
        if sc.len() > 1 {
            all_prev_c.extend_from_slice(&sc[..sc.len() - 1]);
            all_tail_c.extend_from_slice(&sc[1..]);
            all_prev_d.extend_from_slice(&d[..d.len() - 1]);
            all_tail_d.extend_from_slice(&d[1..]);
        }
        if has_p0 {
            if let Some(ref sp) = parent_tiles[ti] {
                all_p.extend_from_slice(sp);
                all_dd.extend_from_slice(&d);
                all_pd_tail.extend_from_slice(sc);
            }
        }
    }

    let mut best_bits = f64::MAX;
    let mut best = (0u8, [0u8; 256], Vec::new());

    let mut c0 = [0u64; 256];
    for &b in &all_c { c0[b as usize] += 1; }
    let (t0, is_const) = RansTable::from_counts(&c0);
    if is_const.is_some() {
        return (7, [0u8; 256], vec![t0]);
    }
    let b0 = t0.est_bits(&c0) + (t0.serialized_bytes() as f64) * 8.0;
    if b0 < best_bits { best_bits = b0; best = (0, [0u8; 256], vec![t0]); }

    let mut cd1 = [0u64; 256];
    for &b in &all_d { cd1[b as usize] += 1; }
    let (td1, _) = RansTable::from_counts(&cd1);
    let bd1 = td1.est_bits(&cd1) + (td1.serialized_bytes() as f64) * 8.0;
    if bd1 < best_bits { best_bits = bd1; best = (1, [0u8; 256], vec![td1]); }

    let mut cx1 = [0u64; 256];
    for &b in &all_x { cx1[b as usize] += 1; }
    let (tx1, _) = RansTable::from_counts(&cx1);
    let bx1 = tx1.est_bits(&cx1) + (tx1.serialized_bytes() as f64) * 8.0;
    if bx1 < best_bits { best_bits = bx1; best = (2, [0u8; 256], vec![tx1]); }

    if !all_tail_c.is_empty() {
        let (m3, t3, b3) = build_ctx_clusters(&all_prev_c, &all_tail_c, 16);
        if t3.len() > 1 && b3 < best_bits { best_bits = b3; best = (3, m3, t3); }
        let (m4, t4, b4) = build_ctx_clusters(&all_prev_d, &all_tail_d, 16);
        if t4.len() > 1 && b4 < best_bits { best_bits = b4; best = (4, m4, t4); }
    }
    if has_p0 && !all_p.is_empty() {
        let (m5, t5, b5) = build_ctx_clusters(&all_p, &all_pd_tail, 16);
        if t5.len() > 1 && b5 < best_bits { best_bits = b5; best = (5, m5, t5); }
        let (m6, t6, b6) = build_ctx_clusters(&all_p, &all_dd, 16);
        if t6.len() > 1 && b6 < best_bits { best_bits = b6; best = (6, m6, t6); }
    }
    let _ = best_bits;
    best
}

fn encode_a06(data: &[u8], num_tiles: usize) -> Vec<u8> {
    let (stride, hdr_skip) = find_stride_and_skip(data);
    let avail = data.len().saturating_sub(hdr_skip);
    let n_rows = avail / stride;
    let body_len = n_rows * stride;
    let tail_start = hdr_skip + body_len;
    let tail = &data[tail_start..];
    let hdr = &data[..hdr_skip];

    let mut cols = vec![vec![0u8; n_rows]; stride];
    for r in 0..n_rows {
        let base = hdr_skip + r * stride;
        for c in 0..stride {
            cols[c][r] = data[base + c];
        }
    }

    let mut remaining: Vec<usize> = (0..stride).collect();
    let mut order: Vec<usize> = Vec::with_capacity(stride);
    let first = *remaining
        .iter()
        .min_by(|&&a, &&b| h0_bits(&cols[a]).partial_cmp(&h0_bits(&cols[b])).unwrap())
        .unwrap();
    order.push(first);
    remaining.retain(|&x| x != first);

    let sr = n_rows.min(65536);
    let mut perm = vec![0u32; n_rows];
    let mut tmp = vec![0u32; n_rows];
    let mut p0_arr = vec![0xFFu8; stride];
    let mut p1_arr = vec![0xFFu8; stride];
    while !remaining.is_empty() {
        let mut best_col = remaining[0];
        let mut best_p0 = 0xFFu8;
        let mut best_p1 = 0xFFu8;
        let mut best_score = f64::MAX;
        for &cand in &remaining {
            let mut local_best = h0_bits(&cols[cand][..sr]).min(h0_d1_bits(&cols[cand][..sr]));
            let mut lp0 = 0xFFu8;
            let mut lp1 = 0xFFu8;
            for &p0 in &order {
                let ch = cond_h_bits(&cols[cand][..sr], &cols[p0][..sr]);
                if ch < local_best * 1.15 {
                    stable_sort_perm(sr, &cols[p0][..sr], None, &mut perm[..sr], &mut tmp[..sr]);
                    let sorted: Vec<u8> = (0..sr).map(|i| cols[cand][perm[i] as usize]).collect();
                    let sc = h0_bits(&sorted).min(h0_d1_bits(&sorted));
                    if sc < local_best {
                        local_best = sc;
                        lp0 = p0 as u8;
                        lp1 = 0xFF;
                    }
                }
            }
            if order.len() >= 2 {
                let top_n = order.len().min(4);
                let top_ps = &order[..top_n];
                for i in 0..top_ps.len() {
                    let pa = top_ps[i];
                    for j in 0..top_ps.len() {
                        if i == j { continue; }
                        let pb = top_ps[j];
                        stable_sort_perm(sr, &cols[pa][..sr], Some(&cols[pb][..sr]), &mut perm[..sr], &mut tmp[..sr]);
                        let sorted: Vec<u8> = (0..sr).map(|k| cols[cand][perm[k] as usize]).collect();
                        let sc = h0_bits(&sorted).min(h0_d1_bits(&sorted));
                        if sc + 64.0 < local_best {
                            local_best = sc;
                            lp0 = pa as u8;
                            lp1 = pb as u8;
                        }
                    }
                }
            }
            if local_best < best_score {
                best_score = local_best;
                best_col = cand;
                best_p0 = lp0;
                best_p1 = lp1;
            }
        }
        p0_arr[best_col] = best_p0;
        p1_arr[best_col] = best_p1;
        order.push(best_col);
        remaining.retain(|&x| x != best_col);
    }

    // 3. Transform per tile FIRST so shared tables strictly cover 100% of symbols across ALL tiles!
    let nt = num_tiles.max(1).min(n_rows.max(1));
    let rows_per_tile = (n_rows + nt - 1) / nt;
    let mut all_sorted: Vec<Vec<Vec<u8>>> = Vec::with_capacity(stride);
    let mut all_sp: Vec<Vec<Option<Vec<u8>>>> = Vec::with_capacity(stride);
    let mut plans: Vec<ColPlan> = Vec::with_capacity(stride);
    for &c in &order {
        let p0 = p0_arr[c];
        let p1 = p1_arr[c];
        let mut col_tiles = Vec::with_capacity(nt);
        let mut par_tiles = Vec::with_capacity(nt);
        for ti in 0..nt {
            let r0 = ti * rows_per_tile;
            let r1 = ((ti + 1) * rows_per_tile).min(n_rows);
            let m = r1 - r0;
            let raw_slice = &cols[c][r0..r1];
            if p0 == 0xFF {
                col_tiles.push(raw_slice.to_vec());
                par_tiles.push(None);
            } else {
                let p0s = &cols[p0 as usize][r0..r1];
                let p1s = if p1 == 0xFF { None } else { Some(&cols[p1 as usize][r0..r1]) };
                stable_sort_perm(m, p0s, p1s, &mut perm[..m], &mut tmp[..m]);
                let sc: Vec<u8> = (0..m).map(|i| raw_slice[perm[i] as usize]).collect();
                let sp: Vec<u8> = (0..m).map(|i| p0s[perm[i] as usize]).collect();
                col_tiles.push(sc);
                par_tiles.push(Some(sp));
            }
        }
        let (mode, map, tables) = pick_best_col_coder_tiled(&col_tiles, &par_tiles, p0 != 0xFF);
        eprintln!("  col={} p0={} p1={} mode={} K={} (B={}, skip={})", c, p0, p1, mode, tables.len(), stride, hdr_skip);
        plans.push(ColPlan { col_idx: c as u8, p0, p1, mode, map, tables });
        all_sorted.push(col_tiles);
        all_sp.push(par_tiles);
    }

    // 4. Encode all tiles using shared plans + tables
    let mut tile_blobs: Vec<Vec<u8>> = Vec::with_capacity(nt);
    for ti in 0..nt {
        let r0 = ti * rows_per_tile;
        let r1 = ((ti + 1) * rows_per_tile).min(n_rows);
        let m = r1 - r0;
        let mut tb = Vec::new();
        tb.extend_from_slice(&(m as u32).to_le_bytes());
        for (oi, pl) in plans.iter().enumerate() {
            let sc = &all_sorted[oi][ti];
            let sp_opt = &all_sp[oi][ti];
            let enc = match pl.mode {
                7 => vec![sc[0]],
                0 => {
                    let ctxs = vec![0u8; m];
                    rans_encode_4way_ctx(&sc, &ctxs, &pl.tables)
                }
                1 => {
                    let d = delta_encode(&sc);
                    let ctxs = vec![0u8; m];
                    rans_encode_4way_ctx(&d, &ctxs, &pl.tables)
                }
                2 => {
                    let x = xor_encode(&sc);
                    let ctxs = vec![0u8; m];
                    rans_encode_4way_ctx(&x, &ctxs, &pl.tables)
                }
                3 => {
                    let mut v = Vec::with_capacity(m);
                    v.push(sc[0]);
                    if m > 1 {
                        let ctxs: Vec<u8> = (1..m).map(|i| pl.map[sc[i - 1] as usize]).collect();
                        v.extend_from_slice(&rans_encode_4way_ctx(&sc[1..], &ctxs, &pl.tables));
                    }
                    v
                }
                4 => {
                    let d = delta_encode(&sc);
                    let mut v = Vec::with_capacity(m);
                    v.push(d[0]);
                    if m > 1 {
                        let ctxs: Vec<u8> = (1..m).map(|i| pl.map[d[i - 1] as usize]).collect();
                        v.extend_from_slice(&rans_encode_4way_ctx(&d[1..], &ctxs, &pl.tables));
                    }
                    v
                }
                5 => {
                    let sp = sp_opt.as_ref().unwrap();
                    let ctxs: Vec<u8> = (0..m).map(|i| pl.map[sp[i] as usize]).collect();
                    rans_encode_4way_ctx(&sc, &ctxs, &pl.tables)
                }
                6 => {
                    let d = delta_encode(&sc);
                    let sp = sp_opt.as_ref().unwrap();
                    let ctxs: Vec<u8> = (0..m).map(|i| pl.map[sp[i] as usize]).collect();
                    rans_encode_4way_ctx(&d, &ctxs, &pl.tables)
                }
                _ => unreachable!(),
            };
            tb.extend_from_slice(&(enc.len() as u32).to_le_bytes());
            tb.extend_from_slice(&enc);
        }
        tile_blobs.push(tb);
    }

    // 5. Serialize complete self-contained archive (ALL headers, maps, tables, tile offsets charged!)
    let mut out = Vec::new();
    out.extend_from_slice(b"A6S1");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.push(stride as u8);
    out.push(hdr_skip as u8);
    out.push(tail.len() as u8);
    out.extend_from_slice(hdr);
    out.extend_from_slice(tail);
    for pl in &plans {
        out.push(pl.col_idx);
        out.push(pl.p0);
        out.push(pl.p1);
        out.push(pl.mode);
        if matches!(pl.mode, 3..=6) {
            // Pack 256 entries as 4-bit nibbles (128 B! Since K <= 16!)
            for i in (0..256).step_by(2) {
                out.push((pl.map[i] & 0x0F) | ((pl.map[i + 1] & 0x0F) << 4));
            }
            out.push(pl.tables.len() as u8);
            for t in &pl.tables {
                t.serialize(&mut out);
            }
        } else if pl.mode != 7 {
            pl.tables[0].serialize(&mut out);
        }
    }
    out.extend_from_slice(&(nt as u32).to_le_bytes());
    for tb in &tile_blobs {
        out.extend_from_slice(&(tb.len() as u32).to_le_bytes());
    }
    for tb in &tile_blobs {
        out.extend_from_slice(tb);
    }
    out
}

fn decode_a06(arch: &[u8], threads: usize) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 15 || &arch[..4] != b"A6S1" {
        return Err("bad A6S1 magic");
    }
    let raw_len = u32::from_le_bytes([arch[4], arch[5], arch[6], arch[7]]) as usize;
    let stride = arch[8] as usize;
    let hdr_skip = arch[9] as usize;
    let tail_len = arch[10] as usize;
    let mut pos = 11usize;
    if pos + hdr_skip + tail_len > arch.len() || stride == 0 {
        return Err("bad header bounds");
    }
    let hdr = &arch[pos..pos + hdr_skip];
    pos += hdr_skip;
    let tail = &arch[pos..pos + tail_len];
    pos += tail_len;

    let mut plans = Vec::with_capacity(stride);
    for _ in 0..stride {
        if pos + 4 > arch.len() {
            return Err("EOF plan");
        }
        let col_idx = arch[pos];
        let p0 = arch[pos + 1];
        let p1 = arch[pos + 2];
        let mode = arch[pos + 3];
        pos += 4;
        let mut map = [0u8; 256];
        let mut tables = Vec::new();
        if matches!(mode, 3..=6) {
            if pos + 129 > arch.len() {
                return Err("EOF map");
            }
            for i in (0..256).step_by(2) {
                let b = arch[pos];
                pos += 1;
                map[i] = b & 0x0F;
                map[i + 1] = b >> 4;
            }
            let k = arch[pos] as usize;
            pos += 1;
            for _ in 0..k {
                tables.push(RansTable::deserialize(arch, &mut pos)?);
            }
        } else if mode != 7 {
            tables.push(RansTable::deserialize(arch, &mut pos)?);
        }
        plans.push(ColPlan { col_idx, p0, p1, mode, map, tables });
    }

    if pos + 4 > arch.len() {
        return Err("EOF nt");
    }
    let nt = u32::from_le_bytes([arch[pos], arch[pos + 1], arch[pos + 2], arch[pos + 3]]) as usize;
    pos += 4;
    if pos + nt * 4 > arch.len() {
        return Err("EOF tile lens");
    }
    let mut tile_slices = Vec::with_capacity(nt);
    let mut tlen_arr = Vec::with_capacity(nt);
    for _ in 0..nt {
        tlen_arr.push(u32::from_le_bytes([arch[pos], arch[pos + 1], arch[pos + 2], arch[pos + 3]]) as usize);
        pos += 4;
    }
    for &tl in &tlen_arr {
        if pos + tl > arch.len() {
            return Err("EOF tile payload");
        }
        tile_slices.push(&arch[pos..pos + tl]);
        pos += tl;
    }

    let plans_ref = &plans;
    let decode_one_tile = |tb: &[u8]| -> Result<Vec<u8>, &'static str> {
        if tb.len() < 4 {
            return Err("EOF tile rows");
        }
        let m = u32::from_le_bytes([tb[0], tb[1], tb[2], tb[3]]) as usize;
        let mut tp = 4usize;
        let mut cols = vec![vec![0u8; m]; stride];
        let mut tperm = vec![0u32; m];
        let mut ttmp = vec![0u32; m];
        let mut dec_buf = vec![0u8; m];
        for pl in plans_ref {
            if tp + 4 > tb.len() {
                return Err("EOF col len");
            }
            let clen = u32::from_le_bytes([tb[tp], tb[tp + 1], tb[tp + 2], tb[tp + 3]]) as usize;
            tp += 4;
            if tp + clen > tb.len() {
                return Err("EOF col data");
            }
            let cdata = &tb[tp..tp + clen];
            tp += clen;

            let p0_sorted_opt: Option<Vec<u8>> = if pl.p0 == 0xFF {
                None
            } else {
                let p0s = &cols[pl.p0 as usize];
                let p1s = if pl.p1 == 0xFF { None } else { Some(cols[pl.p1 as usize].as_slice()) };
                stable_sort_perm(m, p0s, p1s, &mut tperm, &mut ttmp);
                if matches!(pl.mode, 5 | 6) {
                    Some((0..m).map(|i| p0s[tperm[i] as usize]).collect())
                } else {
                    None
                }
            };

            let mut sorted_col = vec![0u8; m];
            match pl.mode {
                7 => {
                    if clen != 1 {
                        return Err("bad const col");
                    }
                    sorted_col.fill(cdata[0]);
                }
                0 => {
                    rans_decode_4way_single(cdata, m, &pl.tables[0], &mut sorted_col)?;
                }
                1 => {
                    rans_decode_4way_single(cdata, m, &pl.tables[0], &mut dec_buf)?;
                    delta_decode(&dec_buf, &mut sorted_col);
                }
                2 => {
                    rans_decode_4way_single(cdata, m, &pl.tables[0], &mut dec_buf)?;
                    xor_decode(&dec_buf, &mut sorted_col);
                }
                3 => {
                    rans_decode_4way_o1(cdata, m, &pl.tables, &pl.map, &mut sorted_col)?;
                }
                4 => {
                    rans_decode_4way_o1(cdata, m, &pl.tables, &pl.map, &mut dec_buf)?;
                    delta_decode(&dec_buf, &mut sorted_col);
                }
                5 => {
                    let sp = p0_sorted_opt.as_ref().unwrap();
                    rans_decode_4way_parent(cdata, m, &pl.tables, &pl.map, sp, &mut sorted_col)?;
                }
                6 => {
                    let sp = p0_sorted_opt.as_ref().unwrap();
                    rans_decode_4way_parent(cdata, m, &pl.tables, &pl.map, sp, &mut dec_buf)?;
                    delta_decode(&dec_buf, &mut sorted_col);
                }
                _ => return Err("unknown col mode"),
            }
            let c_idx = pl.col_idx as usize;
            if pl.p0 == 0xFF {
                cols[c_idx] = sorted_col;
            } else {
                for i in 0..m {
                    cols[c_idx][tperm[i] as usize] = sorted_col[i];
                }
            }
        }
        // Interleave back to row bytes
        let mut out = vec![0u8; m * stride];
        for r in 0..m {
            let base = r * stride;
            for c in 0..stride {
                out[base + c] = cols[c][r];
            }
        }
        Ok(out)
    };

    let tile_outs: Vec<Result<Vec<u8>, &'static str>> = if threads == 1 || nt == 1 {
        tile_slices.iter().map(|&tb| decode_one_tile(tb)).collect()
    } else {
        thread::scope(|sc| {
            let handles: Vec<_> = tile_slices.iter().map(|&tb| sc.spawn(move || decode_one_tile(tb))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let mut out = Vec::with_capacity(raw_len);
    out.extend_from_slice(hdr);
    for res in tile_outs {
        out.extend_from_slice(&res?);
    }
    out.extend_from_slice(tail);
    if out.len() != raw_len {
        return Err("decoded len mismatch");
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: {} enc|dec <in> <out> [tiles|threads]", args[0]);
        std::process::exit(2);
    }
    let cmd = &args[1];
    let inp = fs::read(&args[2]).expect("read input");
    if cmd == "enc" {
        let nt: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
        let t0 = Instant::now();
        let out = encode_a06(&inp, nt);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write output");
        eprintln!("ENC raw={} arch={} ({:.2}%) tiles={} enc_ms={:.2}", inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, nt, dt);
    } else if cmd == "dec" {
        let th: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let out = decode_a06(&inp, th).expect("decode failed");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write output");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    } else {
        std::process::exit(2);
    }
}
