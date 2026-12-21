#![forbid(unsafe_code)]

//! Hardened compact columnar CSV codec (`CVN3`, zero row sorting, pure safe Rust).
//!
//! Covers small and numeric/bilinear CSVs (`<= 4 MiB`) without triggering progressive
//! column sorting (`ENGINEERING_ONLY / NO_NOVELTY`). Predictors per numeric column:
//! raw, delta, min-offset, diff vs earlier column, OLS linear, online last-seen given
//! earlier column, and bilinear `a * (b + c) / (2 * mul * 10^sc_a)` (`mul in {1, 100}`).
//! Every decode path is bounds-checked, overflow-checked, and verified by `PZX1` CRC32.

use std::collections::HashMap;

use prism_isa::IsaError;

use crate::limits::MAX_CLUSTER_UNCOMP_BYTES;

const MAX_CVN3_BYTES: usize = 16 * 1024 * 1024;
const MAX_CVN3_COLS: usize = 64;
const MAX_CVN3_CELLS: usize = 4_000_000;
const MAX_DEC_SCALE: u8 = 6;

struct RcEnc {
    x1: u32,
    x2: u32,
    out: Vec<u8>,
}

impl RcEnc {
    fn new() -> Self {
        Self {
            x1: 0,
            x2: 0xFFFF_FFFF,
            out: Vec::new(),
        }
    }

    #[inline(always)]
    fn enc_bit(&mut self, bit: u32, p1: u16) {
        let p = (p1 as u32).clamp(1, 4095);
        let d = self.x2 - self.x1;
        let mut xmid = self.x1 + (d >> 12) * p + (((d & 0xFFF) * p) >> 12);
        if xmid >= self.x2 {
            xmid = self.x2 - 1;
        }
        if bit == 1 {
            self.x2 = xmid;
        } else {
            self.x1 = xmid + 1;
        }
        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.out.push((self.x2 >> 24) as u8);
        self.out
    }
}

struct RcDec<'a> {
    x1: u32,
    x2: u32,
    x: u32,
    d: &'a [u8],
    pos: usize,
}

impl<'a> RcDec<'a> {
    fn new(d: &'a [u8]) -> Self {
        let mut s = Self {
            x1: 0,
            x2: 0xFFFF_FFFF,
            x: 0,
            d,
            pos: 0,
        };
        for _ in 0..4 {
            s.x = (s.x << 8) | s.nb();
        }
        s
    }

    #[inline(always)]
    fn nb(&mut self) -> u32 {
        if self.pos < self.d.len() {
            let b = self.d[self.pos] as u32;
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline(always)]
    fn dec_bit(&mut self, p1: u16) -> u32 {
        let p = (p1 as u32).clamp(1, 4095);
        let d = self.x2 - self.x1;
        let mut xmid = self.x1 + (d >> 12) * p + (((d & 0xFFF) * p) >> 12);
        if xmid >= self.x2 {
            xmid = self.x2 - 1;
        }
        let bit = if self.x <= xmid {
            self.x2 = xmid;
            1
        } else {
            self.x1 = xmid + 1;
            0
        };
        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
            self.x = (self.x << 8) | self.nb();
        }
        bit
    }
}

fn enc_syms_exact(syms: &[u32], alpha: usize, rc: &mut RcEnc) {
    if alpha <= 1 {
        return;
    }
    let mut cnt = vec![1u32; alpha];
    let mut tot = alpha as u32;
    for &s in syms {
        let sv = s as usize;
        let mut lo = 0usize;
        let mut hi = alpha;
        let mut sub_tot = tot;
        while hi - lo > 1 {
            let mid = (lo + hi) >> 1;
            let mut lsum = 0u32;
            for &c in &cnt[lo..mid] {
                lsum += c;
            }
            let rsum = sub_tot - lsum;
            let p1 = ((rsum as u64 * 4096) / sub_tot as u64).clamp(1, 4095) as u16;
            if sv >= mid {
                rc.enc_bit(1, p1);
                lo = mid;
                sub_tot = rsum;
            } else {
                rc.enc_bit(0, p1);
                hi = mid;
                sub_tot = lsum;
            }
        }
        cnt[sv] += 2;
        tot += 2;
        if tot > 4096 {
            tot = 0;
            for c in &mut cnt {
                *c = (*c >> 1).max(1);
                tot += *c;
            }
        }
    }
}

fn dec_syms_exact(n: usize, alpha: usize, rc: &mut RcDec<'_>) -> Result<Vec<u32>, IsaError> {
    if alpha == 0 || alpha > 256 {
        return Err(IsaError::CorruptStream("CVN3 invalid symbol alphabet"));
    }
    if alpha == 1 {
        return Ok(vec![0; n]);
    }
    let mut cnt = vec![1u32; alpha];
    let mut tot = alpha as u32;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut lo = 0usize;
        let mut hi = alpha;
        let mut sub_tot = tot;
        while hi - lo > 1 {
            let mid = (lo + hi) >> 1;
            let mut lsum = 0u32;
            for &c in &cnt[lo..mid] {
                lsum += c;
            }
            let rsum = sub_tot - lsum;
            let p1 = ((rsum as u64 * 4096) / sub_tot as u64).clamp(1, 4095) as u16;
            if rc.dec_bit(p1) == 1 {
                lo = mid;
                sub_tot = rsum;
            } else {
                hi = mid;
                sub_tot = lsum;
            }
        }
        cnt[lo] += 2;
        tot += 2;
        if tot > 4096 {
            tot = 0;
            for c in &mut cnt {
                *c = (*c >> 1).max(1);
                tot += *c;
            }
        }
        out.push(lo as u32);
    }
    Ok(out)
}

#[inline]
fn zz_enc(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}

#[inline]
fn zz_dec(u: u64) -> i64 {
    ((u >> 1) as i64) ^ -((u & 1) as i64)
}

fn enc_ints(vals: &[i64], rc: &mut RcEnc) {
    let all_nn = vals.iter().all(|&x| x >= 0);
    rc.enc_bit(u32::from(all_nn), 2048);
    let us: Vec<u64> = vals
        .iter()
        .map(|&x| if all_nn { x as u64 } else { zz_enc(x) })
        .collect();
    let max_u = us.iter().copied().max().unwrap_or(0);
    let use_sym = max_u <= 31;
    rc.enc_bit(u32::from(use_sym), 2048);
    if use_sym {
        let alpha = (max_u as usize) + 1;
        for b in (0..5).rev() {
            rc.enc_bit(((max_u >> b) & 1) as u32, 2048);
        }
        let syms: Vec<u32> = us.iter().map(|&u| u as u32).collect();
        enc_syms_exact(&syms, alpha, rc);
        return;
    }
    let mut u_c0 = [1u32; 65];
    let mut u_c1 = [1u32; 65];
    let mut b_c0 = [1u32; 65];
    let mut b_c1 = [1u32; 65];
    for &u in &us {
        let k = if u == 0 { 0 } else { 64 - u.leading_zeros() } as usize;
        for j in 0..k {
            let p1 = ((u_c1[j] as u64 * 4096) / (u_c0[j] + u_c1[j]) as u64).clamp(1, 4095) as u16;
            rc.enc_bit(0, p1);
            u_c0[j] += 1;
        }
        let p1 = ((u_c1[k] as u64 * 4096) / (u_c0[k] + u_c1[k]) as u64).clamp(1, 4095) as u16;
        rc.enc_bit(1, p1);
        u_c1[k] += 1;
        if k > 1 {
            for b in (0..k - 1).rev() {
                let bit = ((u >> b) & 1) as u32;
                let pb =
                    ((b_c1[b] as u64 * 4096) / (b_c0[b] + b_c1[b]) as u64).clamp(1, 4095) as u16;
                rc.enc_bit(bit, pb);
                if bit == 1 {
                    b_c1[b] += 1;
                } else {
                    b_c0[b] += 1;
                }
            }
        }
    }
}

fn dec_ints(n: usize, rc: &mut RcDec<'_>) -> Result<Vec<i64>, IsaError> {
    let all_nn = rc.dec_bit(2048) == 1;
    let use_sym = rc.dec_bit(2048) == 1;
    if use_sym {
        let mut max_u = 0usize;
        for _ in 0..5 {
            max_u = (max_u << 1) | rc.dec_bit(2048) as usize;
        }
        let syms = dec_syms_exact(n, max_u + 1, rc)?;
        return Ok(syms
            .into_iter()
            .map(|u| if all_nn { u as i64 } else { zz_dec(u as u64) })
            .collect());
    }
    let mut u_c0 = [1u32; 65];
    let mut u_c1 = [1u32; 65];
    let mut b_c0 = [1u32; 65];
    let mut b_c1 = [1u32; 65];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut k = 0usize;
        loop {
            if k > 64 {
                return Err(IsaError::CorruptStream("CVN3 int unary overflow"));
            }
            let p1 = ((u_c1[k] as u64 * 4096) / (u_c0[k] + u_c1[k]) as u64).clamp(1, 4095) as u16;
            if rc.dec_bit(p1) == 1 {
                u_c1[k] += 1;
                break;
            }
            u_c0[k] += 1;
            k += 1;
        }
        let u = if k == 0 {
            0u64
        } else {
            let mut v = 1u64 << (k - 1);
            for b in (0..k - 1).rev() {
                let pb =
                    ((b_c1[b] as u64 * 4096) / (b_c0[b] + b_c1[b]) as u64).clamp(1, 4095) as u16;
                let bit = rc.dec_bit(pb) as u64;
                if bit == 1 {
                    b_c1[b] += 1;
                } else {
                    b_c0[b] += 1;
                }
                v |= bit << b;
            }
            v
        };
        out.push(if all_nn { u as i64 } else { zz_dec(u) });
    }
    Ok(out)
}

fn enc_bytes_o1(b: &[u8], rc: &mut RcEnc) {
    let mut c0 = vec![1u32; 256];
    let mut c1 = vec![1u32; 256];
    let mut o1_0 = vec![0u16; 65536];
    let mut o1_1 = vec![0u16; 65536];
    let mut prev = 0usize;
    for &byte in b {
        let mut p = 1usize;
        let base = prev * 256;
        for bi in 0..8usize {
            let bit = ((byte >> (7 - bi)) & 1) as u32;
            let a0 = c0[p];
            let a1 = c1[p];
            let b0 = o1_0[base + p] as u32;
            let b1 = o1_1[base + p] as u32;
            let p1 = if b0 + b1 > 0 {
                let po0 = (a1 * 4096) / (a0 + a1);
                let po1 = ((b1 * 2 + 1) * 4096) / ((b0 + b1) * 2 + 2);
                ((po1 * 3 + po0) >> 2).clamp(1, 4095) as u16
            } else {
                ((a1 * 4096) / (a0 + a1)).clamp(1, 4095) as u16
            };
            rc.enc_bit(bit, p1);
            if bit == 1 {
                c1[p] += 2;
                o1_1[base + p] = o1_1[base + p].saturating_add(1);
            } else {
                c0[p] += 2;
                o1_0[base + p] = o1_0[base + p].saturating_add(1);
            }
            if c0[p] + c1[p] > 2048 {
                c0[p] = (c0[p] >> 1) | 1;
                c1[p] = (c1[p] >> 1) | 1;
            }
            p = (p << 1) | bit as usize;
        }
        prev = byte as usize;
    }
}

fn dec_bytes_o1(n: usize, max_bytes: usize, rc: &mut RcDec<'_>) -> Result<Vec<u8>, IsaError> {
    if n > max_bytes {
        return Err(IsaError::CorruptStream("CVN3 byte stream exceeds cap"));
    }
    let mut c0 = vec![1u32; 256];
    let mut c1 = vec![1u32; 256];
    let mut o1_0 = vec![0u16; 65536];
    let mut o1_1 = vec![0u16; 65536];
    let mut prev = 0usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut p = 1usize;
        let base = prev * 256;
        for _ in 0..8usize {
            let a0 = c0[p];
            let a1 = c1[p];
            let b0 = o1_0[base + p] as u32;
            let b1 = o1_1[base + p] as u32;
            let p1 = if b0 + b1 > 0 {
                let po0 = (a1 * 4096) / (a0 + a1);
                let po1 = ((b1 * 2 + 1) * 4096) / ((b0 + b1) * 2 + 2);
                ((po1 * 3 + po0) >> 2).clamp(1, 4095) as u16
            } else {
                ((a1 * 4096) / (a0 + a1)).clamp(1, 4095) as u16
            };
            let bit = rc.dec_bit(p1);
            if bit == 1 {
                c1[p] += 2;
                o1_1[base + p] = o1_1[base + p].saturating_add(1);
            } else {
                c0[p] += 2;
                o1_0[base + p] = o1_0[base + p].saturating_add(1);
            }
            if c0[p] + c1[p] > 2048 {
                c0[p] = (c0[p] >> 1) | 1;
                c1[p] = (c1[p] >> 1) | 1;
            }
            p = (p << 1) | bit as usize;
        }
        let byte = p as u8;
        out.push(byte);
        prev = byte as usize;
    }
    Ok(out)
}

fn split_csv_row(line: &[u8], delim: u8) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_q = false;
    for i in 0..line.len() {
        let b = line[i];
        if b == b'"' {
            in_q = !in_q;
        } else if b == delim && !in_q {
            out.push(&line[start..i]);
            start = i + 1;
        }
    }
    out.push(&line[start..]);
    out
}

fn fmt_dec_min(v: i64, scale: u8) -> String {
    if scale == 0 {
        return v.to_string();
    }
    let neg = v < 0;
    let a = v.unsigned_abs();
    let mut mul = 1u64;
    for _ in 0..scale {
        mul *= 10;
    }
    let q = a / mul;
    let r = a % mul;
    let s = if r == 0 {
        q.to_string()
    } else {
        let mut fr = format!("{:0width$}", r, width = scale as usize);
        while fr.ends_with('0') {
            fr.pop();
        }
        format!("{q}.{fr}")
    };
    if neg {
        format!("-{s}")
    } else {
        s
    }
}

fn parse_dec_exact(s: &[u8], scale: u8) -> Option<i64> {
    if s.is_empty() || scale > MAX_DEC_SCALE {
        return None;
    }
    let (neg, body) = if s[0] == b'-' {
        (true, &s[1..])
    } else {
        (false, s)
    };
    if body.is_empty() {
        return None;
    }
    let mut dot = false;
    let mut int_v = 0i64;
    let mut frac_v = 0i64;
    let mut frac_d = 0u8;
    for &b in body {
        if b == b'.' && !dot {
            dot = true;
            continue;
        }
        if !b.is_ascii_digit() {
            return None;
        }
        if !dot {
            int_v = int_v.checked_mul(10)?.checked_add((b - b'0') as i64)?;
        } else {
            frac_d += 1;
            if frac_d > scale {
                return None;
            }
            frac_v = frac_v.checked_mul(10)?.checked_add((b - b'0') as i64)?;
        }
    }
    for _ in 0..(scale - frac_d) {
        frac_v = frac_v.checked_mul(10)?;
    }
    let mut mul = 1i64;
    for _ in 0..scale {
        mul *= 10;
    }
    let v = int_v.checked_mul(mul)?.checked_add(frac_v)?;
    let res = if neg { v.checked_neg()? } else { v };
    if fmt_dec_min(res, scale).as_bytes() != s {
        return None;
    }
    Some(res)
}

fn put_uvar(out: &mut Vec<u8>, mut x: u64) {
    while x >= 128 {
        out.push((x as u8 & 127) | 128);
        x >>= 7;
    }
    out.push(x as u8);
}

fn get_uvar(b: &[u8], p: &mut usize) -> Result<u64, IsaError> {
    let mut x = 0u64;
    let mut sh = 0u32;
    loop {
        if *p >= b.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let v = b[*p];
        *p += 1;
        if sh >= 64 || (sh == 63 && v > 1) {
            return Err(IsaError::CorruptStream("CVN3 varint overflow"));
        }
        x |= ((v & 127) as u64) << sh;
        if v & 128 == 0 {
            return Ok(x);
        }
        sh += 7;
    }
}

fn est_ints(vals: &[i64]) -> usize {
    let all_nn = vals.iter().all(|&x| x >= 0);
    let mut b = 2usize;
    let mx = vals
        .iter()
        .map(|&x| if all_nn { x as u64 } else { zz_enc(x) })
        .max()
        .unwrap_or(0);
    if mx <= 31 {
        let mut cnt = vec![0usize; mx as usize + 1];
        for &v in vals {
            let u = if all_nn { v as u64 } else { zz_enc(v) };
            cnt[u as usize] += 1;
        }
        let n = vals.len() as f64;
        let mut h = 0.0f64;
        for &c in &cnt {
            if c > 0 {
                h -= c as f64 * (c as f64 / n).log2();
            }
        }
        return (h / 8.0) as usize + 2;
    }
    for &v in vals {
        let u = if all_nn { v as u64 } else { zz_enc(v) };
        let k = if u == 0 {
            0
        } else {
            64 - u.leading_zeros() as usize
        };
        b += if k == 0 { 1 } else { 2 * k };
    }
    b / 8
}

/// Encode a comma-delimited CSV with `CVN3` (no row sorting); returns `None` when unsuitable
/// or larger than `raw`.
pub fn encode_cvna_tiny_payload(raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() < 128 || raw.len() > MAX_CVN3_BYTES {
        return None;
    }
    let delim = b',';
    let mut lines: Vec<(&[u8], &[u8])> = Vec::new();
    let mut s = 0usize;
    while s < raw.len() {
        let mut e = s;
        while e < raw.len() && raw[e] != b'\n' {
            e += 1;
        }
        if e < raw.len() {
            if e > s && raw[e - 1] == b'\r' {
                lines.push((&raw[s..e - 1], b"\r\n"));
            } else {
                lines.push((&raw[s..e], b"\n"));
            }
            s = e + 1;
        } else {
            lines.push((&raw[s..e], b""));
            break;
        }
    }
    if lines.len() < 8 {
        return None;
    }
    let parsed: Vec<Vec<&[u8]>> = lines.iter().map(|&(ln, _)| split_csv_row(ln, delim)).collect();
    let mut cnts: HashMap<usize, usize> = HashMap::new();
    for r in &parsed {
        if r.len() >= 2 {
            *cnts.entry(r.len()).or_insert(0) += 1;
        }
    }
    let ncols = cnts
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map(|(k, _)| k)
        .unwrap_or(0);
    if !(2..=MAX_CVN3_COLS).contains(&ncols) {
        return None;
    }
    let mut first = 0usize;
    while first < parsed.len() && parsed[first].len() != ncols {
        first += 1;
    }
    let mut last = parsed.len();
    while last > first && parsed[last - 1].len() != ncols {
        last -= 1;
    }
    let start_row = if last - first >= 4 {
        first + 1
    } else {
        first
    };
    if last - start_row < 4 || (start_row..last).any(|i| parsed[i].len() != ncols) {
        return None;
    }
    let eol = lines[start_row].1;
    if !(start_row..last).all(|i| lines[i].1 == eol) {
        return None;
    }
    let m = last - start_row;
    if m.checked_mul(ncols).is_none_or(|c| c > MAX_CVN3_CELLS) {
        return None;
    }
    let mut prefix_end = 0usize;
    for ln in &lines[..start_row] {
        prefix_end += ln.0.len() + ln.1.len();
    }
    let mut suffix_start = prefix_end;
    for ln in &lines[start_row..last] {
        suffix_start += ln.0.len() + ln.1.len();
    }

    let mut meta = Vec::new();
    let mut rc = RcEnc::new();
    meta.extend_from_slice(b"CVN3");
    meta.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    put_uvar(&mut meta, ncols as u64);
    put_uvar(&mut meta, m as u64);
    meta.push(eol.len() as u8);
    meta.extend_from_slice(eol);
    put_uvar(&mut meta, prefix_end as u64);
    put_uvar(&mut meta, (raw.len() - suffix_start) as u64);
    enc_bytes_o1(&raw[..prefix_end], &mut rc);
    enc_bytes_o1(&raw[suffix_start..], &mut rc);

    let mut col_nums: Vec<Option<(u8, Vec<i64>)>> = vec![None; ncols];
    let mut col_raw_vals: Vec<Vec<&[u8]>> = Vec::with_capacity(ncols);
    for ci in 0..ncols {
        col_raw_vals.push((start_row..last).map(|ri| parsed[ri][ci]).collect());
    }
    for ci in 0..ncols {
        let vals = &col_raw_vals[ci];
        let mut umap: HashMap<&[u8], u32> = HashMap::new();
        let mut uvec: Vec<&[u8]> = Vec::new();
        let mut idx_seq = Vec::with_capacity(m);
        for &v in vals {
            let id = if let Some(&k) = umap.get(v) {
                k
            } else {
                let k = uvec.len() as u32;
                umap.insert(v, k);
                uvec.push(v);
                k
            };
            idx_seq.push(id);
        }
        let mut num_opt: Option<(u8, Vec<i64>)> = None;
        for sc in 0..=MAX_DEC_SCALE {
            let mut ns = Vec::with_capacity(m);
            let mut ok = true;
            for &v in vals {
                if let Some(iv) = parse_dec_exact(v, sc) {
                    ns.push(iv);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                num_opt = Some((sc, ns));
                break;
            }
        }
        let dict_ok = uvec.len() <= 255 && uvec.iter().all(|u| u.len() <= 255);
        let dict_est = if dict_ok {
            let raw_d: usize = uvec.iter().map(|u| 1 + u.len()).sum();
            let mut cnts = vec![0usize; uvec.len()];
            for &id in &idx_seq {
                cnts[id as usize] += 1;
            }
            let h: f64 = cnts
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| -(c as f64) * (c as f64 / m as f64).log2())
                .sum();
            (h / 8.0) as usize + (raw_d * 2) / 3 + 3
        } else {
            usize::MAX
        };
        if let Some((sc, ref ns)) = num_opt {
            let mut best_est = est_ints(ns);
            let mut best_kind = 0u8;
            let mut best_p = (0usize, 0usize, 0usize, 0i64);
            let mut best_res = ns.clone();

            // kind 4: min offset
            let mn = *ns.iter().min()?;
            let mut r_off = Vec::with_capacity(m);
            let mut off_ok = true;
            for &x in ns {
                if let Some(d) = x.checked_sub(mn) {
                    r_off.push(d);
                } else {
                    off_ok = false;
                    break;
                }
            }
            if off_ok {
                let e_off = est_ints(&r_off) + 2;
                if e_off < best_est {
                    best_est = e_off;
                    best_kind = 4;
                    best_p = (0, 0, 0, mn);
                    best_res = r_off;
                }
            }

            // kind 1: delta
            let mut r_d = Vec::with_capacity(m);
            r_d.push(ns[0]);
            let mut d_ok = true;
            for i in 1..m {
                if let Some(d) = ns[i].checked_sub(ns[i - 1]) {
                    r_d.push(d);
                } else {
                    d_ok = false;
                    break;
                }
            }
            if d_ok {
                let e_d = est_ints(&r_d);
                if e_d < best_est {
                    best_est = e_d;
                    best_kind = 1;
                    best_res = r_d;
                }
            }

            for j in 0..ci {
                let Some((scj, ref nj)) = col_nums[j] else {
                    continue;
                };
                // kind 2: diff from earlier col j (same scale)
                if scj == sc {
                    let mut r_df = Vec::with_capacity(m);
                    let mut ok = true;
                    for i in 0..m {
                        if let Some(d) = ns[i].checked_sub(nj[i]) {
                            r_df.push(d);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let e_df = est_ints(&r_df) + 1;
                        if e_df < best_est {
                            best_est = e_df;
                            best_kind = 2;
                            best_p = (j, 0, 0, 0);
                            best_res = r_df;
                        }
                    }
                }
                // kind 5: OLS linear
                if nj.iter().all(|&x| x > 0) && ns.iter().all(|&x| x >= 0) {
                    let mx: f64 = nj.iter().map(|&v| v as f64).sum::<f64>() / m as f64;
                    let my: f64 = ns.iter().map(|&v| v as f64).sum::<f64>() / m as f64;
                    let (mut num, mut den) = (0.0f64, 0.0f64);
                    for i in 0..m {
                        let dx = nj[i] as f64 - mx;
                        num += dx * (ns[i] as f64 - my);
                        den += dx * dx;
                    }
                    if den > 1.0 {
                        let af = ((num / den) * 1024.0).round();
                        let bf = (my - (af / 1024.0) * mx).round();
                        if af.is_finite()
                            && bf.is_finite()
                            && af >= i32::MIN as f64
                            && af <= i32::MAX as f64
                            && bf >= i32::MIN as f64
                            && bf <= i32::MAX as f64
                        {
                            let a = af as i64;
                            let b = bf as i64;
                            let mut r_lin = Vec::with_capacity(m);
                            let mut ok = true;
                            for i in 0..m {
                                let Some(prod) = (a as i128).checked_mul(nj[i] as i128) else {
                                    ok = false;
                                    break;
                                };
                                let pred = ((prod >> 10) as i64).checked_add(b);
                                match pred.and_then(|pr| ns[i].checked_sub(pr)) {
                                    Some(d) => r_lin.push(d),
                                    None => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                let e_lin = est_ints(&r_lin) + 6;
                                if e_lin < best_est {
                                    best_est = e_lin;
                                    best_kind = 5;
                                    best_p = (j, 0, 0, (a << 32) | (b & 0xFFFF_FFFF));
                                    best_res = r_lin;
                                }
                            }
                        }
                    }
                }
                // kind 6: online last-seen residual given col j
                {
                    let mut last: HashMap<i64, i64> = HashMap::new();
                    let mut r_lu = Vec::with_capacity(m);
                    let mut prev_v = 0i64;
                    let mut ok = true;
                    for i in 0..m {
                        let pred = last.get(&nj[i]).copied().unwrap_or(prev_v);
                        if let Some(d) = ns[i].checked_sub(pred) {
                            r_lu.push(d);
                        } else {
                            ok = false;
                            break;
                        }
                        last.insert(nj[i], ns[i]);
                        prev_v = ns[i];
                    }
                    if ok {
                        let e_lu = est_ints(&r_lu) + 1;
                        if e_lu < best_est {
                            best_est = e_lu;
                            best_kind = 6;
                            best_p = (j, 0, 0, 0);
                            best_res = r_lu;
                        }
                    }
                }
            }
            // kind 3: bilinear a * (b + c) / (2 * mul * 10^sc_a), mul in {1, 100}
            if (3..=16).contains(&ci) {
                for ja in 0..ci {
                    let Some((sca, ref na)) = col_nums[ja] else {
                        continue;
                    };
                    for &pct_mul in &[1i128, 100i128] {
                        let mut div = 2i128 * pct_mul;
                        for _ in 0..sca {
                            div *= 10;
                        }
                        for jb in 0..ci {
                            if jb == ja {
                                continue;
                            }
                            let Some((scb, ref nb)) = col_nums[jb] else {
                                continue;
                            };
                            if scb != sc {
                                continue;
                            }
                            for jc in (jb + 1)..ci {
                                if jc == ja {
                                    continue;
                                }
                                let Some((scc, ref nc)) = col_nums[jc] else {
                                    continue;
                                };
                                if scc != sc {
                                    continue;
                                }
                                let mut r_bi = Vec::with_capacity(m);
                                let mut ok = true;
                                for i in 0..m {
                                    let sum_bc = (nb[i] as i128).checked_add(nc[i] as i128);
                                    let prod = sum_bc.and_then(|s| (na[i] as i128).checked_mul(s));
                                    let pred = prod
                                        .and_then(|pr| pr.checked_add(div / 2))
                                        .map(|pr| pr / div)
                                        .and_then(|q| i64::try_from(q).ok());
                                    match pred.and_then(|pr| ns[i].checked_sub(pr)) {
                                        Some(d) => r_bi.push(d),
                                        None => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok {
                                    let e_bi = est_ints(&r_bi) + 4;
                                    if e_bi < best_est {
                                        best_est = e_bi;
                                        best_kind = 3;
                                        best_p = (ja, jb, jc, div as i64);
                                        best_res = r_bi;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Sorted numeric dictionary (mode 3)
            let mut suniq = ns.clone();
            suniq.sort_unstable();
            suniq.dedup();
            let sdict_est = if !suniq.is_empty() && suniq.len() <= 255 {
                let mut dvals = Vec::with_capacity(suniq.len());
                dvals.push(suniq[0]);
                let mut dok = true;
                for k in 1..suniq.len() {
                    if let Some(d) = suniq[k].checked_sub(suniq[k - 1]) {
                        dvals.push(d);
                    } else {
                        dok = false;
                        break;
                    }
                }
                if dok {
                    let smap: HashMap<i64, u32> = suniq
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| (v, k as u32))
                        .collect();
                    let mut cnts = vec![0usize; suniq.len()];
                    for &v in ns {
                        cnts[smap[&v] as usize] += 1;
                    }
                    let h: f64 = cnts
                        .iter()
                        .filter(|&&c| c > 0)
                        .map(|&c| -(c as f64) * (c as f64 / m as f64).log2())
                        .sum();
                    (h / 8.0) as usize + est_ints(&dvals) + 2
                } else {
                    usize::MAX
                }
            } else {
                usize::MAX
            };
            col_nums[ci] = Some((sc, ns.clone()));
            if sdict_est < best_est && sdict_est <= dict_est && suniq.len() <= 255 {
                meta.push(3);
                meta.push(sc);
                meta.push(suniq.len() as u8);
                let mut dvals = Vec::with_capacity(suniq.len());
                dvals.push(suniq[0]);
                for k in 1..suniq.len() {
                    dvals.push(suniq[k] - suniq[k - 1]);
                }
                enc_ints(&dvals, &mut rc);
                let smap: HashMap<i64, u32> = suniq
                    .iter()
                    .enumerate()
                    .map(|(k, &v)| (v, k as u32))
                    .collect();
                let sidx: Vec<u32> = ns.iter().map(|&v| smap[&v]).collect();
                enc_syms_exact(&sidx, suniq.len(), &mut rc);
            } else if dict_ok && dict_est < best_est {
                meta.push(1);
                meta.push(uvec.len() as u8);
                let mut db = Vec::new();
                for uv in &uvec {
                    db.push(uv.len() as u8);
                    db.extend_from_slice(uv);
                }
                put_uvar(&mut meta, db.len() as u64);
                enc_bytes_o1(&db, &mut rc);
                enc_syms_exact(&idx_seq, uvec.len(), &mut rc);
            } else {
                meta.push(2);
                meta.push(sc);
                meta.push(best_kind);
                match best_kind {
                    2 | 6 => meta.push(best_p.0 as u8),
                    3 => {
                        meta.push(best_p.0 as u8);
                        meta.push(best_p.1 as u8);
                        meta.push(best_p.2 as u8);
                        put_uvar(&mut meta, best_p.3 as u64);
                    }
                    4 => put_uvar(&mut meta, zz_enc(best_p.3)),
                    5 => {
                        meta.push(best_p.0 as u8);
                        meta.extend_from_slice(&best_p.3.to_le_bytes());
                    }
                    _ => {}
                }
                enc_ints(&best_res, &mut rc);
            }
        } else if dict_ok {
            meta.push(1);
            meta.push(uvec.len() as u8);
            let mut db = Vec::new();
            for uv in &uvec {
                db.push(uv.len() as u8);
                db.extend_from_slice(uv);
            }
            put_uvar(&mut meta, db.len() as u64);
            enc_bytes_o1(&db, &mut rc);
            enc_syms_exact(&idx_seq, uvec.len(), &mut rc);
        } else {
            meta.push(0);
            let mut blob = Vec::new();
            for v in vals {
                put_uvar(&mut blob, v.len() as u64);
                blob.extend_from_slice(v);
            }
            put_uvar(&mut meta, blob.len() as u64);
            enc_bytes_o1(&blob, &mut rc);
        }
    }
    let body = rc.finish();
    let mut out = Vec::with_capacity(meta.len() + body.len());
    out.extend_from_slice(&meta);
    out.extend_from_slice(&body);
    if out.len() >= raw.len() {
        None
    } else {
        Some(out)
    }
}

/// Hardened `CVN3` decoder; strictly checks `expected_len` and all internal bounds.
pub fn decode_cvna_tiny_payload(arch: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    if expected_len as u64 > MAX_CLUSTER_UNCOMP_BYTES || expected_len > MAX_CVN3_BYTES {
        return Err(IsaError::CorruptStream("CVN3 expected_len exceeds cap"));
    }
    if arch.len() < 8 {
        return Err(IsaError::UnexpectedEof);
    }
    if &arch[..4] != b"CVN3" {
        return Err(IsaError::CorruptStream("CVN3 bad magic"));
    }
    let raw_len = u32::from_le_bytes([arch[4], arch[5], arch[6], arch[7]]) as usize;
    if raw_len != expected_len {
        return Err(IsaError::CorruptStream("CVN3 raw_len mismatch"));
    }
    let mut p = 8usize;
    let ncols = usize::try_from(get_uvar(arch, &mut p)?)
        .map_err(|_| IsaError::CorruptStream("CVN3 ncols overflow"))?;
    let m = usize::try_from(get_uvar(arch, &mut p)?)
        .map_err(|_| IsaError::CorruptStream("CVN3 row count overflow"))?;
    if !(2..=MAX_CVN3_COLS).contains(&ncols)
        || m.checked_mul(ncols).is_none_or(|c| c > MAX_CVN3_CELLS)
    {
        return Err(IsaError::CorruptStream("CVN3 table dimensions out of bounds"));
    }
    let eol_len = *arch.get(p).ok_or(IsaError::UnexpectedEof)? as usize;
    p += 1;
    if eol_len > 2 {
        return Err(IsaError::CorruptStream("CVN3 invalid eol_len"));
    }
    let eol_end = p.checked_add(eol_len).ok_or(IsaError::UnexpectedEof)?;
    let eol = arch.get(p..eol_end).ok_or(IsaError::UnexpectedEof)?;
    p = eol_end;
    let pre_len = usize::try_from(get_uvar(arch, &mut p)?)
        .map_err(|_| IsaError::CorruptStream("CVN3 pre_len overflow"))?;
    let suf_len = usize::try_from(get_uvar(arch, &mut p)?)
        .map_err(|_| IsaError::CorruptStream("CVN3 suf_len overflow"))?;
    if pre_len.checked_add(suf_len).is_none_or(|t| t > raw_len) {
        return Err(IsaError::CorruptStream("CVN3 prefix/suffix exceeds raw_len"));
    }

    #[derive(Clone)]
    enum CDesc {
        Raw(usize),
        Cat(usize, usize),
        NumDict(u8, usize),
        Num(u8, u8, usize, usize, usize, i64),
    }
    let mut descs = Vec::with_capacity(ncols);
    for ci in 0..ncols {
        let mode = *arch.get(p).ok_or(IsaError::UnexpectedEof)?;
        p += 1;
        match mode {
            0 => {
                let bl = usize::try_from(get_uvar(arch, &mut p)?)
                    .map_err(|_| IsaError::CorruptStream("CVN3 raw blob len overflow"))?;
                descs.push(CDesc::Raw(bl));
            }
            1 => {
                let nu = *arch.get(p).ok_or(IsaError::UnexpectedEof)? as usize;
                p += 1;
                let dbl = usize::try_from(get_uvar(arch, &mut p)?)
                    .map_err(|_| IsaError::CorruptStream("CVN3 dict blob len overflow"))?;
                descs.push(CDesc::Cat(nu, dbl));
            }
            3 => {
                let sc = *arch.get(p).ok_or(IsaError::UnexpectedEof)?;
                let nu = *arch.get(p + 1).ok_or(IsaError::UnexpectedEof)? as usize;
                p += 2;
                if sc > MAX_DEC_SCALE || nu == 0 {
                    return Err(IsaError::CorruptStream("CVN3 invalid NumDict header"));
                }
                descs.push(CDesc::NumDict(sc, nu));
            }
            2 => {
                let sc = *arch.get(p).ok_or(IsaError::UnexpectedEof)?;
                let kind = *arch.get(p + 1).ok_or(IsaError::UnexpectedEof)?;
                p += 2;
                if sc > MAX_DEC_SCALE {
                    return Err(IsaError::CorruptStream("CVN3 invalid scale"));
                }
                let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0i64);
                match kind {
                    0 | 1 => {}
                    2 | 6 => {
                        p0 = *arch.get(p).ok_or(IsaError::UnexpectedEof)? as usize;
                        p += 1;
                        if p0 >= ci {
                            return Err(IsaError::CorruptStream("CVN3 bad column dependency"));
                        }
                    }
                    3 => {
                        p0 = *arch.get(p).ok_or(IsaError::UnexpectedEof)? as usize;
                        p1 = *arch.get(p + 1).ok_or(IsaError::UnexpectedEof)? as usize;
                        p2 = *arch.get(p + 2).ok_or(IsaError::UnexpectedEof)? as usize;
                        p += 3;
                        if p0 >= ci || p1 >= ci || p2 >= ci {
                            return Err(IsaError::CorruptStream("CVN3 bad bilinear dependency"));
                        }
                        let dv = get_uvar(arch, &mut p)?;
                        p3 = i64::try_from(dv)
                            .map_err(|_| IsaError::CorruptStream("CVN3 bad bilinear div"))?;
                        if p3 <= 0 {
                            return Err(IsaError::CorruptStream("CVN3 non-positive bilinear div"));
                        }
                    }
                    4 => {
                        p3 = zz_dec(get_uvar(arch, &mut p)?);
                    }
                    5 => {
                        p0 = *arch.get(p).ok_or(IsaError::UnexpectedEof)? as usize;
                        let end = p.checked_add(9).ok_or(IsaError::UnexpectedEof)?;
                        let sb = arch.get(p + 1..end).ok_or(IsaError::UnexpectedEof)?;
                        p3 = i64::from_le_bytes([
                            sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7],
                        ]);
                        p = end;
                        if p0 >= ci {
                            return Err(IsaError::CorruptStream("CVN3 bad linear dependency"));
                        }
                    }
                    _ => return Err(IsaError::CorruptStream("CVN3 unknown num kind")),
                }
                descs.push(CDesc::Num(sc, kind, p0, p1, p2, p3));
            }
            _ => return Err(IsaError::CorruptStream("CVN3 unknown column mode")),
        }
    }

    let mut rc = RcDec::new(&arch[p..]);
    let prefix = dec_bytes_o1(pre_len, raw_len, &mut rc)?;
    let suffix = dec_bytes_o1(suf_len, raw_len, &mut rc)?;
    let mut cols: Vec<Vec<Vec<u8>>> = Vec::with_capacity(ncols);
    let mut col_nums: Vec<Option<(u8, Vec<i64>)>> = vec![None; ncols];
    let max_col_blob = raw_len.saturating_add(m.saturating_mul(2));

    for ci in 0..ncols {
        match descs[ci] {
            CDesc::Raw(bl) => {
                let blob = dec_bytes_o1(bl, max_col_blob, &mut rc)?;
                let mut bp = 0usize;
                let mut cv = Vec::with_capacity(m);
                for _ in 0..m {
                    let l = usize::try_from(get_uvar(&blob, &mut bp)?)
                        .map_err(|_| IsaError::CorruptStream("CVN3 raw cell len overflow"))?;
                    let end = bp.checked_add(l).ok_or(IsaError::UnexpectedEof)?;
                    let slice = blob.get(bp..end).ok_or(IsaError::UnexpectedEof)?;
                    cv.push(slice.to_vec());
                    bp = end;
                }
                cols.push(cv);
            }
            CDesc::Cat(nu, dbl) => {
                let db = dec_bytes_o1(dbl, raw_len.saturating_add(512), &mut rc)?;
                let mut bp = 0usize;
                let mut dv = Vec::with_capacity(nu);
                for _ in 0..nu {
                    let l = *db.get(bp).ok_or(IsaError::UnexpectedEof)? as usize;
                    bp += 1;
                    let end = bp.checked_add(l).ok_or(IsaError::UnexpectedEof)?;
                    let slice = db.get(bp..end).ok_or(IsaError::UnexpectedEof)?;
                    dv.push(slice.to_vec());
                    bp = end;
                }
                let idxs = dec_syms_exact(m, nu, &mut rc)?;
                let mut cv = Vec::with_capacity(m);
                for &id in &idxs {
                    let entry = dv
                        .get(id as usize)
                        .ok_or(IsaError::CorruptStream("CVN3 cat idx oob"))?;
                    cv.push(entry.clone());
                }
                for sc in 0..=MAX_DEC_SCALE {
                    let mut pd = Vec::with_capacity(nu);
                    let mut ok = true;
                    for u in &dv {
                        if let Some(iv) = parse_dec_exact(u, sc) {
                            pd.push(iv);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        col_nums[ci] = Some((sc, idxs.iter().map(|&id| pd[id as usize]).collect()));
                        break;
                    }
                }
                cols.push(cv);
            }
            CDesc::NumDict(sc, nu) => {
                let dvals = dec_ints(nu, &mut rc)?;
                let mut suniq = Vec::with_capacity(nu);
                let mut acc = 0i64;
                for d in dvals {
                    acc = acc
                        .checked_add(d)
                        .ok_or(IsaError::CorruptStream("CVN3 dict delta overflow"))?;
                    suniq.push(acc);
                }
                let idxs = dec_syms_exact(m, nu, &mut rc)?;
                let mut ns = Vec::with_capacity(m);
                for &id in &idxs {
                    let v = *suniq
                        .get(id as usize)
                        .ok_or(IsaError::CorruptStream("CVN3 numdict idx oob"))?;
                    ns.push(v);
                }
                let cv: Vec<Vec<u8>> = ns
                    .iter()
                    .map(|&v| fmt_dec_min(v, sc).into_bytes())
                    .collect();
                col_nums[ci] = Some((sc, ns));
                cols.push(cv);
            }
            CDesc::Num(sc, kind, p0, p1, p2, p3) => {
                let res = dec_ints(m, &mut rc)?;
                let mut ns = Vec::with_capacity(m);
                match kind {
                    0 => ns.extend_from_slice(&res),
                    1 => {
                        let mut acc = 0i64;
                        for r in res {
                            acc = acc
                                .checked_add(r)
                                .ok_or(IsaError::CorruptStream("CVN3 delta overflow"))?;
                            ns.push(acc);
                        }
                    }
                    2 => {
                        let nj = &col_nums[p0]
                            .as_ref()
                            .ok_or(IsaError::CorruptStream("CVN3 missing col dep"))?
                            .1;
                        for i in 0..m {
                            ns.push(
                                res[i]
                                    .checked_add(nj[i])
                                    .ok_or(IsaError::CorruptStream("CVN3 diff overflow"))?,
                            );
                        }
                    }
                    3 => {
                        let na = &col_nums[p0]
                            .as_ref()
                            .ok_or(IsaError::CorruptStream("CVN3 missing bilinear a"))?
                            .1;
                        let nb = &col_nums[p1]
                            .as_ref()
                            .ok_or(IsaError::CorruptStream("CVN3 missing bilinear b"))?
                            .1;
                        let nc = &col_nums[p2]
                            .as_ref()
                            .ok_or(IsaError::CorruptStream("CVN3 missing bilinear c"))?
                            .1;
                        let div = p3 as i128;
                        for i in 0..m {
                            let sbc = (nb[i] as i128)
                                .checked_add(nc[i] as i128)
                                .ok_or(IsaError::CorruptStream("CVN3 bilinear sum overflow"))?;
                            let prod = (na[i] as i128)
                                .checked_mul(sbc)
                                .and_then(|v| v.checked_add(div / 2))
                                .ok_or(IsaError::CorruptStream("CVN3 bilinear mul overflow"))?;
                            let pred = i64::try_from(prod / div)
                                .map_err(|_| IsaError::CorruptStream("CVN3 bilinear cast"))?;
                            ns.push(
                                res[i]
                                    .checked_add(pred)
                                    .ok_or(IsaError::CorruptStream("CVN3 bilinear add overflow"))?,
                            );
                        }
                    }
                    4 => {
                        for r in res {
                            ns.push(
                                r.checked_add(p3)
                                    .ok_or(IsaError::CorruptStream("CVN3 min-offset overflow"))?,
                            );
                        }
                    }
                    5 => {
                        let nj = &col_nums[p0]
                            .as_ref()
                            .ok_or(IsaError::CorruptStream("CVN3 missing linear dep"))?
                            .1;
                        let a = p3 >> 32;
                        let b = (p3 as i32) as i64;
                        for i in 0..m {
                            let prod = (a as i128)
                                .checked_mul(nj[i] as i128)
                                .ok_or(IsaError::CorruptStream("CVN3 linear mul overflow"))?;
                            let pred = ((prod >> 10) as i64)
                                .checked_add(b)
                                .ok_or(IsaError::CorruptStream("CVN3 linear add overflow"))?;
                            ns.push(
                                res[i]
                                    .checked_add(pred)
                                    .ok_or(IsaError::CorruptStream("CVN3 linear res overflow"))?,
                            );
                        }
                    }
                    6 => {
                        let nj = &col_nums[p0]
                            .as_ref()
                            .ok_or(IsaError::CorruptStream("CVN3 missing lookup dep"))?
                            .1;
                        let mut last: HashMap<i64, i64> = HashMap::new();
                        let mut prev_v = 0i64;
                        for i in 0..m {
                            let pred = last.get(&nj[i]).copied().unwrap_or(prev_v);
                            let v = res[i]
                                .checked_add(pred)
                                .ok_or(IsaError::CorruptStream("CVN3 lookup overflow"))?;
                            ns.push(v);
                            last.insert(nj[i], v);
                            prev_v = v;
                        }
                    }
                    _ => return Err(IsaError::CorruptStream("CVN3 unknown num kind")),
                }
                let cv: Vec<Vec<u8>> = ns
                    .iter()
                    .map(|&v| fmt_dec_min(v, sc).into_bytes())
                    .collect();
                col_nums[ci] = Some((sc, ns));
                cols.push(cv);
            }
        }
    }

    let mut out = Vec::with_capacity(raw_len);
    out.extend_from_slice(&prefix);
    for ri in 0..m {
        for ci in 0..ncols {
            if ci > 0 {
                out.push(b',');
            }
            if out.len().saturating_add(cols[ci][ri].len()) > raw_len {
                return Err(IsaError::CorruptStream("CVN3 output exceeds raw_len"));
            }
            out.extend_from_slice(&cols[ci][ri]);
        }
        if out.len().saturating_add(eol.len()) > raw_len {
            return Err(IsaError::CorruptStream("CVN3 output exceeds raw_len"));
        }
        out.extend_from_slice(eol);
    }
    if out.len().saturating_add(suffix.len()) > raw_len {
        return Err(IsaError::CorruptStream("CVN3 output exceeds raw_len"));
    }
    out.extend_from_slice(&suffix);
    if out.len() != raw_len {
        return Err(IsaError::CorruptStream("CVN3 raw_len mismatch"));
    }
    Ok(out)
}
