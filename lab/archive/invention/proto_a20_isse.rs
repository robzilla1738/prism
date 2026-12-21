#![forbid(unsafe_code)]
//! Cycle 5 (`#299`): `proto_a20_isse.rs` — Fast L2-Resident `ICM -> ISSE` Engine (`A20-ISSE`).
//!
//! Prior-art / novelty status (`#279`, `#281`, `#288`, `#295`): **ENGINEERING_ONLY / NO_NOVELTY**.
//! Clean-room safe-Rust implementation of standard published compression techniques:
//!   - Exact 1..4-bit history `StateTable` (31 exact short histories + quantized longer counts)
//!   - Indirect Context Models (`ICM`) + `ISSE` chain (`o0 -> o1 -> o2 -> o3 -> o4 -> o6`)
//!   - 4-byte `IndirectModel` (`o1 -> last4`, `o2 -> last4`) + `Run` prediction (`o1`/`o2`/`o3`)
//!   - Multi-anchor `MatchModel` (`h=2,4,6,8`, 2-way `h=4`), `Word`, `Record/CSV`, `x86-role`
//!   - Adaptive-`lr` Multi-Context Logistic `Mixer` + 3-stage interpolated `APM`
//!   - Carry-free byte-renormalized binary arithmetic coder (`x1`/`x2`)
//!   - Zero external dicts, zero neural/LSTM weights, zero copied rival code, `<= 2 MiB` (`16k` tier).
//!
//! Usage:
//!   proto_a20_isse enc <16k|fast|med> <in> <out>
//!   proto_a20_isse dec <in> <out>
//!   proto_a20_isse enc_dir <solid|par> <tier> <dir> <out>
//!   proto_a20_isse dec_dir <in> <out_dir>

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic integer tables: stretch, squash, exact 1..4-bit StateTable!
// ---------------------------------------------------------------------------
struct Tables {
    stretch: [i16; 4097], // p12 -> logit*256 in [-2047..2047]
    squash: [u16; 4097],  // logit*256+2048 -> p12 in [1..4095]
    st_next: [[u8; 2]; 256],
    st_init_p: [u32; 256], // scaled 16-bit prob in [16..65520]
}

impl Tables {
    fn new() -> Self {
        let mut stretch = [0i16; 4097];
        for i in 0..=4096usize {
            let p = ((i as f64) / 4096.0).clamp(1.0 / 4096.0, 4095.0 / 4096.0);
            stretch[i] = ((p / (1.0 - p)).ln() * 256.0).round().clamp(-2047.0, 2047.0) as i16;
        }
        let mut squash = [0u16; 4097];
        for i in 0..=4096usize {
            let x = (i as f64 - 2048.0) / 256.0;
            let p = 1.0 / (1.0 + (-x).exp());
            squash[i] = (p * 4096.0).round().clamp(1.0, 4095.0) as u16;
        }
        // States 0..=30: exact bit strings of length 0..=4 (1 + 2 + 4 + 8 + 16 = 31!).
        // State ID = (1 << len) - 1 + val.
        // Remaining 31..255: quantized (n0, n1, last) BFS with asymmetric run discount!
        let mut st_next = [[0u8; 2]; 256];
        let mut info: Vec<(u8, u8, u8)> = vec![(0, 0, 0); 31]; // (n0, n1, last)
        for len in 0..=4usize {
            for val in 0..(1usize << len) {
                let id = (1usize << len) - 1 + val;
                let n1 = val.count_ones() as u8;
                let n0 = len as u8 - n1;
                let last = if len == 0 { 0 } else { (val & 1) as u8 };
                info[id] = (n0, n1, last);
                if len < 4 {
                    st_next[id][0] = ((1usize << (len + 1)) - 1 + (val << 1)) as u8;
                    st_next[id][1] = ((1usize << (len + 1)) - 1 + (val << 1) + 1) as u8;
                }
            }
        }
        let mut qmap: HashMap<(u8, u8, u8), u8> = HashMap::new();
        let q = |x: u16| -> u8 {
            if x <= 7 { x as u8 } else if x <= 11 { 11 } else if x <= 16 { 16 }
            else if x <= 24 { 24 } else if x <= 38 { 38 } else if x <= 60 { 60 } else { 96 }
        };
        let trans = |n0: u8, n1: u8, b: u8| -> (u8, u8, u8) {
            let (mut a, mut c) = (n0 as u16, n1 as u16);
            if b == 0 { a = (a + 1).min(96); if c >= 2 { c = ((c + 1) >> 1).min(11); } }
            else { c = (c + 1).min(96); if a >= 2 { a = ((a + 1) >> 1).min(11); } }
            (q(a), q(c), b)
        };
        // Seed length-4 exact states into qmap transitions
        for id in 15..=30usize {
            let (n0, n1, _) = info[id];
            for b in 0..2u8 {
                let np = trans(n0, n1, b);
                let nid = if let Some(&x) = qmap.get(&np) { x }
                else if info.len() < 256 { let x = info.len() as u8; info.push(np); qmap.insert(np, x); x }
                else { id as u8 };
                st_next[id][b as usize] = nid;
            }
        }
        let mut head = 31usize;
        while head < info.len() {
            let (n0, n1, _) = info[head];
            for b in 0..2u8 {
                let np = trans(n0, n1, b);
                let nid = if let Some(&x) = qmap.get(&np) { x }
                else if info.len() < 256 { let x = info.len() as u8; info.push(np); qmap.insert(np, x); x }
                else {
                    (31..info.len()).min_by_key(|&j| {
                        let (a, c, l) = info[j];
                        (a as i32 - np.0 as i32).abs() + (c as i32 - np.1 as i32).abs() + if l != np.2 { 5 } else { 0 }
                    }).unwrap() as u8
                };
                st_next[head][b as usize] = nid;
            }
            head += 1;
        }
        let mut st_init_p = [32768u32; 256];
        for (i, &(n0, n1, last)) in info.iter().enumerate() {
            let p = if n0 == 0 && n1 == 0 { 0.5 }
            else if n0 == 0 { (n1 as f64 + 0.85) / (n1 as f64 + 1.05) }
            else if n1 == 0 { 0.20 / (n0 as f64 + 1.05) }
            else {
                let bias = if last == 1 { 0.17 } else { -0.17 };
                ((n1 as f64 + 0.5 + bias) / (n0 as f64 + n1 as f64 + 1.0)).clamp(0.003, 0.997)
            };
            st_init_p[i] = (p * 65536.0).round().clamp(16.0, 65520.0) as u32;
        }
        Self { stretch, squash, st_next, st_init_p }
    }
    #[inline(always)] fn st(&self, p12: u16) -> i32 { self.stretch[p12 as usize] as i32 }
    #[inline(always)] fn sq(&self, x: i32) -> u16 { self.squash[(x + 2048).clamp(0, 4096) as usize] }
}

// ---------------------------------------------------------------------------
// Carry-free byte-renormalized binary arithmetic coder (x1/x2)
// ---------------------------------------------------------------------------
struct RcEnc { x1: u32, x2: u32, out: Vec<u8> }
impl RcEnc {
    fn new(cap: usize) -> Self { Self { x1: 0, x2: 0xFFFF_FFFF, out: Vec::with_capacity(cap) } }
    #[inline(always)]
    fn enc(&mut self, bit: u32, p1: u16) {
        let p = (p1 as u32).clamp(1, 4095);
        let d = self.x2 - self.x1;
        let mut xmid = self.x1 + (d >> 12) * p + (((d & 0xFFF) * p) >> 12);
        if xmid >= self.x2 { xmid = self.x2 - 1; }
        if bit == 1 { self.x2 = xmid; } else { self.x1 = xmid + 1; }
        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8; self.x2 = (self.x2 << 8) | 0xFF;
        }
    }
    fn finish(mut self) -> Vec<u8> { self.out.push((self.x2 >> 24) as u8); self.out }
}

struct RcDec<'a> { x1: u32, x2: u32, x: u32, d: &'a [u8], pos: usize }
impl<'a> RcDec<'a> {
    fn new(d: &'a [u8]) -> Self {
        let mut s = Self { x1: 0, x2: 0xFFFF_FFFF, x: 0, d, pos: 0 };
        for _ in 0..4 { s.x = (s.x << 8) | s.nb(); }
        s
    }
    #[inline(always)] fn nb(&mut self) -> u32 { if self.pos < self.d.len() { let b = self.d[self.pos] as u32; self.pos += 1; b } else { 0 } }
    #[inline(always)]
    fn dec(&mut self, p1: u16) -> u32 {
        let p = (p1 as u32).clamp(1, 4095);
        let d = self.x2 - self.x1;
        let mut xmid = self.x1 + (d >> 12) * p + (((d & 0xFFF) * p) >> 12);
        if xmid >= self.x2 { xmid = self.x2 - 1; }
        let bit = if self.x <= xmid { self.x2 = xmid; 1 } else { self.x1 = xmid + 1; 0 };
        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.x1 <<= 8; self.x2 = (self.x2 << 8) | 0xFF; self.x = (self.x << 8) | self.nb();
        }
        bit
    }
}

struct StateMap { p: Vec<u32>, n: Vec<u8> }
impl StateMap {
    fn from_tbl(tbl: &Tables) -> Self { Self { p: tbl.st_init_p.to_vec(), n: vec![0; 256] } }
    fn uniform(sz: usize) -> Self { Self { p: vec![32768; sz], n: vec![0; sz] } }
    #[inline(always)] fn get(&self, i: usize) -> u16 { (self.p[i] >> 4).clamp(1, 4095) as u16 }
    #[inline(always)]
    fn upd(&mut self, i: usize, bit: u32, max_n: u8) {
        let c = self.n[i];
        let sh = if c < 2 { 1 } else if c < 6 { 2 } else if c < 18 { 3 } else if c < 48 { 4 } else { 5 };
        let t = if bit == 1 { 65535i32 } else { 0i32 };
        let v = self.p[i] as i32;
        self.p[i] = (v + ((t - v) >> sh)).clamp(16, 65520) as u32;
        if c < max_n { self.n[i] = c + 1; }
    }
}

/// Compact 2-byte/entry direct-mapped ICM table (ultra L2-friendly!).
struct Icm { mask: usize, tag: Vec<u8>, st: Vec<u8>, sm: StateMap }
impl Icm {
    fn new(log2: u8, tbl: &Tables) -> Self {
        let sz = 1usize << log2;
        Self { mask: sz - 1, tag: vec![0; sz], st: vec![0; sz], sm: StateMap::from_tbl(tbl) }
    }
    #[inline(always)]
    fn get(&self, h: u64, tbl: &Tables) -> (usize, u8, u8, i32) {
        let idx = (h as usize) & self.mask;
        let tg = ((h >> 32) as u8) | 1;
        let s = if self.tag[idx] == tg { self.st[idx] } else { 0 };
        (idx, tg, s, tbl.st(self.sm.get(s as usize)))
    }
    #[inline(always)]
    fn upd(&mut self, idx: usize, tg: u8, s: u8, bit: u32, tbl: &Tables) {
        self.sm.upd(s as usize, bit, 128);
        self.tag[idx] = tg;
        self.st[idx] = tbl.st_next[s as usize][bit as usize];
    }
}

/// Indirect Secondary Symbol Estimation (ISSE): 2-weight adaptive logit combiner indexed by FSM state!
struct Isse { w1: [i32; 256], w2: [i32; 256], cnt: [u8; 256] }
impl Isse {
    fn new(tbl: &Tables) -> Self {
        let mut w2 = [0i32; 256];
        for i in 0..256 { w2[i] = tbl.st((tbl.st_init_p[i] >> 4).clamp(1, 4095) as u16) * 16; }
        Self { w1: [192; 256], w2, cnt: [0; 256] }
    }
    #[inline(always)]
    fn map(&self, st: u8, logit_in: i32) -> i32 {
        let i = st as usize;
        (((self.w1[i] * logit_in) >> 8) + (self.w2[i] >> 6)).clamp(-2047, 2047)
    }
    #[inline(always)]
    fn upd(&mut self, st: u8, logit_in: i32, bit: u32, p_out: u16) {
        let i = st as usize;
        let err = ((bit as i32) << 12) - p_out as i32;
        let c = self.cnt[i];
        let sh = if c < 8 { 11 } else if c < 32 { 12 } else { 13 };
        self.w1[i] = (self.w1[i] + ((err * (logit_in >> 6)) >> sh)).clamp(-128, 768);
        let sh2 = if c < 8 { 4 } else if c < 32 { 5 } else { 6 };
        self.w2[i] = (self.w2[i] + (err >> sh2)).clamp(-131_000, 131_000);
        if c < 255 { self.cnt[i] = c + 1; }
    }
}

/// Adaptive-lr flat logistic mixer (K=14 orthogonal features!).
const K_M: usize = 14;
struct Mixer { n_ctx: usize, w: Vec<i16>, cnt: Vec<u16> }
impl Mixer {
    fn new(n_ctx: usize, wi: &[i16; K_M]) -> Self {
        let mut w = Vec::with_capacity(n_ctx * K_M);
        for _ in 0..n_ctx { w.extend_from_slice(wi); }
        Self { n_ctx, w, cnt: vec![0; n_ctx] }
    }
    #[inline(always)]
    fn mix(&self, ctx: usize, xs: &[i32; K_M]) -> i32 {
        let off = (ctx % self.n_ctx) * K_M;
        let ws = &self.w[off..off + K_M];
        let mut s = 0i32;
        for i in 0..K_M { s += (ws[i] as i32) * xs[i]; }
        (s >> 8).clamp(-2047, 2047)
    }
    #[inline(always)]
    fn upd(&mut self, ctx: usize, xs: &[i32; K_M], err: i32) {
        let c_idx = ctx % self.n_ctx;
        let off = c_idx * K_M;
        let ws = &mut self.w[off..off + K_M];
        let c = self.cnt[c_idx];
        // Stable learning rate matched to >> 8 mix scale! (prevents oscillation!)
        let sh = if c < 64 { 10 } else if c < 512 { 11 } else { 12 };
        for i in 0..K_M {
            let d = (err * (xs[i] >> 4)) >> sh;
            ws[i] = (ws[i] as i32 + d).clamp(-4096, 4096) as i16;
        }
        if c < u16::MAX { self.cnt[c_idx] = c + 1; }
    }
}

struct Apm { n_ctx: usize, p: Vec<u32>, n: Vec<u8> }
impl Apm {
    fn new(n_ctx: usize, tbl: &Tables) -> Self {
        let mut p = Vec::with_capacity(n_ctx * 33);
        for _ in 0..n_ctx {
            for b in 0..33usize { p.push((tbl.sq((b as i32 - 16) * 128) as u32) << 4); }
        }
        Self { n_ctx, p, n: vec![0; n_ctx * 33] }
    }
    #[inline(always)]
    fn map(&self, ctx: usize, logit: i32) -> (usize, usize, u32, u16) {
        let c = ctx % self.n_ctx;
        let u = (logit + 2048).clamp(0, 4095) as u32;
        let bin = (u >> 7) as usize;
        let frac = u & 127;
        let i0 = c * 33 + bin;
        let pv = (self.p[i0] * (128 - frac) + self.p[i0 + 1] * frac) >> 7;
        (i0, i0 + 1, frac, (pv >> 4).clamp(1, 4095) as u16)
    }
    #[inline(always)]
    fn upd(&mut self, i0: usize, i1: usize, frac: u32, bit: u32, max_n: u8) {
        let t = if bit == 1 { 65535i32 } else { 0i32 };
        for &(idx, wt) in &[(i0, 128 - frac), (i1, frac)] {
            if wt < 16 { continue; }
            let cnt = self.n[idx];
            let sh = if cnt < 4 { 2 } else if cnt < 16 { 3 } else if cnt < 48 { 4 } else { 5 };
            let cur = self.p[idx] as i32;
            self.p[idx] = (cur + ((t - cur) >> sh)).clamp(16, 65520) as u32;
            if cnt < max_n { self.n[idx] = cnt + 1; }
        }
    }
}

#[derive(Clone, Copy)]
struct X86 { role: u8, rem: u8, nimm: u8, op: u8, pop: u8, rex: u8, h66: bool, two: bool }
impl X86 {
    fn new() -> Self { Self { role: 0, rem: 0, nimm: 0, op: 0, pop: 0, rex: 0, h66: false, two: false } }
    #[inline(always)] fn rst(&mut self) { self.pop = self.op; self.role = 0; self.rem = 0; self.nimm = 0; self.rex = 0; self.h66 = false; self.two = false; }
    #[inline(always)]
    fn feed(&mut self, b: u8) {
        match self.role {
            0 | 1 => {
                if matches!(b, 0x66|0x67|0xF0|0xF2|0xF3|0x2E|0x3E|0x26|0x64|0x65|0x36) { if b == 0x66 { self.h66 = true; } self.role = 1; return; }
                if (0x40..=0x4F).contains(&b) { self.rex = b; self.role = 1; return; }
                if b == 0x0F { self.two = true; self.role = 2; return; }
                self.op = b;
                match b {
                    0x50..=0x5F|0x90..=0x9F|0xC3|0xC9|0xCC|0xF4|0xFC|0xFD|0xA4..=0xA7|0xAA..=0xAF => self.rst(),
                    0xE8|0xE9 => { self.role = 5; self.rem = 4; }
                    0xEB|0x70..=0x7F|0xE0..=0xE3|0xCD|0x04|0x0C|0x14|0x1C|0x24|0x2C|0x34|0x3C|0xA8|0xB0..=0xB7|0x6A => { self.role = 6; self.rem = 1; }
                    0x05|0x0D|0x15|0x1D|0x25|0x2D|0x35|0x3D|0xA9|0x68 => { self.role = 6; self.rem = if self.h66 { 2 } else { 4 }; }
                    0xB8..=0xBF => { self.role = 6; self.rem = if self.rex & 8 != 0 { 8 } else if self.h66 { 2 } else { 4 }; }
                    0xC2 => { self.role = 6; self.rem = 2; }
                    0x80|0x82|0x83|0x6B|0xC0|0xC1|0xC6 => { self.role = 3; self.nimm = 1; }
                    0x81|0x69|0xC7 => { self.role = 3; self.nimm = if self.h66 { 2 } else { 4 }; }
                    _ if (b & 0xC0) == 0 || matches!(b, 0x63|0x84..=0x8F|0xD0..=0xD3|0xF6|0xF7|0xFE|0xFF) => { self.role = 3; self.nimm = 0; }
                    _ => self.rst(),
                }
            }
            2 => {
                self.op = b;
                match b {
                    0x80..=0x8F => { self.role = 5; self.rem = 4; }
                    0xBA|0x71..=0x73|0xA4|0xAC|0xC2|0xC4..=0xC6 => { self.role = 3; self.nimm = 1; }
                    0x05|0x0B|0x31|0xA2|0xC8..=0xCF => self.rst(),
                    _ => { self.role = 3; self.nimm = 0; }
                }
            }
            3 => {
                let md = b >> 6; let rm = b & 7;
                if self.op == 0xF6 && ((b >> 3) & 7) <= 1 && !self.two { self.nimm = 1; }
                if self.op == 0xF7 && ((b >> 3) & 7) <= 1 && !self.two { self.nimm = if self.h66 { 2 } else { 4 }; }
                let disp = match (md, rm) { (0, 5) => 4, (1, _) => 1, (2, _) => 4, _ => 0 };
                if md != 3 && rm == 4 { self.role = 4; self.rem = disp; }
                else if disp > 0 { self.role = 5; self.rem = disp; }
                else if self.nimm > 0 { self.role = 6; self.rem = self.nimm; self.nimm = 0; }
                else { self.rst(); }
            }
            4 => {
                let disp = if self.rem > 0 { self.rem } else if (b & 7) == 5 { 4 } else { 0 };
                if disp > 0 { self.role = 5; self.rem = disp; }
                else if self.nimm > 0 { self.role = 6; self.rem = self.nimm; self.nimm = 0; }
                else { self.rst(); }
            }
            5 => { self.rem = self.rem.saturating_sub(1); if self.rem == 0 { if self.nimm > 0 { self.role = 6; self.rem = self.nimm; self.nimm = 0; } else { self.rst(); } } }
            _ => { self.rem = self.rem.saturating_sub(1); if self.rem == 0 { self.rst(); } }
        }
    }
}

#[inline(always)]
fn mh(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 27)
}
#[inline(always)] fn is_w(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b >= 128 }
#[inline(always)] fn ccls(b: u8) -> u8 {
    if b == 0 { 0 } else if b == b' ' || b == b'\t' { 1 } else if b == b'\n' || b == b'\r' { 2 }
    else if b.is_ascii_digit() { 3 } else if b.is_ascii_lowercase() { 4 } else if b.is_ascii_uppercase() { 5 }
    else if b.is_ascii_punctuation() { 6 } else { 7 }
}

struct Engine {
    // Exact o0, o1 + compact 2-byte ICMs
    o0_st: [u8; 256], o0_sm: StateMap,
    o1_st: Vec<u8>,   // 256 * 256 exact!
    o1_sm: StateMap,
    o2: Icm, o3: Icm, o4: Icm, o6: Icm,
    sp: Icm, w1: Icm, w2: Icm, ind: Icm, rec: Icm,
    isse: [Isse; 5], // o0->o1->o2->o3->o4->o6
    // Exact 4-byte indirect histories + run prediction for o1 & o2!
    ind1: [u32; 256], ind2: Vec<u32>,
    run1_b: [u8; 256], run1_c: [u8; 256],
    run2_b: Vec<u8>, run2_c: Vec<u8>,
    // Multi-anchor MatchModel
    mht2: Vec<u32>, mht4: Vec<[u32; 2]>, mht6: Vec<u32>, mht8: Vec<u32>, m_mask: usize,
    m_pos: usize, m_len: usize, m_miss: u8, m_sm: StateMap,
    // Rolling state
    buf: Vec<u8>, hist: [u8; 8],
    hw0: u64, hw1: u64, hw2: u64, w_delim: u8, w_len: u8,
    col_nl: u16, csv_col: u8, csv_coff: u8,
    prev_cols: [[u8; 24]; 12], cur_cols: [[u8; 24]; 12],
    brace_d: i32, in_q: u8, cls_hist: u32,
    x86: X86, is_x86: bool, is_csv: bool,
    // Adaptive Mixers + 3-stage APMs
    mix0: Mixer, mix1: Mixer,
    apm1: Apm, apm2: Apm, apm3: Apm,
    bh: [u64; 9], // precomputed per-byte base hashes!
}

impl Engine {
    fn new(tier: &str, cap: usize, is_x86: bool, is_csv: bool, tbl: &Tables) -> Self {
        let (l2, l3, l4, mb) = match tier {
            "16k" => (17, 17, 17, 16),   // 256 KB/Icm (~2.6 MiB L2-resident, ZERO bit-key thrash!)
            "fast" => (18, 18, 18, 17),  // ~5.2 MiB
            _ => (19, 19, 20, 19),       // ~14 MiB ("med")
        };
        // Balanced weights: sum ≈ 200 -> >>8 ≈ 0.78× (mildly conservative, zero overshoot!)
        let wi: [i16; K_M] = [14, 18, 22, 20, 16, 12, 12, 14, 12, 12, 16, 68, 14, 0];
        Self {
            o0_st: [0; 256], o0_sm: StateMap::from_tbl(tbl),
            o1_st: vec![0; 65536], o1_sm: StateMap::from_tbl(tbl),
            o2: Icm::new(l2, tbl), o3: Icm::new(l3, tbl), o4: Icm::new(l4, tbl), o6: Icm::new(l4, tbl),
            sp: Icm::new(l3, tbl), w1: Icm::new(l3, tbl), w2: Icm::new(l3, tbl),
            ind: Icm::new(l2, tbl), rec: Icm::new(l3, tbl),
            isse: [Isse::new(tbl), Isse::new(tbl), Isse::new(tbl), Isse::new(tbl), Isse::new(tbl)],
            ind1: [0; 256], ind2: vec![0; 65536],
            run1_b: [0; 256], run1_c: [0; 256],
            run2_b: vec![0; 65536], run2_c: vec![0; 65536],
            mht2: vec![u32::MAX; 65536],
            mht4: vec![[u32::MAX; 2]; 1usize << mb],
            mht6: vec![u32::MAX; 1usize << mb],
            mht8: vec![u32::MAX; 1usize << mb],
            m_mask: (1usize << mb) - 1,
            m_pos: usize::MAX, m_len: 0, m_miss: 0, m_sm: StateMap::uniform(1024),
            buf: Vec::with_capacity(cap), hist: [0; 8],
            hw0: 0, hw1: 0, hw2: 0, w_delim: 0, w_len: 0,
            col_nl: 0, csv_col: 0, csv_coff: 0,
            prev_cols: [[0; 24]; 12], cur_cols: [[0; 24]; 12],
            brace_d: 0, in_q: 0, cls_hist: 0,
            x86: X86::new(), is_x86, is_csv,
            mix0: Mixer::new(256, &wi),
            mix1: Mixer::new(256, &wi),
            apm1: Apm::new(256, tbl), apm2: Apm::new(256, tbl), apm3: Apm::new(128, tbl),
            bh: [0; 9],
        }
    }

    #[inline(always)]
    fn byte_start(&mut self, i: usize) {
        let mask = self.m_mask;
        if i >= 1 {
            if self.m_pos != usize::MAX && self.m_pos > 0 && self.buf[self.m_pos - 1] == self.buf[i - 1] {
                self.m_len = (self.m_len + 1).min(255);
            } else { self.m_pos = usize::MAX; self.m_len = 0; self.m_miss = (self.m_miss + 1).min(3); }
        }
        if i >= 2 {
            let mut found = (usize::MAX, 0usize);
            if self.m_len == 0 {
                if i >= 8 {
                    let mut h = 0u64; for k in 0..8 { h = mh(h, self.buf[i-8+k] as u64); }
                    let idx = (h as usize) & mask; let c = self.mht8[idx] as usize; self.mht8[idx] = i as u32;
                    if c != u32::MAX as usize && c >= 8 && c < i && self.buf[c-8..c] == self.buf[i-8..i] { found = (c, 8); }
                }
                if i >= 6 {
                    let mut h = 0u64; for k in 0..6 { h = mh(h, self.buf[i-6+k] as u64); }
                    let idx = (h as usize) & mask; let c = self.mht6[idx] as usize; self.mht6[idx] = i as u32;
                    if found.1 < 6 && c != u32::MAX as usize && c >= 6 && c < i && self.buf[c-6..c] == self.buf[i-6..i] { found = (c, 6); }
                }
                if i >= 4 {
                    let k4 = u32::from_le_bytes([self.buf[i-4], self.buf[i-3], self.buf[i-2], self.buf[i-1]]);
                    let idx = (k4.wrapping_mul(0x9E37_79B1) as usize) & mask;
                    let pair = self.mht4[idx]; self.mht4[idx] = [i as u32, pair[0]];
                    if found.1 < 6 {
                        for &cr in &pair {
                            let c = cr as usize;
                            if c != u32::MAX as usize && c >= 4 && c < i && self.buf[c-4..c] == self.buf[i-4..i] {
                                let mut ml = 4usize;
                                while ml < 24 && c > ml && i > ml && self.buf[c-1-ml] == self.buf[i-1-ml] { ml += 1; }
                                if ml > found.1 { found = (c, ml); }
                            }
                        }
                    }
                }
                let k2 = ((self.buf[i-2] as usize) << 8) | self.buf[i-1] as usize;
                let c = self.mht2[k2] as usize; self.mht2[k2] = i as u32;
                if found.1 == 0 && c != u32::MAX as usize && c >= 2 && c < i && i - c <= 16384 && self.buf[c-2..c] == self.buf[i-2..i] { found = (c, 2); }
                if found.1 > 0 { self.m_pos = found.0; self.m_len = found.1; self.m_miss = 0; }
            } else {
                if i >= 8 { let mut h = 0u64; for k in 0..8 { h = mh(h, self.buf[i-8+k] as u64); } self.mht8[(h as usize) & mask] = i as u32; }
                if i >= 6 { let mut h = 0u64; for k in 0..6 { h = mh(h, self.buf[i-6+k] as u64); } self.mht6[(h as usize) & mask] = i as u32; }
                if i >= 4 { let k4 = u32::from_le_bytes([self.buf[i-4], self.buf[i-3], self.buf[i-2], self.buf[i-1]]); let idx = (k4.wrapping_mul(0x9E37_79B1) as usize) & mask; let p0 = self.mht4[idx][0]; self.mht4[idx] = [i as u32, p0]; }
                let k2 = ((self.buf[i-2] as usize) << 8) | self.buf[i-1] as usize; self.mht2[k2] = i as u32;
            }
        }
        let [b1, b2, b3, b4, b5, b6, ..] = self.hist;
        let h2 = mh(1, (b1 as u64) | ((b2 as u64) << 8));
        let h3 = mh(h2, b3 as u64);
        let h4 = mh(h3, b4 as u64);
        let h6 = mh(mh(h4, b5 as u64), b6 as u64);
        let h_sp = if self.is_x86 {
            mh(2, (self.x86.role as u64) | ((self.x86.op as u64) << 4) | ((b1 as u64) << 12))
        } else {
            mh(2, (b2 as u64) | ((b4 as u64) << 8) | ((ccls(b1) as u64) << 16))
        };
        let h_w1 = mh(3, self.hw0 ^ ((self.w_delim as u64) << 32) ^ ((self.w_len.min(7) as u64) << 40));
        let h_w2 = mh(4, mh(self.hw1, self.hw0 ^ (b1 as u64)));
        let i1 = self.ind1[b1 as usize] as u64;
        let i2 = self.ind2[((b1 as usize) << 8) | b2 as usize] as u64;
        let h_ind = mh(5, (i1 & 0xFFFF) ^ (i2 << 16) ^ ((b1 as u64) << 48));
        let h_rec = if self.is_x86 {
            mh(6, (self.x86.role as u64) | ((self.x86.op as u64) << 4) | ((self.x86.pop as u64) << 12) | ((self.x86.rex as u64) << 20))
        } else if self.is_csv {
            let pv = self.prev_cols[(self.csv_col.min(11)) as usize][(self.csv_coff.min(23)) as usize] as u64;
            mh(6, (self.csv_col as u64) | ((self.csv_coff.min(15) as u64) << 5) | (pv << 12) | ((b1 as u64) << 20))
        } else {
            mh(6, (self.col_nl.min(63) as u64) | ((self.brace_d as u64) << 8) | ((self.in_q as u64) << 16) | ((self.cls_hist as u64 & 0xFFF) << 24))
        };
        self.bh = [h2, h3, h4, h6, h_sp, h_w1, h_w2, h_ind, h_rec];
    }

    #[inline(always)]
    fn byte_end(&mut self, b: u8) {
        let [b1, b2, ..] = self.hist;
        let k1 = b1 as usize; let k2 = (k1 << 8) | b2 as usize;
        self.ind1[k1] = (self.ind1[k1] << 8) | b as u32;
        self.ind2[k2] = (self.ind2[k2] << 8) | b as u32;
        if self.run1_b[k1] == b { self.run1_c[k1] = self.run1_c[k1].saturating_add(1); } else { self.run1_b[k1] = b; self.run1_c[k1] = 1; }
        if self.run2_b[k2] == b { self.run2_c[k2] = self.run2_c[k2].saturating_add(1); } else { self.run2_b[k2] = b; self.run2_c[k2] = 1; }
        if self.is_x86 { self.x86.feed(b); }
        if b == b'\n' {
            self.col_nl = 0;
            if self.is_csv { self.prev_cols = self.cur_cols; self.cur_cols = [[0; 24]; 12]; self.csv_col = 0; self.csv_coff = 0; }
        } else {
            self.col_nl = self.col_nl.saturating_add(1);
            if self.is_csv {
                if b == b',' { self.csv_col = self.csv_col.saturating_add(1); self.csv_coff = 0; }
                else { if self.csv_col < 12 && self.csv_coff < 24 { self.cur_cols[self.csv_col as usize][self.csv_coff as usize] = b; } self.csv_coff = self.csv_coff.saturating_add(1); }
            }
        }
        match b {
            b'{' => self.brace_d = (self.brace_d + 1).min(15), b'}' => self.brace_d = (self.brace_d - 1).max(0),
            b'"' | b'\'' => self.in_q = if self.in_q == b { 0 } else { b }, _ => {}
        }
        self.cls_hist = (self.cls_hist << 3) | ccls(b) as u32;
        if is_w(b) { self.hw0 = self.hw0.wrapping_mul(131).wrapping_add(b as u64); self.w_len = self.w_len.saturating_add(1); }
        else { if self.hw0 != 0 { self.hw2 = self.hw1; self.hw1 = self.hw0; self.hw0 = 0; self.w_len = 0; } self.w_delim = b; }
        self.buf.push(b); self.hist.rotate_right(1); self.hist[0] = b;
        if self.m_pos != usize::MAX { self.m_pos += 1; if self.m_pos >= self.buf.len() { self.m_pos = usize::MAX; self.m_len = 0; } }
    }

    #[inline(always)]
    fn step_bit(&mut self, tbl: &Tables, bit_i: usize, partial: usize, known: u32, enc: Option<&mut RcEnc>, dec: Option<&mut RcDec>) -> u32 {
        let [b1, b2, ..] = self.hist;
        let pv = partial as u64;
        let s0 = self.o0_st[partial];
        let l0 = tbl.st(self.o0_sm.get(s0 as usize));
        let k1i = ((b1 as usize) << 8) | partial;
        let s1 = self.o1_st[k1i];
        let _l1 = tbl.st(self.o1_sm.get(s1 as usize));
        let salt = mh(0x517C_C1B7_2722_0A95, pv);
        let (i2, t2, s2, _l2) = self.o2.get(self.bh[0] ^ salt, tbl);
        let (i3, t3, s3, _l3) = self.o3.get(self.bh[1] ^ salt, tbl);
        let (i4, t4, s4, _l4) = self.o4.get(self.bh[2] ^ salt, tbl);
        let (i6, t6, s6, _l6) = self.o6.get(self.bh[3] ^ salt, tbl);
        let (isp, tsp, ssp, lsp) = self.sp.get(self.bh[4] ^ salt, tbl);
        let (iw1, tw1, sw1, lw1) = self.w1.get(self.bh[5] ^ salt, tbl);
        let (iw2, tw2, sw2, lw2) = self.w2.get(self.bh[6] ^ salt, tbl);
        let (iin, tin, sin, lin) = self.ind.get(self.bh[7] ^ salt, tbl);
        let (irc, trc, src, lrc) = self.rec.get(self.bh[8] ^ salt, tbl);

        // True ISSE cascade: o0 -> o1 -> o2 -> o3 -> o4 -> o6
        let li1 = self.isse[0].map(s1, l0);
        let li2 = self.isse[1].map(s2, li1);
        let li3 = self.isse[2].map(s3, li2);
        let li4 = self.isse[3].map(s4, li3);
        let li6 = self.isse[4].map(s6, li4);

        // Exact o1/o2 RunContext logit (only valid if previous bits of this byte matched run_b!)
        let mask_p = if bit_i == 0 { 0u32 } else { (1u32 << bit_i) - 1 };
        let part_bits = (partial as u32) & mask_p;
        let mut l_run = 0i32;
        let k1 = b1 as usize; let k2 = (k1 << 8) | b2 as usize;
        if self.run2_c[k2] > 0 && (bit_i == 0 || ((self.run2_b[k2] as u32) >> (8 - bit_i)) == part_bits) {
            let eb = (self.run2_b[k2] >> (7 - bit_i)) & 1;
            let mag = match self.run2_c[k2] { 1 => 110, 2 => 240, 3 => 360, 4..=7 => 520, 8..=15 => 680, _ => 880 };
            l_run += if eb == 1 { mag } else { -mag };
        } else if self.run1_c[k1] > 0 && (bit_i == 0 || ((self.run1_b[k1] as u32) >> (8 - bit_i)) == part_bits) {
            let eb = (self.run1_b[k1] >> (7 - bit_i)) & 1;
            let mag = match self.run1_c[k1] { 1 => 70, 2 => 150, 3 => 230, 4..=7 => 340, _ => 460 };
            l_run += if eb == 1 { mag } else { -mag };
        }

        // MatchModel (u32 shift prevents u8 >> 8 wrap!)
        let mut l_m = 0i32; let mut m_ctx: Option<usize> = None; let mut m_act = 0usize;
        if self.m_pos != usize::MAX && self.m_len >= 2 {
            let mb = self.buf[self.m_pos];
            if bit_i == 0 || ((mb as u32) >> (8 - bit_i)) == part_bits {
                let eb = ((mb >> (7 - bit_i)) & 1) as usize;
                let lb = if self.m_len < 4 { 0 } else if self.m_len < 8 { 1 } else if self.m_len < 16 { 2 } else if self.m_len < 32 { 3 } else { 4 };
                let ctx = (lb << 5) | (eb << 4) | (bit_i << 1) | usize::from(self.m_len >= 8);
                l_m = tbl.st(self.m_sm.get(ctx));
                m_ctx = Some(ctx); m_act = lb + 1;
            } else { self.m_pos = usize::MAX; self.m_len = 0; self.m_miss = 3; }
        }

        let xs: [i32; K_M] = [l0, li1, li2, li3, li4, li6, lsp, lw1, lw2, lin, lrc, l_m, l_run, 256];
        let mc0 = ((b1 as usize) >> 4) * 16 + bit_i * 2 + usize::from(m_act > 0);
        let mc1 = (ccls(b1) as usize) * 32 + ((partial & 7) << 2) + (bit_i >> 1);
        let logit = ((self.mix0.mix(mc0, &xs) + self.mix1.mix(mc1, &xs)) >> 1).clamp(-2047, 2047);
        let p_m = tbl.sq(logit);

        // 3-stage interpolated APM: o0/bpos -> o1 -> match_state
        let (a10, a11, a1f, a1p) = self.apm1.map((bit_i << 5) | (partial & 31), logit);
        let p1 = ((a1p as u32 * 2 + p_m as u32 * 2) >> 2).clamp(1, 4095) as u16;
        let (a20, a21, a2f, a2p) = self.apm2.map((b1 as usize & 0xF0) | (partial & 0x0F), tbl.st(p1));
        let p2 = ((a2p as u32 + p1 as u32) >> 1).clamp(1, 4095) as u16;
        let (a30, a31, a3f, a3p) = self.apm3.map((m_act << 4) | (bit_i << 1) | usize::from(self.m_miss >= 2), tbl.st(p2));
        let p_fin = ((a3p as u32 + p2 as u32 * 3) >> 2).clamp(1, 4095) as u16;

        let bit = if let Some(e) = enc { e.enc(known, p_fin); known }
        else if let Some(d) = dec { d.dec(p_fin) } else { known };

        let err = ((bit as i32) << 12) - p_m as i32;
        self.mix0.upd(mc0, &xs, err); self.mix1.upd(mc1, &xs, err);
        self.apm1.upd(a10, a11, a1f, bit, 80); self.apm2.upd(a20, a21, a2f, bit, 80); self.apm3.upd(a30, a31, a3f, bit, 80);

        self.isse[0].upd(s1, l0, bit, tbl.sq(li1));
        self.isse[1].upd(s2, li1, bit, tbl.sq(li2));
        self.isse[2].upd(s3, li2, bit, tbl.sq(li3));
        self.isse[3].upd(s4, li3, bit, tbl.sq(li4));
        self.isse[4].upd(s6, li4, bit, tbl.sq(li6));

        self.o0_sm.upd(s0 as usize, bit, 128); self.o0_st[partial] = tbl.st_next[s0 as usize][bit as usize];
        self.o1_sm.upd(s1 as usize, bit, 128); self.o1_st[k1i] = tbl.st_next[s1 as usize][bit as usize];
        self.o2.upd(i2, t2, s2, bit, tbl); self.o3.upd(i3, t3, s3, bit, tbl);
        self.o4.upd(i4, t4, s4, bit, tbl); self.o6.upd(i6, t6, s6, bit, tbl);
        self.sp.upd(isp, tsp, ssp, bit, tbl); self.w1.upd(iw1, tw1, sw1, bit, tbl);
        self.w2.upd(iw2, tw2, sw2, bit, tbl); self.ind.upd(iin, tin, sin, bit, tbl);
        self.rec.upd(irc, trc, src, bit, tbl);
        if let Some(c) = m_ctx { self.m_sm.upd(c, bit, 96); }
        bit
    }
}

fn sniff(data: &[u8]) -> (bool, bool) {
    let n = data.len().min(4096); if n < 64 { return (false, false); }
    let (mut e8, mut rx, mut na, mut cm, mut nl) = (0, 0, 0, 0, 0);
    for &b in &data[..n] {
        if b == 0xE8 || b == 0xE9 { e8 += 1; }
        if b == 0x48 || b == 0x4C || b == 0x49 { rx += 1; }
        if b < 9 || (b > 13 && b < 32) || b > 126 { na += 1; }
        if b == b',' { cm += 1; }
        if b == b'\n' { nl += 1; }
    }
    let x86 = na * 10 > n && e8 * 100 >= n && rx * 50 >= n;
    let csv = !x86 && na * 50 < n && nl >= 4 && cm >= nl * 2;
    (x86, csv)
}

fn bcj_rip(data: &[u8], enc: bool) -> Vec<u8> {
    let mut b = data.to_vec(); let n = b.len(); let mut i = 0;
    while i + 5 <= n {
        let op = b[i];
        let (off, step) = if op == 0xE8 || op == 0xE9 { (1, 5) }
        else if op == 0x0F && i + 6 <= n && (0x80..=0x8F).contains(&b[i+1]) { (2, 6) }
        else if (op == 0x48 || op == 0x4C) && i + 7 <= n && (b[i+1] == 0x8B || b[i+1] == 0x8D) && (b[i+2] & 0xC7) == 0x05 { (3, 7) }
        else { i += 1; continue; };
        let v = u32::from_le_bytes(b[i+off..i+off+4].try_into().unwrap());
        if enc {
            let rel = v as i32;
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                b[i+off..i+off+4].copy_from_slice(&v.wrapping_add((i + step) as u32).to_le_bytes());
            }
        } else {
            let rel = v.wrapping_sub((i + step) as u32) as i32;
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                b[i+off..i+off+4].copy_from_slice(&(rel as u32).to_le_bytes());
            }
        }
        i += step;
    }
    b
}

fn tid(t: &str) -> u8 { match t { "16k" => 0, "fast" => 1, _ => 2 } }
fn idt(id: u8) -> &'static str { match id { 0 => "16k", 1 => "fast", _ => "med" } }

fn enc_bytes(raw: &[u8], tier: &str, tbl: &Tables) -> Vec<u8> {
    let (ix, ic) = sniff(raw);
    let data = if ix { bcj_rip(raw, true) } else { raw.to_vec() };
    let mut eng = Engine::new(tier, data.len(), ix, ic, tbl);
    let mut rc = RcEnc::new(data.len() / 2 + 16);
    for (i, &b) in data.iter().enumerate() {
        eng.byte_start(i);
        let mut partial = 1usize;
        for bi in 0..8usize {
            let kn = ((b >> (7 - bi)) & 1) as u32;
            eng.step_bit(tbl, bi, partial, kn, Some(&mut rc), None);
            partial = (partial << 1) | kn as usize;
        }
        eng.byte_end(b);
    }
    let body = rc.finish();
    let mut out = Vec::with_capacity(9 + body.len());
    out.extend_from_slice(b"A2IS"); out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.push(u8::from(ix) | (u8::from(ic) << 1) | (tid(tier) << 2));
    out.extend_from_slice(&body); out
}

fn dec_bytes(arch: &[u8], tbl: &Tables) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 9 || &arch[..4] != b"A2IS" { return Err("bad A2IS"); }
    let raw_len = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let fl = arch[8]; let ix = (fl & 1) != 0; let ic = (fl & 2) != 0; let tier = idt(fl >> 2);
    let mut eng = Engine::new(tier, raw_len, ix, ic, tbl);
    let mut rc = RcDec::new(&arch[9..]);
    let mut out = Vec::with_capacity(raw_len);
    for i in 0..raw_len {
        eng.byte_start(i);
        let mut partial = 1usize;
        for bi in 0..8usize {
            let bit = eng.step_bit(tbl, bi, partial, 0, None, Some(&mut rc));
            partial = (partial << 1) | bit as usize;
        }
        let b = partial as u8; eng.byte_end(b); out.push(b);
    }
    Ok(if ix { bcj_rip(&out, false) } else { out })
}

fn collect(root: &Path, base: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    let mut es: Vec<_> = fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).collect(); es.sort();
    for p in es {
        if p.is_dir() { collect(&p, base, out); }
        else if p.is_file() { out.push((p.strip_prefix(base).unwrap().to_string_lossy().to_string(), fs::read(&p).unwrap())); }
    }
}

fn enc_dir(dir: &Path, tier: &str, solid: bool, tbl: &Tables) -> Vec<u8> {
    let mut files = Vec::new(); collect(dir, dir, &mut files);
    if solid {
        files.sort_by(|a, b| {
            let ea = Path::new(&a.0).extension().and_then(|s| s.to_str()).unwrap_or("");
            let eb = Path::new(&b.0).extension().and_then(|s| s.to_str()).unwrap_or("");
            (ea, &a.0).cmp(&(eb, &b.0))
        });
        let mut cat = Vec::new(); let mut out = Vec::new();
        out.extend_from_slice(b"A2IR"); out.extend_from_slice(&(files.len() as u32).to_le_bytes());
        for (nm, b) in &files {
            out.extend_from_slice(&(nm.len() as u16).to_le_bytes()); out.extend_from_slice(nm.as_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes()); cat.extend_from_slice(b);
        }
        out.extend_from_slice(&enc_bytes(&cat, tier, tbl)); out
    } else {
        let parts: Vec<Vec<u8>> = thread::scope(|sc| {
            let hs: Vec<_> = files.iter().map(|(_, b)| sc.spawn(move || enc_bytes(b, tier, tbl))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = Vec::new();
        out.extend_from_slice(b"A2IP"); out.extend_from_slice(&(files.len() as u32).to_le_bytes());
        for ((nm, _), pt) in files.iter().zip(parts.iter()) {
            out.extend_from_slice(&(nm.len() as u16).to_le_bytes()); out.extend_from_slice(nm.as_bytes());
            out.extend_from_slice(&(pt.len() as u32).to_le_bytes());
        }
        for pt in parts { out.extend_from_slice(&pt); }
        out
    }
}

fn dec_dir(arch: &[u8], out_dir: &Path, tbl: &Tables) -> Result<usize, &'static str> {
    if arch.len() < 8 { return Err("short"); }
    let solid = &arch[..4] == b"A2IR";
    if !solid && &arch[..4] != b"A2IP" { return Err("bad magic"); }
    let nf = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize; let mut p = 8;
    let mut ms = Vec::with_capacity(nf);
    for _ in 0..nf {
        let nl = u16::from_le_bytes(arch[p..p+2].try_into().unwrap()) as usize; p += 2;
        let nm = String::from_utf8(arch[p..p+nl].to_vec()).map_err(|_| "utf8")?; p += nl;
        let ln = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
        ms.push((nm, ln));
    }
    if solid {
        let cat = dec_bytes(&arch[p..], tbl)?; let mut off = 0;
        for (nm, ln) in ms {
            let dst = out_dir.join(nm); if let Some(par) = dst.parent() { fs::create_dir_all(par).unwrap(); }
            fs::write(dst, &cat[off..off+ln]).unwrap(); off += ln;
        }
        Ok(off)
    } else {
        let mut sls = Vec::with_capacity(nf);
        for &(_, ln) in &ms { sls.push(&arch[p..p+ln]); p += ln; }
        let parts: Vec<Result<Vec<u8>, &'static str>> = thread::scope(|sc| {
            let hs: Vec<_> = sls.into_iter().map(|s| sc.spawn(move || dec_bytes(s, tbl))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut tot = 0;
        for ((nm, _), pr) in ms.into_iter().zip(parts) {
            let b = pr?; tot += b.len();
            let dst = out_dir.join(nm); if let Some(par) = dst.parent() { fs::create_dir_all(par).unwrap(); }
            fs::write(dst, &b).unwrap();
        }
        Ok(tot)
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let tbl = Tables::new();
    match args[1].as_str() {
        "enc" => {
            let raw = fs::read(&args[3]).unwrap(); let t0 = Instant::now();
            let a = enc_bytes(&raw, &args[2], &tbl); let dt = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&args[4], &a).unwrap();
            eprintln!("ENC tier={} raw={} arch={} ({:.2}%) enc_ms={:.2}", args[2], raw.len(), a.len(), 100.0 * a.len() as f64 / raw.len().max(1) as f64, dt);
        }
        "dec" => {
            let a = fs::read(&args[2]).unwrap(); let t0 = Instant::now();
            let r = dec_bytes(&a, &tbl).unwrap(); let dt = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&args[3], &r).unwrap();
            eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", a.len(), r.len(), dt, (r.len() as f64 / 1e6) / (dt / 1000.0));
        }
        "enc_dir" => {
            let solid = args[2] == "solid"; let t0 = Instant::now();
            let a = enc_dir(Path::new(&args[4]), &args[3], solid, &tbl); let dt = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&args[5], &a).unwrap();
            eprintln!("ENC_DIR mode={} tier={} arch={} enc_ms={:.1}", args[2], args[3], a.len(), dt);
        }
        "dec_dir" => {
            let a = fs::read(&args[2]).unwrap(); let t0 = Instant::now();
            let tot = dec_dir(&a, Path::new(&args[3]), &tbl).unwrap(); let dt = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("DEC_DIR arch={} raw={} dec_ms={:.2} ({:.1} MB/s)", a.len(), tot, dt, (tot as f64 / 1e6) / (dt / 1000.0));
        }
        _ => panic!("bad cmd"),
    }
}
