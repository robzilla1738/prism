#![forbid(unsafe_code)]
//! Cycle 3 Contender `A20` (`SPP` — Sparse L2-Resident Predictor Program, `#275`)
//! + `A17-Striped` parallel chunking & optional warm-start seed ablation (`#271`).
//!
//! Prior-art / novelty status (`#279`): **ENGINEERING_ONLY / NO_NOVELTY**
//! Credits: Mahoney `PAQ8` / `ZPAQ` (`.cfg` ZPAQL), Rhatushnyak `PAQ8PX`, `kaitz/paq8pxv`,
//! Byron Knoll `cmix`, `OpenZL` (Oct 2025), `StateSMix` (2026).
//! ZERO external dictionaries, ZERO model weights, 100% deterministic integer math (`cmp` exact!).
//!
//! Usage:
//!   proto_a20_spp enc <full|sparse> <K> <ckb|0> <seed_bytes|0> <in> <out>
//!   proto_a20_spp dec <in> <out>

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const PROB_BITS: u32 = 12;
const N_CAT: usize = 24;
const MAX_ACTIVE: usize = 24;

// ---------------------------------------------------------------------------
// Deterministic integer tables: stretch, squash, & 256-state bit-history FSM!
// ---------------------------------------------------------------------------
struct Tables {
    stretch: [i16; 4097], // p(0..=4096) -> logit * 256 in [-2047..2047]
    squash: [u16; 4097],  // logit*256 + 2048 -> p in 1..=4095
    st_next: [[u8; 2]; 256],
    st_init_p: [u16; 256],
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
        // Build clean deterministic 256-state bit-history table preserving run polarity!
        // State 0: (0,0,last=0)
        // Map (n0, n1, last) BFS up to 256 states using PAQ-like asymmetric discount!
        let mut states: Vec<(u8, u8, u8)> = vec![(0, 0, 0)];
        let mut s_map = std::collections::HashMap::new();
        s_map.insert((0u8, 0u8, 0u8), 0u8);
        let trans_pair = |n0: u8, n1: u8, b: u8| -> (u8, u8, u8) {
            let (mut a, mut c) = (n0 as u16, n1 as u16);
            if b == 0 {
                a += 1;
                if c >= 2 { c = ((c + 1) >> 1).min(12); }
                if a > 64 { a = 64; }
            } else {
                c += 1;
                if a >= 2 { a = ((a + 1) >> 1).min(12); }
                if c > 64 { c = 64; }
            }
            let q = |x: u16| -> u8 {
                if x <= 6 { x as u8 }
                else if x <= 10 { 10 } else if x <= 16 { 16 } else if x <= 28 { 28 } else if x <= 44 { 44 } else { 64 }
            };
            (q(a), q(c), b)
        };
        let mut st_next = [[0u8; 2]; 256];
        let mut head = 0usize;
        while head < states.len() && states.len() < 256 {
            let (n0, n1, _) = states[head];
            for b in 0..2u8 {
                let np = trans_pair(n0, n1, b);
                let id = if let Some(&id) = s_map.get(&np) {
                    id
                } else if states.len() < 256 {
                    let id = states.len() as u8;
                    states.push(np);
                    s_map.insert(np, id);
                    id
                } else {
                    head as u8
                };
                st_next[head][b as usize] = id;
            }
            head += 1;
        }
        // Finish any remaining transitions mapping to closest quantized state
        while head < states.len() {
            let (n0, n1, _) = states[head];
            for b in 0..2u8 {
                let np = trans_pair(n0, n1, b);
                let id = s_map.get(&np).copied().unwrap_or_else(|| {
                    // Nearest neighbor by (n0, n1, last)
                    (0..states.len()).min_by_key(|&j| {
                        let (a, c, l) = states[j];
                        (a as i32 - np.0 as i32).abs() + (c as i32 - np.1 as i32).abs() + if l != np.2 { 4 } else { 0 }
                    }).unwrap() as u8
                });
                st_next[head][b as usize] = id;
            }
            head += 1;
        }
        let mut st_init_p = [2048u16; 256];
        for (i, &(n0, n1, last)) in states.iter().enumerate() {
            // Sharper Laplace prior for pure runs (0, k) or (k, 0)!
            let p = if n0 == 0 && n1 == 0 {
                0.5
            } else if n0 == 0 {
                (n1 as f64 + 0.85) / (n1 as f64 + 1.05)
            } else if n1 == 0 {
                0.20 / (n0 as f64 + 1.05)
            } else {
                let bias = if last == 1 { 0.15 } else { -0.15 };
                ((n1 as f64 + 0.5 + bias) / (n0 as f64 + n1 as f64 + 1.0)).clamp(0.005, 0.995)
            };
            st_init_p[i] = (p * 4096.0).round().clamp(1.0, 4095.0) as u16;
        }
        Self { stretch, squash, st_next, st_init_p }
    }
    #[inline(always)]
    fn sq(&self, x: i32) -> u16 {
        self.squash[(x + 2048).clamp(0, 4096) as usize]
    }
}

// ---------------------------------------------------------------------------
// 32-bit binary arithmetic coder
// ---------------------------------------------------------------------------
struct BinEnc { low: u32, high: u32, pending: u32, out: Vec<u8>, bb: u8, bc: u8 }
impl BinEnc {
    fn new() -> Self { Self { low: 0, high: 0xFFFF_FFFF, pending: 0, out: Vec::new(), bb: 0, bc: 0 } }
    #[inline(always)] fn emit(&mut self, b: u32) {
        self.bb = (self.bb << 1) | (b as u8 & 1); self.bc += 1;
        if self.bc == 8 { self.out.push(self.bb); self.bb = 0; self.bc = 0; }
    }
    #[inline(always)] fn enc(&mut self, bit: u32, p1: u16) {
        let range = (self.high - self.low) as u64 + 1;
        let split = (self.low + (((range * (4096 - p1 as u64)) >> PROB_BITS) as u32).saturating_sub(1))
            .max(self.low).min(self.high.saturating_sub(1));
        if bit == 0 { self.high = split; } else { self.low = split + 1; }
        loop {
            if self.high < 0x8000_0000 { self.emit(0); while self.pending > 0 { self.emit(1); self.pending -= 1; } }
            else if self.low >= 0x8000_0000 { self.emit(1); while self.pending > 0 { self.emit(0); self.pending -= 1; } self.low -= 0x8000_0000; self.high -= 0x8000_0000; }
            else if self.low >= 0x4000_0000 && self.high < 0xC000_0000 { self.pending += 1; self.low -= 0x4000_0000; self.high -= 0x4000_0000; }
            else { break; }
            self.low <<= 1; self.high = (self.high << 1) | 1;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < 0x4000_0000 { self.emit(0); while self.pending > 0 { self.emit(1); self.pending -= 1; } }
        else { self.emit(1); while self.pending > 0 { self.emit(0); self.pending -= 1; } }
        if self.bc > 0 { self.out.push(self.bb << (8 - self.bc)); }
        self.out
    }
}

struct BinDec<'a> { low: u32, high: u32, code: u32, d: &'a [u8], bp: usize, bitp: u8 }
impl<'a> BinDec<'a> {
    fn new(d: &'a [u8]) -> Self {
        let mut s = Self { low: 0, high: 0xFFFF_FFFF, code: 0, d, bp: 0, bitp: 0 };
        for _ in 0..32 { s.code = (s.code << 1) | s.nb(); }
        s
    }
    #[inline(always)] fn nb(&mut self) -> u32 {
        if self.bp >= self.d.len() { return 0; }
        let b = (self.d[self.bp] >> (7 - self.bitp)) & 1; self.bitp += 1;
        if self.bitp == 8 { self.bitp = 0; self.bp += 1; }
        b as u32
    }
    #[inline(always)] fn dec(&mut self, p1: u16) -> u32 {
        let range = (self.high - self.low) as u64 + 1;
        let split = (self.low + (((range * (4096 - p1 as u64)) >> PROB_BITS) as u32).saturating_sub(1))
            .max(self.low).min(self.high.saturating_sub(1));
        let bit = if self.code <= split { self.high = split; 0 } else { self.low = split + 1; 1 };
        loop {
            if self.high < 0x8000_0000 {}
            else if self.low >= 0x8000_0000 { self.low -= 0x8000_0000; self.high -= 0x8000_0000; self.code -= 0x8000_0000; }
            else if self.low >= 0x4000_0000 && self.high < 0xC000_0000 { self.low -= 0x4000_0000; self.high -= 0x4000_0000; self.code -= 0x4000_0000; }
            else { break; }
            self.low <<= 1; self.high = (self.high << 1) | 1; self.code = (self.code << 1) | self.nb();
        }
        bit
    }
}

// ---------------------------------------------------------------------------
// Compact L2-resident StateMap + StateTable hash model!
// ---------------------------------------------------------------------------
struct StateMap {
    p: Vec<u32>, // fixed-point 22-bit prob (0..1<<22) + count in low 10 bits! Wait: separate u16 p (0..65535), u8 n!
    n: Vec<u8>,
}
impl StateMap {
    fn from_table(tbl: &Tables) -> Self {
        Self { p: tbl.st_init_p.iter().map(|&x| (x as u32) << 4).collect(), n: vec![0u8; 256] }
    }
    fn uniform(sz: usize) -> Self {
        Self { p: vec![32768u32; sz], n: vec![0u8; sz] }
    }
    #[inline(always)]
    fn get(&self, idx: usize) -> u16 {
        (self.p[idx] >> 4).clamp(1, 4095) as u16
    }
    #[inline(always)]
    fn update(&mut self, idx: usize, bit: u32, max_n: u8) {
        let target = if bit == 1 { 65535i32 } else { 0i32 };
        let cnt = self.n[idx];
        let sh = if cnt < 2 { 1 } else if cnt < 6 { 2 } else if cnt < 16 { 3 } else if cnt < 48 { 4 } else { 5 };
        let cur = self.p[idx] as i32;
        self.p[idx] = (cur + ((target - cur) >> sh)).clamp(16, 65520) as u32;
        if cnt < max_n { self.n[idx] = cnt + 1; }
    }
}

struct HashCtx {
    mask: usize,
    tags: Vec<u8>,  // compact 8-bit tag -> tiny L2 footprint!
    st: Vec<u8>,    // 1-byte FSM state!
    sm: StateMap,   // dedicated 256-entry StateMap per model!
}
impl HashCtx {
    fn new(log2_sz: u8, tbl: &Tables) -> Self {
        let sz = 1usize << log2_sz;
        Self { mask: sz - 1, tags: vec![0; sz], st: vec![0; sz], sm: StateMap::from_table(tbl) }
    }
    #[inline(always)]
    fn probe(&self, h: u64) -> (usize, u8, u8) {
        let idx = (h as usize) & self.mask;
        let tag = ((h >> 32) as u8) | 1;
        let s = if self.tags[idx] == tag { self.st[idx] } else { 0 };
        (idx, tag, s)
    }
    #[inline(always)]
    fn update(&mut self, idx: usize, tag: u8, old_s: u8, bit: u32, tbl: &Tables) {
        self.sm.update(old_s as usize, bit, 128);
        self.tags[idx] = tag;
        self.st[idx] = tbl.st_next[old_s as usize][bit as usize];
    }
}

// ---------------------------------------------------------------------------
// 2-stage SSE / APM (linearly interpolated over 17 logit bins!)
// ---------------------------------------------------------------------------
struct Apm {
    n_ctx: usize,
    bins: Vec<u32>, // n_ctx * 17 probs in 0..65535
    cnt: Vec<u8>,
}
impl Apm {
    fn new(n_ctx: usize, tbl: &Tables) -> Self {
        let mut bins = vec![0u32; n_ctx * 17];
        for c in 0..n_ctx {
            for b in 0..17usize {
                let logit = (b as i32 - 8) * 256; // -2048..+2048
                bins[c * 17 + b] = (tbl.sq(logit) as u32) << 4;
            }
        }
        Self { n_ctx, bins, cnt: vec![0u8; n_ctx * 17] }
    }
    #[inline(always)]
    fn map(&self, ctx: usize, logit: i32) -> (u16, usize, usize, i32) {
        let x = (logit + 2048).clamp(0, 4095);
        let bi = (x >> 8) as usize; // 0..15
        let w = x & 255;
        let base = (ctx % self.n_ctx) * 17 + bi;
        let p0 = self.bins[base] as i32;
        let p1 = self.bins[base + 1] as i32;
        let p = (p0 + (((p1 - p0) * w) >> 8)) >> 4;
        (p.clamp(1, 4095) as u16, base, base + 1, w)
    }
    #[inline(always)]
    fn update(&mut self, i0: usize, i1: usize, w: i32, bit: u32) {
        let target = if bit == 1 { 65535i32 } else { 0i32 };
        for (idx, wt) in [(i0, 256 - w), (i1, w)] {
            if wt < 32 { continue; }
            let c = self.cnt[idx];
            let sh = if c < 4 { 3 } else if c < 16 { 4 } else { 5 };
            let cur = self.bins[idx] as i32;
            self.bins[idx] = (cur + ((target - cur) >> sh)).clamp(16, 65520) as u32;
            if c < 64 { self.cnt[idx] = c + 1; }
        }
    }
}

#[inline(always)] fn mh(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 31; x = x.wrapping_mul(0x94D0_49BB_1331_11EB); x ^= x >> 28; x
}
#[inline(always)] fn is_word(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b == b'$' }
#[inline(always)] fn char_cls(b: u8) -> u8 {
    if b.is_ascii_lowercase() { 0 }
    else if b.is_ascii_uppercase() { 1 }
    else if b.is_ascii_digit() { 2 }
    else if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { 3 }
    else if b.is_ascii_punctuation() { 4 }
    else { 5 }
}

// Model catalog IDs (0..23):
// 0=o0, 1=o1, 2=o2, 3=o3, 4=o4, 5=o5, 6=o6, 7=o8, 8=w1, 9=w2, 10=w1_b1,
// 11=sp1(b2), 12=sp2(b3), 13=sp13(b1,b3), 14=case_o2, 15=ind1, 16=ind2,
// 17=run, 18=line_col, 19=match_multi, 20=rec_stride, 21=bracket, 22=nibble, 23=cls_seq
const MODEL_NAMES: [&str; N_CAT] = [
    "o0", "o1", "o2", "o3", "o4", "o5", "o6", "o8", "w1", "w2", "w1_b1",
    "sp1", "sp2", "sp13", "case_o2", "ind1", "ind2", "run", "line_col",
    "match", "rec", "bracket", "nibble", "cls_seq",
];

fn default_log2_sz(id: u8, cap: usize) -> u8 {
    let small = cap <= 32_768;
    match id {
        0 => 8, 1 => 16,
        2 | 3 | 14 | 15 | 16 | 17 | 18 | 21 | 22 | 23 => if small { 14 } else { 17 },
        4 | 5 | 6 | 7 | 8 | 9 | 10 => if small { 15 } else { 18 },
        11 | 12 | 13 | 20 => if small { 13 } else { 16 },
        _ => 12,
    }
}

struct SppState {
    active: Vec<u8>,
    stride: usize,
    // Exact arrays for o0/o1 + hash tables for all others (allocated ONLY for active models!)
    o0_st: [u8; 256],
    o0_sm: StateMap,
    o1_st: Vec<u8>,
    o1_sm: StateMap,
    hmods: Vec<Option<HashCtx>>,
    // Dual-slot match table (2 recent candidates per hash-4/6/8 -> picks longest!)
    mht2: Vec<u32>,
    mht4: Vec<[u32; 2]>,
    mht6: Vec<u32>,
    mht8: Vec<u32>,
    m_pos: usize,
    m_len: usize,
    m_miss: u8,
    m_sm: StateMap,
    // Indirect tables
    ind1_tbl: [u8; 256],
    ind2_tbl: Vec<u8>,
    // Rolling state
    buf: Vec<u8>,
    hist: [u8; 8],
    hw1: u64, hw2: u64,
    run_len: usize,
    col_nl: usize,
    commas: usize,
    brace_d: i32,
    paren_d: i32,
    in_q: u8,
    cls_hist: u32,
    // Dual logistic mixers + 2-stage APM!
    w1: Vec<Vec<i16>>, // 128 ctxs x K
    w2: Vec<Vec<i16>>, // 128 ctxs x K
    apm1: Apm,         // 256 ctxs
    apm2: Apm,         // 128 ctxs
    use_apm: bool,
}

impl SppState {
    fn new(active: &[u8], log2_sz: &[u8], stride: usize, cap: usize, use_apm: bool, tbl: &Tables) -> Self {
        let k = active.len();
        let mut hmods: Vec<Option<HashCtx>> = (0..N_CAT).map(|_| None).collect();
        for (&id, &lsz) in active.iter().zip(log2_sz.iter()) {
            if !matches!(id, 0 | 1 | 19) {
                hmods[id as usize] = Some(HashCtx::new(lsz, tbl));
            }
        }
        let need_o1 = active.contains(&1);
        let need_m = active.contains(&19);
        let mb = if cap <= 32_768 { 15 } else if cap <= 262_144 { 17 } else { 19 };
        // Strong asymmetric mixer initialization: match=280, o1..o4=100, others=64 (sum scales cleanly w/ logit!)
        let w_init: Vec<i16> = active.iter().map(|&id| match id {
            19 => 280,
            0 => 72,
            1 | 2 | 3 | 4 => 96,
            8 | 9 | 10 | 18 | 21 => 72,
            _ => 56,
        }).collect();
        Self {
            active: active.to_vec(),
            stride,
            o0_st: [0; 256],
            o0_sm: StateMap::from_table(tbl),
            o1_st: if need_o1 { vec![0; 65536] } else { Vec::new() },
            o1_sm: StateMap::from_table(tbl),
            hmods,
            mht2: if need_m { vec![u32::MAX; 65536] } else { Vec::new() },
            mht4: if need_m { vec![[u32::MAX; 2]; 1usize << mb] } else { Vec::new() },
            mht6: if need_m { vec![u32::MAX; 1usize << mb] } else { Vec::new() },
            mht8: if need_m { vec![u32::MAX; 1usize << mb] } else { Vec::new() },
            m_pos: usize::MAX,
            m_len: 0,
            m_miss: 0,
            m_sm: StateMap::uniform(512),
            ind1_tbl: [0; 256],
            ind2_tbl: if active.contains(&16) { vec![0; 65536] } else { Vec::new() },
            buf: Vec::with_capacity(cap),
            hist: [0; 8],
            hw1: 0, hw2: 0,
            run_len: 1, col_nl: 0, commas: 0,
            brace_d: 0, paren_d: 0, in_q: 0, cls_hist: 0,
            w1: vec![w_init.clone(); 128],
            w2: vec![w_init; 128],
            apm1: Apm::new(256, tbl),
            apm2: Apm::new(128, tbl),
            use_apm,
        }
    }

    #[inline(always)]
    fn byte_start(&mut self, i: usize) {
        if self.mht2.is_empty() { return; }
        let mask = self.mht4.len() - 1;
        if i >= 1 {
            if self.m_pos != usize::MAX && self.m_pos > 0 && self.buf[self.m_pos - 1] == self.buf[i - 1] {
                self.m_len = (self.m_len + 1).min(255);
            } else {
                self.m_pos = usize::MAX;
                self.m_len = 0;
                self.m_miss = (self.m_miss + 1).min(3);
            }
        }
        // Check longest anchor first when no match active!
        if self.m_len == 0 && i >= 2 {
            let mut found = (usize::MAX, 0usize);
            if i >= 8 {
                let mut h = 0u64; for k in 0..8 { h = mh(h, self.buf[i - 8 + k] as u64); }
                let idx = (h as usize) & mask;
                let c = self.mht8[idx] as usize;
                self.mht8[idx] = i as u32;
                if c != u32::MAX as usize && c >= 8 && c < i && self.buf[c-8..c] == self.buf[i-8..i] { found = (c, 8); }
            }
            if i >= 6 {
                let mut h = 0u64; for k in 0..6 { h = mh(h, self.buf[i - 6 + k] as u64); }
                let idx = (h as usize) & mask;
                let c = self.mht6[idx] as usize;
                self.mht6[idx] = i as u32;
                if found.1 == 0 && c != u32::MAX as usize && c >= 6 && c < i && self.buf[c-6..c] == self.buf[i-6..i] { found = (c, 6); }
            }
            if i >= 4 {
                let k4 = u32::from_le_bytes([self.buf[i-4], self.buf[i-3], self.buf[i-2], self.buf[i-1]]);
                let idx = (k4.wrapping_mul(0x9E37_79B1) as usize) & mask;
                let pair = self.mht4[idx];
                self.mht4[idx] = [i as u32, pair[0]];
                if found.1 < 6 {
                    for &cr in &pair {
                        let c = cr as usize;
                        if c != u32::MAX as usize && c >= 4 && c < i && self.buf[c-4..c] == self.buf[i-4..i] {
                            // Prefer longer backward match up to 24 bytes
                            let mut ml = 4usize;
                            while ml < 24 && c > ml && i > ml && self.buf[c - 1 - ml] == self.buf[i - 1 - ml] { ml += 1; }
                            if ml > found.1 { found = (c, ml); }
                        }
                    }
                }
            }
            {
                let k2 = ((self.buf[i-2] as usize) << 8) | self.buf[i-1] as usize;
                let c = self.mht2[k2] as usize;
                self.mht2[k2] = i as u32;
                if found.1 == 0 && c != u32::MAX as usize && c >= 2 && c < i && i - c <= 16384 && self.buf[c-2..c] == self.buf[i-2..i] { found = (c, 2); }
            }
            if found.1 > 0 { self.m_pos = found.0; self.m_len = found.1; self.m_miss = 0; }
        } else {
            if i >= 8 { let mut h = 0u64; for k in 0..8 { h = mh(h, self.buf[i-8+k] as u64); } self.mht8[(h as usize) & mask] = i as u32; }
            if i >= 6 { let mut h = 0u64; for k in 0..6 { h = mh(h, self.buf[i-6+k] as u64); } self.mht6[(h as usize) & mask] = i as u32; }
            if i >= 4 {
                let k4 = u32::from_le_bytes([self.buf[i-4], self.buf[i-3], self.buf[i-2], self.buf[i-1]]);
                let idx = (k4.wrapping_mul(0x9E37_79B1) as usize) & mask;
                let prev0 = self.mht4[idx][0];
                self.mht4[idx] = [i as u32, prev0];
            }
            if i >= 2 { let k2 = ((self.buf[i-2] as usize) << 8) | self.buf[i-1] as usize; self.mht2[k2] = i as u32; }
        }
    }

    #[inline(always)]
    fn byte_end(&mut self, b: u8) {
        let [b1, b2, ..] = self.hist;
        self.ind1_tbl[b1 as usize] = b;
        if !self.ind2_tbl.is_empty() { self.ind2_tbl[((b1 as usize) << 8) | b2 as usize] = b; }
        self.run_len = if b == b1 { (self.run_len + 1).min(255) } else { 1 };
        if b == b'\n' { self.col_nl = 0; self.commas = 0; }
        else { self.col_nl = (self.col_nl + 1).min(63); if b == b',' { self.commas = (self.commas + 1).min(31); } }
        match b {
            b'{' => self.brace_d = (self.brace_d + 1).min(15),
            b'}' => self.brace_d = (self.brace_d - 1).max(0),
            b'(' => self.paren_d = (self.paren_d + 1).min(15),
            b')' => self.paren_d = (self.paren_d - 1).max(0),
            b'"' | b'\'' => self.in_q = if self.in_q == b { 0 } else { b },
            _ => {}
        }
        self.cls_hist = (self.cls_hist << 3) | char_cls(b) as u32;
        self.buf.push(b);
        self.hist.rotate_right(1);
        self.hist[0] = b;
        if is_word(b) { self.hw1 = self.hw1.wrapping_mul(131).wrapping_add(b as u64); }
        else if self.hw1 != 0 { self.hw2 = self.hw1; self.hw1 = 0; }
        if self.m_pos != usize::MAX {
            self.m_pos += 1;
            if self.m_pos >= self.buf.len() { self.m_pos = usize::MAX; self.m_len = 0; }
        }
    }

    #[inline(always)]
    fn step(&mut self, tbl: &Tables, bit_i: usize, partial: usize, known_bit: u32, enc: Option<&mut BinEnc>, dec: Option<&mut BinDec>, score_out: Option<&mut f64>, per_model_nll: Option<&mut [f64]>, train_only: bool) -> u32 {
        let [b1, b2, b3, b4, b5, b6, b7, b8] = self.hist;
        let pv = partial as u64;
        let k = self.active.len();
        let mut xs = [0i32; MAX_ACTIVE];
        let mut probes = [(0usize, 0u8, 0u8); MAX_ACTIVE];
        let mut m_ctx: Option<usize> = None;
        let mut m_active = 0usize;

        for mi in 0..k {
            let id = self.active[mi];
            let p = match id {
                0 => self.o0_sm.get(self.o0_st[partial] as usize),
                1 => self.o1_sm.get(self.o1_st[((b1 as usize) << 8) | partial] as usize),
                19 => {
                    if self.m_pos != usize::MAX && self.m_pos < self.buf.len() {
                        let mb = self.buf[self.m_pos] as u32;
                        let mask = (1u32 << (7 - bit_i)) - 1;
                        if (mb >> (bit_i + 1)) == (partial as u32 & mask) {
                            let mbit = ((mb >> bit_i) & 1) as usize;
                            let lb = if self.m_len <= 2 { 0 } else if self.m_len <= 4 { 1 } else if self.m_len <= 6 { 2 }
                                     else if self.m_len <= 10 { 3 } else if self.m_len <= 18 { 4 } else if self.m_len <= 34 { 5 }
                                     else if self.m_len <= 66 { 6 } else { 7 };
                            let ctx = (lb << 6) | (self.m_miss.min(1) as usize) << 5 | (mbit << 4) | (bit_i << 1) | 0;
                            let _ = ctx;
                            let ctx2 = (lb << 4) | (mbit << 3) | bit_i; // 128 ctxs
                            m_ctx = Some(ctx2);
                            m_active = lb.min(3);
                            // Prior scales strongly with match length (p up to 4095/4096!), refined by StateMap!
                            let den = 2 + self.m_len * 4;
                            let pm_prior = ((4096 * (den - 1)) / den).clamp(2048, 4095) as u16;
                            let prior = if mbit == 1 { pm_prior } else { 4096 - pm_prior };
                            if self.m_sm.n[ctx2] < 12 { prior }
                            else { ((prior as u32 + self.m_sm.get(ctx2) as u32) >> 1) as u16 }
                        } else {
                            self.m_pos = usize::MAX; self.m_len = 0; 2048
                        }
                    } else { 2048 }
                }
                _ => {
                    let h = match id {
                        2 => mh(((b1 as u64) << 8) | b2 as u64, pv),
                        3 => mh(((b1 as u64) << 16) | ((b2 as u64) << 8) | b3 as u64, pv),
                        4 => mh(u32::from_le_bytes([b1, b2, b3, b4]) as u64, pv),
                        5 => mh(mh(u32::from_le_bytes([b1, b2, b3, b4]) as u64, b5 as u64), pv),
                        6 => mh(mh(u32::from_le_bytes([b1, b2, b3, b4]) as u64, ((b5 as u64) << 8) | b6 as u64), pv),
                        7 => mh(u64::from_le_bytes([b1, b2, b3, b4, b5, b6, b7, b8]), pv),
                        8 => mh(self.hw1, pv),
                        9 => mh(mh(self.hw1, self.hw2), pv),
                        10 => mh(mh(self.hw1, b1 as u64), pv),
                        11 => mh(b2 as u64, pv),
                        12 => mh(b3 as u64, pv),
                        13 => mh(((b1 as u64) << 8) | b3 as u64, pv),
                        14 => mh((((b1 | 0x20) as u64) << 8) | (b2 | 0x20) as u64, pv),
                        15 => mh(((self.ind1_tbl[b1 as usize] as u64) << 8) | b1 as u64, pv),
                        16 => {
                            let iv = self.ind2_tbl[((b1 as usize) << 8) | b2 as usize];
                            mh(((iv as u64) << 16) | ((b1 as u64) << 8) | b2 as u64, pv)
                        }
                        17 => {
                            let rb = if self.run_len <= 1 { 0 } else if self.run_len <= 3 { 1 } else if self.run_len <= 7 { 2 } else { 3 };
                            mh(((rb as u64) << 8) | b1 as u64, pv)
                        }
                        18 => mh(((self.col_nl.min(31) as u64) << 13) | ((self.commas.min(15) as u64) << 8) | b1 as u64, pv),
                        20 => {
                            let s = self.stride.max(1);
                            let idx = self.buf.len();
                            let prev_r = if idx >= s { self.buf[idx - s] } else { 0 };
                            mh((((idx % s) as u64) << 8) | prev_r as u64, pv)
                        }
                        21 => {
                            let st = ((self.brace_d as u64 & 7) << 13) | ((self.paren_d as u64 & 7) << 10) | ((if self.in_q != 0 { 1 } else { 0 }) << 9) | b1 as u64;
                            mh(st, pv)
                        }
                        22 => mh(((b1 as u64 >> 4) << 4) | (b2 as u64 >> 4), pv),
                        23 => mh(((self.cls_hist as u64 & 0xFFF) << 8) | b1 as u64, pv),
                        _ => pv,
                    };
                    let pr = self.hmods[id as usize].as_ref().unwrap().probe(h);
                    probes[mi] = pr;
                    self.hmods[id as usize].as_ref().unwrap().sm.get(pr.2 as usize)
                }
            };
            xs[mi] = tbl.stretch[p as usize] as i32;
        }

        // Dual logistic mixer!
        let c1 = ((b1 as usize >> 4) << 3) | bit_i; // 128 ctxs
        let c2 = ((m_active) << 5) | ((char_cls(b1).min(3) as usize) << 3) | bit_i; // 128 ctxs
        let mut a1 = 0i64;
        let mut a2 = 0i64;
        let w1c = &mut self.w1[c1];
        let w2c = &mut self.w2[c2];
        for mi in 0..k {
            let x = xs[mi] as i64;
            a1 += (w1c[mi] as i64) * x;
            a2 += (w2c[mi] as i64) * x;
        }
        let l1 = (a1 >> 8) as i32;
        let l2 = (a2 >> 8) as i32;
        let l_mix = (l1 + l2) >> 1;
        let p_mix = tbl.sq(l_mix);

        // Blend APM in LOGIT space (preserves extreme p=0.999 match confidence instead of diluting!)
        let (p_final, apm1_i0, apm1_i1, apm1_w, apm2_i0, apm2_i1, apm2_w) = if self.use_apm {
            let ac1 = ((b1 as usize >> 4) << 4) | ((if m_active > 0 { 1 } else { 0 }) << 3) | bit_i;
            let ac2 = ((b2 as usize >> 5) << 4) | ((b1 as usize >> 7) << 3) | bit_i;
            let (p_a1, a10, a11, a1w) = self.apm1.map(ac1, l_mix);
            let (p_a2, a20, a21, a2w) = self.apm2.map(ac2, l_mix);
            let pf_l = (l_mix * 2 + tbl.stretch[p_a1 as usize] as i32 + tbl.stretch[p_a2 as usize] as i32) >> 2;
            (tbl.sq(pf_l), a10, a11, a1w, a20, a21, a2w)
        } else {
            (p_mix, 0, 0, 0, 0, 0, 0)
        };

        let bit = if train_only { known_bit }
                  else if let Some(e) = enc { e.enc(known_bit, p_final); known_bit }
                  else { dec.unwrap().dec(p_final) };

        if let Some(sc) = score_out {
            let pb = if bit == 1 { p_final as f64 / 4096.0 } else { (4096 - p_final) as f64 / 4096.0 };
            *sc -= pb.max(1e-6).log2();
        }
        if let Some(pn) = per_model_nll {
            for mi in 0..k {
                let pm = tbl.sq(xs[mi]);
                let pb = if bit == 1 { pm as f64 / 4096.0 } else { (4096 - pm) as f64 / 4096.0 };
                pn[mi] -= pb.max(1e-6).log2();
            }
        }

        // Update mixers with faster, wider dynamic range (match can reach 1536!)
        let tgt_12 = if bit == 1 { 4096i32 } else { 0i32 };
        let e1 = tgt_12 - tbl.sq(l1) as i32;
        let e2 = tgt_12 - tbl.sq(l2) as i32;
        for mi in 0..k {
            let x = xs[mi] as i64;
            w1c[mi] = (w1c[mi] as i32 + ((e1 as i64 * x) >> 16) as i32).clamp(-512, 1536) as i16;
            w2c[mi] = (w2c[mi] as i32 + ((e2 as i64 * x) >> 16) as i32).clamp(-512, 1536) as i16;
        }
        if self.use_apm {
            self.apm1.update(apm1_i0, apm1_i1, apm1_w, bit);
            self.apm2.update(apm2_i0, apm2_i1, apm2_w, bit);
        }

        // Update base models
        for mi in 0..k {
            let id = self.active[mi];
            match id {
                0 => {
                    let s = self.o0_st[partial];
                    self.o0_sm.update(s as usize, bit, 128);
                    self.o0_st[partial] = tbl.st_next[s as usize][bit as usize];
                }
                1 => {
                    let oi = ((b1 as usize) << 8) | partial;
                    let s = self.o1_st[oi];
                    self.o1_sm.update(s as usize, bit, 128);
                    self.o1_st[oi] = tbl.st_next[s as usize][bit as usize];
                }
                19 => {
                    if let Some(mc) = m_ctx { self.m_sm.update(mc, bit, 128); }
                }
                _ => {
                    let pr = probes[mi];
                    self.hmods[id as usize].as_mut().unwrap().update(pr.0, pr.1, pr.2, bit, tbl);
                }
            }
        }
        bit
    }
}

fn detect_stride_quick(data: &[u8]) -> usize {
    let samp = data.len().min(16_384);
    if samp < 256 { return 8; }
    let h0 = |s: &[u8]| -> f64 {
        let mut c = [0u64; 256]; for &b in s { c[b as usize] += 1; }
        let n = s.len() as f64; let ln = n.log2();
        c.iter().filter(|&&v| v > 0).map(|&v| v as f64 * (ln - (v as f64).log2())).sum::<f64>()
    };
    let base = h0(&data[..samp]);
    let mut best_s = 8usize; let mut best_g = 0.0;
    for st in [2usize, 4, 8] {
        let m = samp / st;
        let mut tot = 0.0;
        for c in 0..st {
            let col: Vec<u8> = (0..m).map(|r| data[r * st + c]).collect();
            tot += h0(&col);
        }
        let g = base - tot;
        if g > best_g { best_g = g; best_s = st; }
    }
    best_s
}

fn eval_subset_bits(data: &[u8], active: &[u8], log2_sz: &[u8], stride: usize, tbl: &Tables) -> (f64, Vec<f64>) {
    let mut st = SppState::new(active, log2_sz, stride, data.len(), true, tbl);
    let mut nll = 0.0;
    let mut per_m = vec![0.0; active.len()];
    for (i, &b) in data.iter().enumerate() {
        st.byte_start(i);
        let mut partial = 1usize;
        for bi in (0..8).rev() {
            let bit = ((b >> bi) & 1) as u32;
            st.step(tbl, bi, partial, bit, None, None, Some(&mut nll), Some(&mut per_m), true);
            partial = (partial << 1) | bit as usize;
        }
        st.byte_end(b);
    }
    (nll / 8.0, per_m.into_iter().map(|x| x / 8.0).collect())
}

fn select_sparse_program(data: &[u8], target_k: usize, stride: usize, tbl: &Tables) -> (Vec<u8>, Vec<u8>) {
    // Evaluate on up to first 16 KiB! Always seed orthogonal core `[o0, o1, match]`,
    // then greedily add best remaining model maximizing EXACT joint NLL drop!
    let samp = &data[..data.len().min(16_384)];
    let mut chosen: Vec<u8> = vec![0, 1, 19];
    chosen.truncate(target_k);
    let mut ch_lsz: Vec<u8> = chosen.iter().map(|&id| default_log2_sz(id, data.len())).collect();
    let mut cur_b = eval_subset_bits(samp, &chosen, &ch_lsz, stride, tbl).0;
    // Fast candidate pool: all remaining models in catalog (test 10 per round using 1-pass joint score!)
    while chosen.len() < target_k {
        let mut best_id = None;
        let mut best_b = cur_b;
        for cid in 0..N_CAT as u8 {
            if chosen.contains(&cid) { continue; }
            let mut try_a = chosen.clone(); try_a.push(cid);
            let mut try_l = ch_lsz.clone(); try_l.push(default_log2_sz(cid, data.len()));
            let b = eval_subset_bits(samp, &try_a, &try_l, stride, tbl).0;
            if b + 2.0 < best_b { best_b = b; best_id = Some(cid); }
        }
        if let Some(id) = best_id {
            chosen.push(id);
            ch_lsz.push(default_log2_sz(id, data.len()));
            cur_b = best_b;
        } else { break; }
    }
    (chosen, ch_lsz)
}

fn prime_seed(st: &mut SppState, seed: &[u8], tbl: &Tables) {
    for (i, &b) in seed.iter().enumerate() {
        st.byte_start(i);
        let mut partial = 1usize;
        for bi in (0..8).rev() {
            let bit = ((b >> bi) & 1) as u32;
            st.step(tbl, bi, partial, bit, None, None, None, None, true);
            partial = (partial << 1) | bit as usize;
        }
        st.byte_end(b);
    }
}

fn enc_chunk(chunk: &[u8], seed: &[u8], active: &[u8], lsz: &[u8], stride: usize, tbl: &Tables) -> Vec<u8> {
    let mut st = SppState::new(active, lsz, stride, seed.len() + chunk.len(), true, tbl);
    if !seed.is_empty() { prime_seed(&mut st, seed, tbl); }
    let mut be = BinEnc::new();
    let off = seed.len();
    let dbg = env::var("A20_DBG").is_ok();
    let mut nll_fin = 0.0;
    let mut nll_pm = vec![0.0; active.len()];
    let mut m_hits = 0usize;
    for (i, &b) in chunk.iter().enumerate() {
        st.byte_start(off + i);
        if dbg && st.m_pos != usize::MAX { m_hits += 1; }
        let mut partial = 1usize;
        for bi in (0..8).rev() {
            let bit = ((b >> bi) & 1) as u32;
            st.step(tbl, bi, partial, bit, Some(&mut be), None, if dbg { Some(&mut nll_fin) } else { None }, if dbg { Some(&mut nll_pm) } else { None }, false);
            partial = (partial << 1) | bit as usize;
        }
        st.byte_end(b);
    }
    if dbg {
        eprint!("  DBG match_cov={}/{} ({:.1}%) p_final={:.0}B |", m_hits, chunk.len(), 100.0 * m_hits as f64 / chunk.len().max(1) as f64, nll_fin / 8.0);
        for (&id, &v) in active.iter().zip(nll_pm.iter()) { eprint!(" {}={:.0}", MODEL_NAMES[id as usize], v / 8.0); }
        eprintln!();
    }
    be.finish()
}

fn dec_chunk(buf: &[u8], raw_len: usize, seed: &[u8], active: &[u8], lsz: &[u8], stride: usize, tbl: &Tables) -> Vec<u8> {
    let mut st = SppState::new(active, lsz, stride, seed.len() + raw_len, true, tbl);
    if !seed.is_empty() { prime_seed(&mut st, seed, tbl); }
    let mut bd = BinDec::new(buf);
    let mut out = Vec::with_capacity(raw_len);
    let off = seed.len();
    for i in 0..raw_len {
        st.byte_start(off + i);
        let mut partial = 1usize;
        let mut byte = 0u8;
        for bi in (0..8).rev() {
            let bit = st.step(tbl, bi, partial, 0, None, Some(&mut bd), None, None, false);
            byte = (byte << 1) | bit as u8;
            partial = (partial << 1) | bit as usize;
        }
        st.byte_end(byte);
        out.push(byte);
    }
    out
}

fn encode_all(data: &[u8], mode: &str, k_req: usize, ckb: usize, seed_len: usize) -> Vec<u8> {
    let tbl = Tables::new();
    let stride = detect_stride_quick(data);
    let (active, lsz) = if mode == "full" {
        let a: Vec<u8> = (0..N_CAT as u8).collect();
        let l: Vec<u8> = a.iter().map(|&id| default_log2_sz(id, data.len())).collect();
        (a, l)
    } else {
        select_sparse_program(data, k_req.min(N_CAT), stride, &tbl)
    };
    let eff_seed = if ckb > 0 && seed_len > 0 && data.len() > seed_len { &data[..seed_len] } else { &[][..] };
    let body = &data[eff_seed.len()..];
    let chunk_sz = if ckb == 0 { body.len().max(1) } else { ckb * 1024 };
    let chunks: Vec<&[u8]> = if body.is_empty() { Vec::new() } else { body.chunks(chunk_sz).collect() };
    // Compress seed itself (with same active program, unseeded!) and charge 100%!
    let seed_comp = if !eff_seed.is_empty() { enc_chunk(eff_seed, &[], &active, &lsz, stride, &tbl) } else { Vec::new() };
    let enc_chunks: Vec<Vec<u8>> = thread::scope(|sc| {
        let hs: Vec<_> = chunks.iter().map(|&ch| {
            let (a, l, t) = (&active, &lsz, &tbl);
            sc.spawn(move || enc_chunk(ch, eff_seed, a, l, stride, t))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    eprint!("  prog(K={},stride={},seed={}): ", active.len(), stride, eff_seed.len());
    for &id in &active { eprint!("{} ", MODEL_NAMES[id as usize]); }
    eprintln!();
    let mut out = Vec::new();
    out.extend_from_slice(b"A20P");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(chunk_sz as u32).to_le_bytes());
    out.extend_from_slice(&(eff_seed.len() as u32).to_le_bytes());
    out.push(stride as u8);
    out.push(active.len() as u8);
    for (&id, &ls) in active.iter().zip(lsz.iter()) { out.push(id); out.push(ls); }
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    if !eff_seed.is_empty() {
        out.extend_from_slice(&(seed_comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&seed_comp);
    }
    for c in &enc_chunks { out.extend_from_slice(&(c.len() as u32).to_le_bytes()); }
    for c in &enc_chunks { out.extend_from_slice(c); }
    out
}

fn decode_all(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 18 || &arch[..4] != b"A20P" { return Err("bad A20P"); }
    let rd = |o: usize| u32::from_le_bytes(arch[o..o + 4].try_into().unwrap()) as usize;
    let raw_len = rd(4); let chunk_sz = rd(8); let seed_raw_len = rd(12);
    let stride = arch[16] as usize; let k = arch[17] as usize;
    let mut p = 18;
    let mut active = Vec::with_capacity(k); let mut lsz = Vec::with_capacity(k);
    for _ in 0..k { active.push(arch[p]); lsz.push(arch[p + 1]); p += 2; }
    let nch = rd(p); p += 4;
    let tbl = Tables::new();
    let seed = if seed_raw_len > 0 {
        let sl = rd(p); p += 4;
        let s = dec_chunk(&arch[p..p + sl], seed_raw_len, &[], &active, &lsz, stride, &tbl);
        p += sl; s
    } else { Vec::new() };
    let mut lens = Vec::with_capacity(nch);
    for _ in 0..nch { lens.push(rd(p)); p += 4; }
    let mut slices = Vec::with_capacity(nch);
    for &ln in &lens { slices.push(&arch[p..p + ln]); p += ln; }
    let body_len = raw_len - seed_raw_len;
    let parts: Vec<Vec<u8>> = thread::scope(|sc| {
        let hs: Vec<_> = slices.iter().enumerate().map(|(i, &sl)| {
            let rl = if i + 1 == nch { body_len - i * chunk_sz } else { chunk_sz };
            let (a, l, t, sd) = (&active, &lsz, &tbl, &seed);
            sc.spawn(move || dec_chunk(sl, rl, sd, a, l, stride, t))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(raw_len);
    out.extend_from_slice(&seed);
    for part in parts { out.extend_from_slice(&part); }
    if out.len() != raw_len { return Err("a20 len mismatch"); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let mode = &args[2];
        let k_req: usize = args[3].parse().unwrap();
        let ckb: usize = args[4].parse().unwrap();
        let seed_len: usize = args[5].parse().unwrap();
        let inp = fs::read(&args[6]).expect("read");
        let t0 = Instant::now();
        let out = encode_all(&inp, mode, k_req, ckb, seed_len);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[7], &out).expect("write");
        eprintln!("ENC mode={} K={} ckb={} seed={} raw={} arch={} ({:.2}%) enc_ms={:.1}", mode, k_req, ckb, seed_len, inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let out = decode_all(&inp).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
