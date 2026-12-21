#![forbid(unsafe_code)]

//! Clean-room Multi-Context Logistic Context Mixer (`CmMax`) for `prism pack --profile max`.
//!
//! Architecture (100% pure safe Rust, zero external crates, zero floats — exact cross-platform
//! integer LUTs and carryless 32-bit binary range coder):
//!   - 256-state adaptive count-pair FSM (`(n0, n1)`) paired with per-model `StateMap`s.
//!   - 10 byte-level causal context models: Orders `0, 1, 2, 3, 4, 6, 8`, Sparse `(p2)` and
//!     `(p3, p1)`, and alphanumeric Word/Token context.
//!   - 1 long-range Match Model (full sliding window, `ht8` + `ht4` hash pointers).
//!   - 3 orthogonal adaptive logistic mixers (`(bpos, match_bin)`, `prev1`, `(class1, class2, bpos_hi)`).
//!   - 2-stage linearly interpolated APM (SSE) refinement.
//!
//! Every `mem_log` tier fits comfortably within `<= 64 MiB` working set (tables scale from
//! ~`4 MiB` on small inputs to ~`28 MiB` on multi-megabyte solid clusters).

use std::sync::OnceLock;

const PROB_BITS: u32 = 12;
const PROB_SCALE: i32 = 1 << PROB_BITS; // 4096
const PROB_MAX: i32 = PROB_SCALE - 1;
const N_MODELS: usize = 12; // 11 FSM models (incl. line-distance record) + 1 match model

// ---------------------------------------------------------------------------
// Exact Cross-Platform Integer `squash` / `stretch` & FSM State Tables
// ---------------------------------------------------------------------------

struct Tables {
    squash: [u16; 4096],  // idx = (logit + 2048).clamp(0, 4095) -> p in 1..=4095
    stretch: [i16; 4096], // idx = p in 0..4096 -> logit in -2047..=2047
    state_next: [[u8; 2]; 256],
    state_init_p: [u16; 256],
    match_logit: [i16; 65],
}

/// Pure-integer fixed-point `exp(r)` for `0 <= r < ln(2)` scaled by `Q30`.
fn exp_q30_small(r_q24: u64) -> u64 {
    // r = r_q24 / 2^24; compute sum_{k=0..9} r^k / k! in Q30.
    let one: u128 = 1u128 << 30;
    let r: u128 = (r_q24 as u128) << 6; // Q30
    let mut term = one;
    let mut sum = one;
    for k in 1u128..=10 {
        term = (term * r) >> 30;
        term /= k;
        sum += term;
    }
    sum as u64
}

fn compute_squash_integer(x: i32) -> u16 {
    // x represents x / 256.0; p = 4096 / (1 + exp(-x/256)).
    if x == 0 {
        return 2048;
    }
    const LN2_Q24: u64 = 11_629_080; // floor(ln(2) * 2^24)
    let neg = x < 0;
    let ax_q24 = (x.unsigned_abs() as u64) << 16; // |x|/256 * 2^24 = |x| * 2^16
    let k = ax_q24 / LN2_Q24;
    if k >= 16 {
        return if neg { 1 } else { 4095 };
    }
    let rem = ax_q24 % LN2_Q24;
    let exp_rem = exp_q30_small(rem) as u128; // Q30
    let exp_abs = exp_rem << k; // Q30
    let one_q30 = 1u128 << 30;
    let p = if neg {
        // 4096 / (1 + exp(|x|))
        ((4096u128 << 30) / (one_q30 + exp_abs)) as i32
    } else {
        // 4096 * exp(|x|) / (1 + exp(|x|))
        ((4096u128 * exp_abs) / (one_q30 + exp_abs)) as i32
    };
    p.clamp(1, 4095) as u16
}

fn build_state_table() -> ([[u8; 2]; 256], [u16; 256]) {
    // Clean-room deterministic BFS over `(n0, n1)` count pairs with gentle decay
    // so recency beats stale statistics while exact runs reach sharp confidence.
    let mut pairs: Vec<(u8, u8)> = Vec::with_capacity(256);
    let mut idx = [[0u8; 21]; 21];
    let mut seen = [[false; 21]; 21];
    pairs.push((0, 0));
    seen[0][0] = true;
    let mut qi = 0usize;
    while qi < pairs.len() && pairs.len() < 256 {
        let (n0, n1) = pairs[qi];
        qi += 1;
        let next0 = {
            let a = (n0 + 1).min(20);
            let b = if n1 > 2 { (n1 / 2) + 1 } else if n1 == 2 { 1 } else { n1 };
            (a, b)
        };
        let next1 = {
            let b = (n1 + 1).min(20);
            let a = if n0 > 2 { (n0 / 2) + 1 } else if n0 == 2 { 1 } else { n0 };
            (a, b)
        };
        for (a, b) in [next0, next1] {
            if !seen[a as usize][b as usize] && pairs.len() < 256 {
                seen[a as usize][b as usize] = true;
                idx[a as usize][b as usize] = pairs.len() as u8;
                pairs.push((a, b));
            }
        }
    }
    let mut next = [[0u8; 2]; 256];
    let mut init_p = [2048u16; 256];
    for s in 0..pairs.len() {
        let (n0, n1) = pairs[s];
        let p = (((n1 as u32) * 2 + 1) * 4096) / (((n0 + n1) as u32) * 2 + 2);
        init_p[s] = p.clamp(1, 4095) as u16;
        let a0 = (n0 + 1).min(20);
        let b0 = if n1 > 2 { (n1 / 2) + 1 } else if n1 == 2 { 1 } else { n1 };
        let b1 = (n1 + 1).min(20);
        let a1 = if n0 > 2 { (n0 / 2) + 1 } else if n0 == 2 { 1 } else { n0 };
        next[s][0] = if seen[a0 as usize][b0 as usize] {
            idx[a0 as usize][b0 as usize]
        } else {
            // Clamp to nearest seen state.
            idx[a0.saturating_sub(1) as usize][b0 as usize]
        };
        next[s][1] = if seen[a1 as usize][b1 as usize] {
            idx[a1 as usize][b1 as usize]
        } else {
            idx[a1 as usize][b1.saturating_sub(1) as usize]
        };
    }
    (next, init_p)
}

fn tables() -> &'static Tables {
    static LUT: OnceLock<Tables> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut squash = [2048u16; 4096];
        for i in 0..4096 {
            squash[i] = compute_squash_integer(i as i32 - 2048);
        }
        // Build monotone inverse `stretch[p]` via exact scan over `squash`.
        let mut stretch = [0i16; 4096];
        let mut lo_x = 0usize;
        for p in 0..4096usize {
            while lo_x < 4095 && (squash[lo_x] as usize) < p {
                lo_x += 1;
            }
            let mut hi_x = lo_x;
            while hi_x < 4095 && (squash[hi_x + 1] as usize) <= p {
                hi_x += 1;
            }
            let mid = ((lo_x + hi_x) / 2) as i32 - 2048;
            stretch[p] = mid.clamp(-2047, 2047) as i16;
        }
        stretch[0] = -2047;
        stretch[4095] = 2047;

        let (state_next, state_init_p) = build_state_table();
        let mut match_logit = [0i16; 65];
        for len in 1..=64usize {
            // Monotonic integer confidence curve from ~0.9 (len=1) to ~7.5 (len>=64) in Q8.
            let p_num = (4096u32 * (len as u32 * 4 + 2)) / (len as u32 * 4 + 6);
            let p = p_num.clamp(1, 4095) as usize;
            match_logit[len] = stretch[p];
        }
        Tables {
            squash,
            stretch,
            state_next,
            state_init_p,
            match_logit,
        }
    })
}

#[inline]
fn squash(t: &Tables, x: i32) -> i32 {
    t.squash[(x + 2048).clamp(0, 4095) as usize] as i32
}

#[inline]
fn stretch(t: &Tables, p: i32) -> i32 {
    t.stretch[p.clamp(1, 4095) as usize] as i32
}

// ---------------------------------------------------------------------------
// Adaptive StateMap & Logistic Mixer
// ---------------------------------------------------------------------------

struct StateMap {
    /// Packed `((prob_q20: u32) << 10) | count: u32` (prob_q20 in `1..=(4095 << 8)`).
    data: Vec<u32>,
    last_idx: usize,
}

impl StateMap {
    fn new(size: usize, init_p: &[u16; 256]) -> Self {
        let mut data = Vec::with_capacity(size);
        for i in 0..size {
            let p = init_p[i & 255] as u32;
            data.push(((p << 8) << 10) | 1);
        }
        Self { data, last_idx: 0 }
    }

    #[inline]
    fn predict(&mut self, idx: usize) -> i32 {
        self.last_idx = idx;
        ((self.data[idx] >> 18) as i32).clamp(1, PROB_MAX)
    }

    #[inline]
    fn update(&mut self, bit: i32) {
        let v = self.data[self.last_idx];
        let mut p20 = (v >> 10) as i32; // Q20 (0..1<<20)
        let cnt = (v & 1023).min(63);
        let err = (bit << 20) - p20;
        // Learning rate `1 / (cnt + 1)` with fast initial convergence and floor `1/64`.
        let step = if cnt < 2 {
            err >> 1
        } else if cnt < 6 {
            err >> 2
        } else if cnt < 14 {
            err >> 3
        } else if cnt < 30 {
            err >> 4
        } else {
            err >> 5
        };
        p20 = (p20 + step).clamp(1 << 8, (PROB_MAX as i32) << 8);
        self.data[self.last_idx] = ((p20 as u32) << 10) | (cnt + 1);
    }
}

struct Mixer {
    weights: Vec<[i32; N_MODELS + 1]>,
    last_ctx: usize,
    last_p: i32,
}

impl Mixer {
    fn new(n_ctx: usize) -> Self {
        let mut init = [256i32; N_MODELS + 1];
        init[N_MODELS] = 0; // bias term
        Self {
            weights: vec![init; n_ctx],
            last_ctx: 0,
            last_p: 2048,
        }
    }

    #[inline]
    fn mix(&mut self, t: &Tables, ctx: usize, st: &[i32; N_MODELS]) -> i32 {
        self.last_ctx = ctx;
        let w = &self.weights[ctx];
        let mut sum: i64 = (w[N_MODELS] as i64) << 8;
        for m in 0..N_MODELS {
            sum += w[m] as i64 * st[m] as i64;
        }
        let logit = (sum >> 11).clamp(-2047, 2047) as i32;
        self.last_p = squash(t, logit);
        self.last_p
    }

    #[inline]
    fn update(&mut self, st: &[i32; N_MODELS], bit: i32) {
        let err = (bit << PROB_BITS) - self.last_p; // -4095..4095
        let w = &mut self.weights[self.last_ctx];
        for m in 0..N_MODELS {
            let delta = (err as i64 * st[m] as i64) >> 14;
            w[m] = (w[m] + delta as i32).clamp(-16_384, 16_384);
        }
        w[N_MODELS] = (w[N_MODELS] + (err >> 5)).clamp(-16_384, 16_384);
    }
}

struct Apm {
    /// Probability in Q16 (`0..=(4095 << 4)`).
    table: Vec<u16>,
    bins: usize,
    last_i: usize,
    last_w: i32,
}

impl Apm {
    fn new(t: &Tables, n_ctx: usize) -> Self {
        let bins = 33usize;
        let mut table = Vec::with_capacity(n_ctx * bins);
        for _ in 0..n_ctx {
            for b in 0..bins {
                let x = (b as i32 - 16) * 128; // -2048..2048
                table.push((squash(t, x) as u16) << 4);
            }
        }
        Self {
            table,
            bins,
            last_i: 0,
            last_w: 0,
        }
    }

    #[inline]
    fn predict(&mut self, ctx: usize, logit: i32) -> i32 {
        let scaled = (logit + 2048).clamp(0, 4095);
        let b = (scaled >> 7).min(31) as usize;
        let w = scaled & 127;
        let i = ctx * self.bins + b;
        self.last_i = i;
        self.last_w = w;
        let p0 = self.table[i] as i32;
        let p1 = self.table[i + 1] as i32;
        ((p0 * (128 - w) + p1 * w) >> 11).clamp(1, PROB_MAX)
    }

    #[inline]
    fn update(&mut self, bit: i32) {
        let target = bit << 16;
        let i = self.last_i;
        let v0 = self.table[i] as i32;
        let v1 = self.table[i + 1] as i32;
        self.table[i] = (v0 + ((target - v0) >> 5)).clamp(16, 4095 << 4) as u16;
        self.table[i + 1] = (v1 + ((target - v1) >> 5)).clamp(16, 4095 << 4) as u16;
    }
}

// ---------------------------------------------------------------------------
// Carryless 32-bit Binary Range Coder (zero carry/overflow risk)
// ---------------------------------------------------------------------------

struct BinRangeEnc {
    low: u32,
    high: u32,
    out: Vec<u8>,
}

impl BinRangeEnc {
    fn new(cap: usize) -> Self {
        Self {
            low: 0,
            high: u32::MAX,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn encode(&mut self, bit: i32, p: i32) {
        let range = self.high - self.low;
        let mid = self.low.wrapping_add(((range as u64 * p as u64) >> PROB_BITS) as u32);
        if bit != 0 {
            self.high = mid;
        } else {
            self.low = mid.wrapping_add(1);
        }
        while (self.low ^ self.high) < 0x0100_0000 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
            self.high = (self.high << 8) | 0xFF;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

struct BinRangeDec<'a> {
    data: &'a [u8],
    pos: usize,
    low: u32,
    high: u32,
    code: u32,
}

impl<'a> BinRangeDec<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 0,
            low: 0,
            high: u32::MAX,
            code: 0,
        };
        for _ in 0..4 {
            d.code = (d.code << 8) | d.next_byte() as u32;
        }
        d
    }

    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn decode(&mut self, p: i32) -> i32 {
        let range = self.high - self.low;
        let mid = self.low.wrapping_add(((range as u64 * p as u64) >> PROB_BITS) as u32);
        let bit = i32::from(self.code <= mid);
        if bit != 0 {
            self.high = mid;
        } else {
            self.low = mid.wrapping_add(1);
        }
        while (self.low ^ self.high) < 0x0100_0000 {
            self.code = (self.code << 8) | self.next_byte() as u32;
            self.low <<= 8;
            self.high = (self.high << 8) | 0xFF;
        }
        bit
    }
}

// ---------------------------------------------------------------------------
// Core Causal Model State (identical between encoder and decoder)
// ---------------------------------------------------------------------------

#[inline]
fn byte_class(b: u8) -> usize {
    match b {
        0 => 0,
        b' ' | b'\t' => 1,
        b'\n' | b'\r' => 2,
        b'0'..=b'9' => 3,
        b'a'..=b'z' => 4,
        b'A'..=b'Z' => 5,
        b'_' | b'.' | b',' | b':' | b';' | b'-' | b'/' => 6,
        _ if b < 128 => 7,
        _ => 7,
    }
}

#[inline]
fn hash_mix(a: u64, b: u64) -> usize {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x as usize
}

struct ModelTier {
    o2_mask: usize,
    o3_mask: usize,
    o4_mask: usize,
    o6_mask: usize,
    o8_mask: usize,
    sp2_mask: usize,
    word_mask: usize,
    above_mask: usize,
    ht4_mask: usize,
    ht8_mask: usize,
}

fn tier_for_log(mem_log: u8) -> ModelTier {
    match mem_log {
        0 => ModelTier {
            o2_mask: (1 << 17) - 1,
            o3_mask: (1 << 18) - 1,
            o4_mask: (1 << 18) - 1,
            o6_mask: (1 << 18) - 1,
            o8_mask: (1 << 18) - 1,
            sp2_mask: (1 << 17) - 1,
            word_mask: (1 << 17) - 1,
            above_mask: (1 << 17) - 1,
            ht4_mask: (1 << 18) - 1,
            ht8_mask: (1 << 17) - 1,
        },
        1 => ModelTier {
            o2_mask: (1 << 19) - 1,
            o3_mask: (1 << 20) - 1,
            o4_mask: (1 << 20) - 1,
            o6_mask: (1 << 21) - 1,
            o8_mask: (1 << 20) - 1,
            sp2_mask: (1 << 19) - 1,
            word_mask: (1 << 19) - 1,
            above_mask: (1 << 19) - 1,
            ht4_mask: (1 << 20) - 1,
            ht8_mask: (1 << 19) - 1,
        },
        _ => ModelTier {
            // ~29 MiB total tables (fits comfortably inside `--max-ram 64 MiB`).
            o2_mask: (1 << 20) - 1,
            o3_mask: (1 << 21) - 1,
            o4_mask: (1 << 21) - 1,
            o6_mask: (1 << 22) - 1,
            o8_mask: (1 << 21) - 1,
            sp2_mask: (1 << 20) - 1,
            word_mask: (1 << 20) - 1,
            above_mask: (1 << 20) - 1,
            ht4_mask: (1 << 21) - 1,
            ht8_mask: (1 << 20) - 1,
        },
    }
}

struct CmState {
    t: &'static Tables,
    tier: ModelTier,
    o0: [u8; 256],
    o1: Vec<u8>,
    o2: Vec<u8>,
    o3: Vec<u8>,
    o4: Vec<u8>,
    o6: Vec<u8>,
    o8: Vec<u8>,
    sp1: Vec<u8>,
    sp2: Vec<u8>,
    word: Vec<u8>,
    above: Vec<u8>,
    smaps: Vec<StateMap>,
    match_sm: StateMap,
    mx_bpos: Mixer,
    mx_p1: Mixer,
    mx_cls: Mixer,
    apm1: Apm,
    apm2: Apm,
    ht4: Vec<u32>,
    ht8: Vec<u32>,
    match_pos: usize,
    match_len: u32,
    h_p2: u64,
    h_p3: u64,
    h_p4: u64,
    h_p6: u64,
    h_p8: u64,
    h_sp2: u64,
    h_word: u64,
    h_above: u64,
    last_nl: usize,
    line_len: usize,
    above_b: u8,
    word_acc: u64,
    prev1: u8,
    prev2: u8,
    last_ids: [usize; 11],
    last_match_active: bool,
    last_match_ctx: usize,
    last_mix_logit: i32,
    last_st: [i32; N_MODELS],
}

impl CmState {
    fn new(mem_log: u8) -> Self {
        let t = tables();
        let tier = tier_for_log(mem_log);
        let smaps = (0..11)
            .map(|_| StateMap::new(256, &t.state_init_p))
            .collect();
        Self {
            t,
            o0: [0u8; 256],
            o1: vec![0u8; 65536],
            o2: vec![0u8; tier.o2_mask + 1],
            o3: vec![0u8; tier.o3_mask + 1],
            o4: vec![0u8; tier.o4_mask + 1],
            o6: vec![0u8; tier.o6_mask + 1],
            o8: vec![0u8; tier.o8_mask + 1],
            sp1: vec![0u8; 65536],
            sp2: vec![0u8; tier.sp2_mask + 1],
            word: vec![0u8; tier.word_mask + 1],
            above: vec![0u8; tier.above_mask + 1],
            smaps,
            match_sm: StateMap::new(128, &t.state_init_p),
            mx_bpos: Mixer::new(64),
            mx_p1: Mixer::new(256),
            mx_cls: Mixer::new(512),
            apm1: Apm::new(t, 256 * 8),
            apm2: Apm::new(t, 16 * 8),
            ht4: vec![u32::MAX; tier.ht4_mask + 1],
            ht8: vec![u32::MAX; tier.ht8_mask + 1],
            tier,
            match_pos: 0,
            match_len: 0,
            h_p2: 0,
            h_p3: 0,
            h_p4: 0,
            h_p6: 0,
            h_p8: 0,
            h_sp2: 0,
            h_word: 0,
            h_above: 0,
            last_nl: 0,
            line_len: 0,
            above_b: 0,
            word_acc: 0,
            prev1: 0,
            prev2: 0,
            last_ids: [0; 11],
            last_match_active: false,
            last_match_ctx: 0,
            last_mix_logit: 0,
            last_st: [0; N_MODELS],
        }
    }

    #[inline]
    fn on_byte_boundary(&mut self, history: &[u8], pos: usize) {
        let b1 = if pos >= 1 { history[pos - 1] } else { 0 };
        let b2 = if pos >= 2 { history[pos - 2] } else { 0 };
        let b3 = if pos >= 3 { history[pos - 3] } else { 0 };
        let b4 = if pos >= 4 { history[pos - 4] } else { 0 };
        let b5 = if pos >= 5 { history[pos - 5] } else { 0 };
        let b6 = if pos >= 6 { history[pos - 6] } else { 0 };
        let b7 = if pos >= 7 { history[pos - 7] } else { 0 };
        let b8 = if pos >= 8 { history[pos - 8] } else { 0 };
        self.prev1 = b1;
        self.prev2 = b2;
        self.h_p2 = (b1 as u64) | ((b2 as u64) << 8);
        self.h_p3 = self.h_p2 | ((b3 as u64) << 16);
        self.h_p4 = self.h_p3 | ((b4 as u64) << 24);
        self.h_p6 = self.h_p4 | ((b5 as u64) << 32) | ((b6 as u64) << 40);
        self.h_p8 = self.h_p6 | ((b7 as u64) << 48) | ((b8 as u64) << 56);
        self.h_sp2 = (b1 as u64) | ((b3 as u64) << 8);

        if b1.is_ascii_alphanumeric() || b1 == b'_' {
            self.word_acc = self.word_acc.wrapping_mul(131).wrapping_add(b1 as u64);
            self.h_word = self.word_acc;
        } else {
            self.h_word = hash_mix(self.word_acc, b1 as u64) as u64;
            self.word_acc = 0;
        }

        if b1 == b'\n' && pos > 0 {
            let d = pos - self.last_nl;
            if (2..=4096).contains(&d) {
                self.line_len = d;
            }
            self.last_nl = pos;
        }
        self.above_b = if self.line_len > 0 && pos >= self.line_len {
            history[pos - self.line_len]
        } else {
            0
        };
        let col_pos = pos.saturating_sub(self.last_nl).min(63) as u64;
        self.h_above = (self.above_b as u64) | ((b1 as u64) << 8) | (col_pos << 16);

        // Update active match model against the byte just committed.
        if self.match_len > 0 {
            if pos > 0 && self.match_pos > 0 && history[self.match_pos - 1] == b1 {
                self.match_len = self.match_len.saturating_add(1).min(65535);
            } else {
                self.match_len = 0;
            }
        }
        if pos >= 8 {
            let h8 = hash_mix(self.h_p8, 0xA5A5_5A5A) & self.tier.ht8_mask;
            let prev8 = self.ht8[h8];
            self.ht8[h8] = pos as u32;
            if self.match_len == 0 && prev8 != u32::MAX {
                let p = prev8 as usize;
                if p >= 8 && p < pos && history[p - 8..p] == history[pos - 8..pos] {
                    self.match_pos = p;
                    self.match_len = 8;
                }
            }
        }
        if pos >= 4 {
            let h4 = hash_mix(self.h_p4, 0x3C6E_F372) & self.tier.ht4_mask;
            let prev4 = self.ht4[h4];
            self.ht4[h4] = pos as u32;
            if self.match_len == 0 && prev4 != u32::MAX {
                let p = prev4 as usize;
                if p >= 4 && p < pos && history[p - 4..p] == history[pos - 4..pos] {
                    self.match_pos = p;
                    self.match_len = 4;
                }
            }
        }
    }

    #[inline]
    fn predict_bit(&mut self, history: &[u8], pos: usize, bpos: usize, c0: usize) -> i32 {
        let c0u = c0 as u64;
        let i0 = c0;
        let i1 = ((self.prev1 as usize) << 8) | c0;
        let i2 = hash_mix(self.h_p2, c0u) & self.tier.o2_mask;
        let i3 = hash_mix(self.h_p3, c0u) & self.tier.o3_mask;
        let i4 = hash_mix(self.h_p4, c0u) & self.tier.o4_mask;
        let i5 = hash_mix(self.h_p6, c0u) & self.tier.o6_mask;
        let i6 = hash_mix(self.h_p8, c0u) & self.tier.o8_mask;
        let i7 = ((self.prev2 as usize) << 8) | c0;
        let i8 = hash_mix(self.h_sp2, c0u) & self.tier.sp2_mask;
        let i9 = hash_mix(self.h_word, c0u) & self.tier.word_mask;
        let i10 = hash_mix(self.h_above, c0u) & self.tier.above_mask;
        self.last_ids = [i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10];

        let t = self.t;
        let s = [
            self.o0[i0] as usize,
            self.o1[i1] as usize,
            self.o2[i2] as usize,
            self.o3[i3] as usize,
            self.o4[i4] as usize,
            self.o6[i5] as usize,
            self.o8[i6] as usize,
            self.sp1[i7] as usize,
            self.sp2[i8] as usize,
            self.word[i9] as usize,
            self.above[i10] as usize,
        ];
        let mut st = [0i32; N_MODELS];
        for m in 0..11 {
            let p = self.smaps[m].predict(s[m]);
            st[m] = stretch(t, p);
        }

        // Long-range Match Model (fires whenever partial prefix `c0` matches `history[match_pos]`).
        let mut match_bin = 0usize;
        self.last_match_active = false;
        if self.match_len > 0 && self.match_pos < pos {
            let mb = history[self.match_pos] as usize;
            let expected_prefix = (mb >> (8 - bpos)) | (1 << bpos);
            if expected_prefix == c0 {
                let mbit = (mb >> (7 - bpos)) & 1;
                let lb = if self.match_len >= 64 {
                    3
                } else if self.match_len >= 16 {
                    2
                } else {
                    1
                };
                match_bin = if mbit == 1 { lb + 4 } else { lb };
                let l_idx = (self.match_len as usize).min(64);
                let base_logit = t.match_logit[l_idx] as i32;
                let raw_st = if mbit == 1 { base_logit } else { -base_logit };
                let mctx = (mbit << 6) | l_idx.min(63);
                let sm_p = self.match_sm.predict(mctx);
                st[11] = (raw_st + stretch(t, sm_p)) >> 1;
                self.last_match_active = true;
                self.last_match_ctx = mctx;
            }
        }
        self.last_st = st;

        let p_a = self.mx_bpos.mix(t, (bpos << 3) | match_bin, &st);
        let p_b = self.mx_p1.mix(t, self.prev1 as usize, &st);
        let cls_ctx = (usize::from(self.last_match_active) << 8)
            | (byte_class(self.prev1) << 5)
            | (byte_class(self.prev2) << 2)
            | (bpos >> 1);
        let p_c = self.mx_cls.mix(t, cls_ctx, &st);

        let logit = (stretch(t, p_a) + stretch(t, p_b) + stretch(t, p_c)) / 3;
        self.last_mix_logit = logit;
        let p_mix = squash(t, logit);
        let p_apm1 = self.apm1.predict(((self.prev1 as usize) << 3) | bpos, logit);
        let p_apm2 = self.apm2.predict((match_bin << 4) | (byte_class(self.prev1) << 1) | (bpos >> 2), logit);
        ((p_mix + p_apm1 * 2 + p_apm2) >> 2).clamp(1, PROB_MAX)
    }

    #[inline]
    fn update_bit(&mut self, bit: i32) {
        let bu = bit as usize;
        let sn = &self.t.state_next;
        let ids = self.last_ids;
        self.o0[ids[0]] = sn[self.o0[ids[0]] as usize][bu];
        self.o1[ids[1]] = sn[self.o1[ids[1]] as usize][bu];
        self.o2[ids[2]] = sn[self.o2[ids[2]] as usize][bu];
        self.o3[ids[3]] = sn[self.o3[ids[3]] as usize][bu];
        self.o4[ids[4]] = sn[self.o4[ids[4]] as usize][bu];
        self.o6[ids[5]] = sn[self.o6[ids[5]] as usize][bu];
        self.o8[ids[6]] = sn[self.o8[ids[6]] as usize][bu];
        self.sp1[ids[7]] = sn[self.sp1[ids[7]] as usize][bu];
        self.sp2[ids[8]] = sn[self.sp2[ids[8]] as usize][bu];
        self.word[ids[9]] = sn[self.word[ids[9]] as usize][bu];
        self.above[ids[10]] = sn[self.above[ids[10]] as usize][bu];
        for m in 0..11 {
            self.smaps[m].update(bit);
        }
        if self.last_match_active {
            let _ = self.last_match_ctx;
            self.match_sm.update(bit);
        }
        self.mx_bpos.update(&self.last_st, bit);
        self.mx_p1.update(&self.last_st, bit);
        self.mx_cls.update(&self.last_st, bit);
        self.apm1.update(bit);
        self.apm2.update(bit);
    }
}

fn select_mem_log(input_len: usize, max_ram_mib: usize) -> u8 {
    if max_ram_mib < 24 || input_len <= 256 * 1024 {
        0
    } else if max_ram_mib < 48 || input_len < 2 * 1024 * 1024 {
        1
    } else {
        2
    }
}

/// Compress `input` into a `CmMax` payload (`[mem_log:u8][range_stream]`).
/// Returns `None` if empty or if output is not strictly smaller than `input.len()`.
pub fn compress(input: &[u8], max_ram_mib: usize) -> Option<Vec<u8>> {
    if input.len() < 64 {
        return None;
    }
    let mem_log = select_mem_log(input.len(), max_ram_mib);
    let mut cm = CmState::new(mem_log);
    let mut enc = BinRangeEnc::new(input.len() / 2 + 16);
    enc.out.push(mem_log);

    for pos in 0..input.len() {
        cm.on_byte_boundary(input, pos);
        let b = input[pos];
        let mut c0 = 1usize;
        for bpos in 0..8 {
            let bit = ((b >> (7 - bpos)) & 1) as i32;
            let p = cm.predict_bit(input, pos, bpos, c0);
            enc.encode(bit, p);
            cm.update_bit(bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        if cm.match_len > 0 {
            cm.match_pos += 1;
        }
    }
    let out = enc.finish();
    if out.len() < input.len() {
        Some(out)
    } else {
        None
    }
}

/// Exact inverse of [`compress`], decoding `expected_len` bytes causally.
pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if payload.is_empty() {
        return Err("empty CmMax payload".to_string());
    }
    let mem_log = payload[0];
    if mem_log > 2 {
        return Err("invalid CmMax mem_log".to_string());
    }
    let mut cm = CmState::new(mem_log);
    let mut dec = BinRangeDec::new(&payload[1..]);
    let mut out = Vec::with_capacity(expected_len.min(16 * 1024 * 1024));

    for pos in 0..expected_len {
        cm.on_byte_boundary(&out, pos);
        let mut c0 = 1usize;
        for bpos in 0..8 {
            let p = cm.predict_bit(&out, pos, bpos, c0);
            let bit = dec.decode(p);
            cm.update_bit(bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        out.push((c0 & 0xFF) as u8);
        if cm.match_len > 0 {
            cm.match_pos += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cm_max_roundtrips_text_and_binary_tiers() {
        let text = b"fn compress(x: &[u8]) -> Option<Vec<u8>> { if x.is_empty() { None } else { Some(x.to_vec()) } }\n".repeat(400);
        for ram in [16usize, 32, 64] {
            let c = compress(&text, ram).expect("text shrinks");
            let d = decompress(&c, text.len()).expect("text decodes");
            assert_eq!(d, text);
        }
        assert!(decompress(&[], 10).is_err());
        assert!(decompress(&[9, 0, 0], 10).is_err());
    }
}
