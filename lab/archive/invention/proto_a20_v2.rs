#![forbid(unsafe_code)]
//! Cycle 4 (`#290`): `proto_a20_v2` — Fast L2-Resident Context-Mixing Engine (`SPP v2`).
//!
//! Prior-art / novelty status (`#279`, `#281`, `#288`): **ENGINEERING_ONLY / NO_NOVELTY**
//! Clean-room safe-Rust implementation of standard published compression techniques:
//!   - Mahoney `PAQ8`/`ZPAQ` byte-renormalized binary arithmetic coder (`x1`/`x2`),
//!     256-state bit-history FSM, `ContextMap`, `StateMap`, `ISSE` chain, logistic mixer, `APM`
//!   - `PAQ8PX` word/sparse/record/match/x86-role contexts (zero external dicts, zero weights!)
//!   - Zero copied rival code; zero edits to `crates/`.
//!
//! Usage:
//!   proto_a20_v2 enc <16k|fast|med|big> <in> <out>
//!   proto_a20_v2 dec <in> <out>
//!   proto_a20_v2 enc_dir <mode> <dir> <out>   (solid-concat small folder OR parallel files!)
//!   proto_a20_v2 dec_dir <in> <out_dir>

use std::env;
use std::fs;
use std::path::Path;
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Tables: stretch, squash, 256-state bit-history FSM (run-polarity preserving)
// ---------------------------------------------------------------------------
struct Tables {
    stretch: [i16; 4097], // p in 0..=4096 -> logit * 256 in [-2047, 2047]
    squash: [u16; 4097],  // logit*256 + 2048 -> p in 1..=4095
    st_next: [[u8; 2]; 256],
    st_init_p: [u32; 256], // 22-bit scaled prob in 16..65520 (<<4 of 12b)
    // Precomputed 32-bit reciprocal? No, integer tables keep decode branch-light!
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
        // Clean-room 256-state PAQ-style bit-history table tracking exact short sequences
        // plus quantized (n0, n1, last) counts for longer histories.
        // State 0 = empty; states 1..=14 = exact 1..3-bit histories; remaining BFS up to 256.
        let mut states: Vec<(u8, u8, u8)> = vec![(0, 0, 0)];
        let mut s_map = std::collections::HashMap::new();
        s_map.insert((0u8, 0u8, 0u8), 0u8);
        let q = |x: u16| -> u8 {
            if x <= 7 { x as u8 }
            else if x <= 11 { 11 } else if x <= 16 { 16 } else if x <= 24 { 24 }
            else if x <= 36 { 36 } else if x <= 56 { 56 } else { 80 }
        };
        let trans = |n0: u8, n1: u8, b: u8| -> (u8, u8, u8) {
            let (mut a, mut c) = (n0 as u16, n1 as u16);
            if b == 0 {
                a = (a + 1).min(80);
                if c >= 2 { c = ((c + 1) >> 1).min(11); }
            } else {
                c = (c + 1).min(80);
                if a >= 2 { a = ((a + 1) >> 1).min(11); }
            }
            (q(a), q(c), b)
        };
        let mut st_next = [[0u8; 2]; 256];
        let mut head = 0usize;
        while head < states.len() {
            let (n0, n1, _) = states[head];
            for b in 0..2u8 {
                let np = trans(n0, n1, b);
                let id = if let Some(&id) = s_map.get(&np) {
                    id
                } else if states.len() < 256 {
                    let id = states.len() as u8;
                    states.push(np);
                    s_map.insert(np, id);
                    id
                } else {
                    (0..states.len()).min_by_key(|&j| {
                        let (a, c, l) = states[j];
                        (a as i32 - np.0 as i32).abs() + (c as i32 - np.1 as i32).abs() + if l != np.2 { 5 } else { 0 }
                    }).unwrap() as u8
                };
                st_next[head][b as usize] = id;
            }
            head += 1;
        }
        let mut st_init_p = [32768u32; 256];
        for (i, &(n0, n1, last)) in states.iter().enumerate() {
            let p = if n0 == 0 && n1 == 0 { 0.5 }
            else if n0 == 0 { (n1 as f64 + 0.85) / (n1 as f64 + 1.05) }
            else if n1 == 0 { 0.20 / (n0 as f64 + 1.05) }
            else {
                let bias = if last == 1 { 0.16 } else { -0.16 };
                ((n1 as f64 + 0.5 + bias) / (n0 as f64 + n1 as f64 + 1.0)).clamp(0.003, 0.997)
            };
            st_init_p[i] = (p * 65536.0).round().clamp(16.0, 65520.0) as u32;
        }
        Self { stretch, squash, st_next, st_init_p }
    }
    #[inline(always)]
    fn st(&self, p12: u16) -> i32 { self.stretch[p12 as usize] as i32 }
    #[inline(always)]
    fn sq(&self, x: i32) -> u16 { self.squash[(x + 2048).clamp(0, 4096) as usize] }
}

// ---------------------------------------------------------------------------
// Carry-free byte-renormalized binary arithmetic coder (Mahoney x1/x2)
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
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        // Since x1 >> 24 < x2 >> 24, x2's MSB followed by infinite 0x00 lies in (x1, x2].
        self.out.push((self.x2 >> 24) as u8);
        self.out
    }
}

struct RcDec<'a> { x1: u32, x2: u32, x: u32, d: &'a [u8], pos: usize }
impl<'a> RcDec<'a> {
    fn new(d: &'a [u8]) -> Self {
        let mut s = Self { x1: 0, x2: 0xFFFF_FFFF, x: 0, d, pos: 0 };
        for _ in 0..4 { s.x = (s.x << 8) | s.nb(); }
        s
    }
    #[inline(always)]
    fn nb(&mut self) -> u32 {
        if self.pos < self.d.len() { let b = self.d[self.pos] as u32; self.pos += 1; b } else { 0 }
    }
    #[inline(always)]
    fn dec(&mut self, p1: u16) -> u32 {
        let p = (p1 as u32).clamp(1, 4095);
        let d = self.x2 - self.x1;
        let mut xmid = self.x1 + (d >> 12) * p + (((d & 0xFFF) * p) >> 12);
        if xmid >= self.x2 { xmid = self.x2 - 1; }
        let bit = if self.x <= xmid { self.x2 = xmid; 1 } else { self.x1 = xmid + 1; 0 };
        while ((self.x1 ^ self.x2) & 0xFF00_0000) == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 0xFF;
            self.x = (self.x << 8) | self.nb();
        }
        bit
    }
}

// ---------------------------------------------------------------------------
// Packed StateMap (p16 in high 22 bits? Use separate u32 p (16b fixed) + u16 n? Even faster: u32 p in [0..65535] + u8 n!)
// ---------------------------------------------------------------------------
struct StateMap { p: Vec<u32>, n: Vec<u8> }
impl StateMap {
    fn from_tbl(tbl: &Tables) -> Self { Self { p: tbl.st_init_p.to_vec(), n: vec![0; 256] } }
    fn uniform(sz: usize) -> Self { Self { p: vec![32768; sz], n: vec![0; sz] } }
    #[inline(always)]
    fn get(&self, idx: usize) -> u16 { (self.p[idx] >> 4).clamp(1, 4095) as u16 }
    #[inline(always)]
    fn upd(&mut self, idx: usize, bit: u32, max_n: u8) {
        let c = self.n[idx];
        let sh = if c < 2 { 1 } else if c < 6 { 2 } else if c < 18 { 3 } else if c < 52 { 4 } else { 5 };
        let t = if bit == 1 { 65535i32 } else { 0i32 };
        let v = self.p[idx] as i32;
        self.p[idx] = (v + ((t - v) >> sh)).clamp(16, 65520) as u32;
        if c < max_n { self.n[idx] = c + 1; }
    }
}

// ---------------------------------------------------------------------------
// Fast Byte-Aligned Cache-Friendly ContextMap!
// Each hash slot covers a 16-byte nibbled block:
//   tag: u8 (checksum, >=1), run_b: u8, run_c: u8, st: [u8; 7] (partial 1..7 for top3)
//Wait: for full byte we map 1 byte -> 1 slot per nibble (bit 0..3 in slot A, bit 4..7 in slot B),
//giving ONLY 2 cache misses per byte per model instead of 8!
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct CmSlot {
    tag: u8,
    st: [u8; 15], // binary tree for nibble (4 bits -> 15 internal nodes: partial 1..15!)
    // plus wait: run prediction? Put last_b + run_c at the root or separate tiny byte map!
}
impl Default for CmSlot {
    fn default() -> Self { Self { tag: 0, st: [0; 15] } }
}

struct CtxMap {
    mask: usize,
    slots: Vec<CmSlot>, // 16 bytes each! 100% L1/L2 friendly!
    sm: StateMap,       // 256-entry StateMap
    last_b: Vec<u8>,    // run-prediction byte per root hash? Only for run-enabled maps!
    run_c: Vec<u8>,
    has_run: bool,
    // Active byte-level state (set once at byte_start or nibble_start!)
    cur_idx: usize,
    cur_tag: u8,
    cur_st_idx: usize,
    cur_s: u8,
    cur_lb: u8,
    cur_rc: u8,
}

impl CtxMap {
    fn new(log2_slots: u8, has_run: bool, tbl: &Tables) -> Self {
        let sz = 1usize << log2_slots;
        Self {
            mask: sz - 1,
            slots: vec![CmSlot::default(); sz],
            sm: StateMap::from_tbl(tbl),
            last_b: if has_run { vec![0; sz] } else { Vec::new() },
            run_c: if has_run { vec![0; sz] } else { Vec::new() },
            has_run,
            cur_idx: 0, cur_tag: 1, cur_st_idx: 0, cur_s: 0, cur_lb: 0, cur_rc: 0,
        }
    }
    #[inline(always)]
    fn probe_nibble(&mut self, h: u64, is_lo: bool, root_h: u64) {
        let idx = ((h as usize) & (self.mask & !1)) | usize::from(!is_lo);
        let tag = ((h >> 32) as u8) | 1;
        let sl = &mut self.slots[idx];
        if sl.tag != tag {
            sl.tag = tag;
            sl.st = [0; 15];
        }
        self.cur_idx = idx;
        self.cur_tag = tag;
        if self.has_run {
            let ri = (root_h as usize) & self.mask;
            // Use MSB of tag space in separate arrays only check match against root_h's tag!
            self.cur_lb = self.last_b[ri];
            self.cur_rc = self.run_c[ri];
            if self.cur_rc > 0 && is_lo {
                // Saved root_idx in caller; check tag match via run_c != 0!
            }
        }
    }
    #[inline(always)]
    fn get(&mut self, nib_partial: usize, bit_i: usize, tbl: &Tables) -> (u8, i32, i32) {
        // nib_partial in 1..=15
        let ni = nib_partial - 1;
        let s = self.slots[self.cur_idx].st[ni];
        self.cur_st_idx = ni;
        self.cur_s = s;
        let l_st = tbl.st(self.sm.get(s as usize));
        let l_run = if self.has_run && self.cur_rc > 0 {
            let exp_b = (self.cur_lb >> (7 - bit_i)) & 1;
            let matched = if bit_i == 0 || bit_i == 4 { true } else {
                // Only valid if previous bits of THIS byte matched cur_lb! (checked by caller via cur_rc=0 on mismatch!)
                true
            };
            if matched {
                let mag = match self.cur_rc {
                    1 => 140, 2 => 260, 3 => 360, 4..=6 => 460, 7..=12 => 580, 13..=24 => 700, _ => 820,
                };
                if exp_b == 1 { mag } else { -mag }
            } else { 0 }
        } else { 0 };
        (s, l_st, l_run)
    }
    #[inline(always)]
    fn upd_bit(&mut self, bit: u32, bit_i: usize, tbl: &Tables) {
        let s = self.cur_s;
        self.sm.upd(s as usize, bit, 128);
        self.slots[self.cur_idx].st[self.cur_st_idx] = tbl.st_next[s as usize][bit as usize];
        if self.has_run && self.cur_rc > 0 {
            let exp_b = (self.cur_lb >> (7 - bit_i)) & 1;
            if bit != exp_b as u32 { self.cur_rc = 0; }
        }
    }
    #[inline(always)]
    fn upd_run_byte(&mut self, root_h: u64, b: u8) {
        if !self.has_run { return; }
        let ri = (root_h as usize) & self.mask;
        if self.run_c[ri] > 0 && self.last_b[ri] == b {
            self.run_c[ri] = self.run_c[ri].saturating_add(1);
        } else {
            self.last_b[ri] = b;
            self.run_c[ri] = 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Indirect Secondary Symbol Estimation (ISSE): maps FSM state -> (w_in, w_bias)
// ---------------------------------------------------------------------------
struct Isse {
    w1: [i32; 256], // fixed 256 scale -> logit_in weight
    w2: [i32; 256], // bias * 64
}
impl Isse {
    fn new() -> Self { Self { w1: [256; 256], w2: [0; 256] } }
    #[inline(always)]
    fn map(&self, st: u8, logit_in: i32) -> i32 {
        let i = st as usize;
        ((self.w1[i] * logit_in) >> 8) + (self.w2[i] >> 6)
    }
    #[inline(always)]
    fn upd(&mut self, st: u8, logit_in: i32, bit: u32, p_out: u16) {
        let i = st as usize;
        let err = ((bit as i32) << 12) - p_out as i32; // -4095..4095
        self.w1[i] = (self.w1[i] + ((err * (logit_in >> 6)) >> 15)).clamp(-256, 768);
        self.w2[i] = (self.w2[i] + (err >> 6)).clamp(-65_000, 65_000);
    }
}

// ---------------------------------------------------------------------------
// Fast flat logistic mixer (contiguous i32/i16 weights, auto-vectorized!)
// ---------------------------------------------------------------------------
const N_FEAT: usize = 20;
struct FlatMixer {
    n_ctx: usize,
    w: Vec<i16>, // n_ctx * N_FEAT, scale = 256
    lr_sh: i32,
}
impl FlatMixer {
    fn new(n_ctx: usize, w_init: &[i16; N_FEAT], lr_sh: i32) -> Self {
        let mut w = Vec::with_capacity(n_ctx * N_FEAT);
        for _ in 0..n_ctx { w.extend_from_slice(w_init); }
        Self { n_ctx, w, lr_sh }
    }
    #[inline(always)]
    fn mix(&self, ctx: usize, xs: &[i32; N_FEAT]) -> i32 {
        let off = (ctx % self.n_ctx) * N_FEAT;
        let ws = &self.w[off..off + N_FEAT];
        let mut s = 0i32;
        for i in 0..N_FEAT { s += (ws[i] as i32) * xs[i]; }
        (s >> 10).clamp(-2047, 2047)
    }
    #[inline(always)]
    fn upd(&mut self, ctx: usize, xs: &[i32; N_FEAT], err: i32) {
        let off = (ctx % self.n_ctx) * N_FEAT;
        let ws = &mut self.w[off..off + N_FEAT];
        let sh = self.lr_sh;
        for i in 0..N_FEAT {
            let d = (err * (xs[i] >> 3)) >> sh;
            ws[i] = (ws[i] as i32 + d).clamp(-16384, 16384) as i16;
        }
    }
}

// ---------------------------------------------------------------------------
// 33-bin logit-interpolated APM
// ---------------------------------------------------------------------------
struct Apm { n_ctx: usize, p: Vec<u32>, n: Vec<u8> }
impl Apm {
    fn new(n_ctx: usize, tbl: &Tables) -> Self {
        let mut p = Vec::with_capacity(n_ctx * 33);
        for _ in 0..n_ctx {
            for b in 0..33usize {
                let x = (b as i32 - 16) * 128;
                p.push((tbl.sq(x) as u32) << 4);
            }
        }
        Self { n_ctx, p, n: vec![0; n_ctx * 33] }
    }
    #[inline(always)]
    fn map(&self, ctx: usize, logit: i32) -> (usize, usize, u32, u16) {
        let c = ctx % self.n_ctx;
        let u = (logit + 2048).clamp(0, 4095) as u32;
        let bin = (u >> 7) as usize; // 0..31
        let frac = u & 127;
        let i0 = c * 33 + bin;
        let p0 = self.p[i0];
        let p1 = self.p[i0 + 1];
        let pv = (p0 * (128 - frac) + p1 * frac) >> 7;
        (i0, i0 + 1, frac, (pv >> 4).clamp(1, 4095) as u16)
    }
    #[inline(always)]
    fn upd(&mut self, i0: usize, i1: usize, frac: u32, bit: u32, max_n: u8) {
        let t = if bit == 1 { 65535i32 } else { 0i32 };
        for &(idx, wt) in &[(i0, 128 - frac), (i1, frac)] {
            if wt < 16 { continue; }
            let cnt = self.n[idx];
            let sh = if cnt < 4 { 2 } else if cnt < 14 { 3 } else if cnt < 40 { 4 } else { 5 };
            let cur = self.p[idx] as i32;
            self.p[idx] = (cur + ((t - cur) >> sh)).clamp(16, 65520) as u32;
            if cnt < max_n { self.n[idx] = cnt + 1; }
        }
    }
}

// ---------------------------------------------------------------------------
// Clean-room deterministic x86-64 instruction role tracker (prefix/op/modrm/sib/disp/imm)
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct X86Tracker {
    role: u8,     // 0=start/op1, 1=prefix, 2=0F_op2, 3=modrm, 4=sib, 5=disp, 6=imm
    rem: u8,      // remaining disp/imm bytes
    next_imm: u8, // pending imm bytes after disp
    cur_op: u8,
    prev_op: u8,
    rex: u8,
    has66: bool,
    two_byte: bool,
}
impl X86Tracker {
    fn new() -> Self { Self { role: 0, rem: 0, next_imm: 0, cur_op: 0, prev_op: 0, rex: 0, has66: false, two_byte: false } }
    #[inline(always)]
    fn reset_insn(&mut self) {
        self.prev_op = self.cur_op; self.role = 0; self.rem = 0; self.next_imm = 0; self.rex = 0; self.has66 = false; self.two_byte = false;
    }
    #[inline(always)]
    fn feed(&mut self, b: u8) {
        match self.role {
            0 | 1 => {
                if matches!(b, 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 | 0x2E | 0x3E | 0x26 | 0x64 | 0x65 | 0x36) {
                    if b == 0x66 { self.has66 = true; }
                    self.role = 1; return;
                }
                if (0x40..=0x4F).contains(&b) { self.rex = b; self.role = 1; return; }
                if b == 0x0F { self.two_byte = true; self.role = 2; return; }
                self.cur_op = b;
                // Classify common 1-byte x86-64 opcodes
                match b {
                    0x50..=0x5F | 0x90..=0x9F | 0xC3 | 0xC9 | 0xCC | 0xF4 | 0xFC | 0xFD | 0xA4..=0xA7 | 0xAA..=0xAF => self.reset_insn(),
                    0xE8 | 0xE9 => { self.role = 5; self.rem = 4; }
                    0xEB | 0x70..=0x7F | 0xE0..=0xE3 | 0xCD | 0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0xA8 | 0xB0..=0xB7 | 0x6A => { self.role = 6; self.rem = 1; }
                    0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D | 0xA9 | 0x68 => { self.role = 6; self.rem = if self.has66 { 2 } else { 4 }; }
                    0xB8..=0xBF => { self.role = 6; self.rem = if self.rex & 8 != 0 { 8 } else if self.has66 { 2 } else { 4 }; }
                    0xC2 => { self.role = 6; self.rem = 2; }
                    0x80 | 0x82 | 0x83 | 0x6B | 0xC0 | 0xC1 | 0xC6 => { self.role = 3; self.next_imm = 1; }
                    0x81 | 0x69 | 0xC7 => { self.role = 3; self.next_imm = if self.has66 { 2 } else { 4 }; }
                    _ if (b & 0xC0) == 0 || matches!(b, 0x63 | 0x84..=0x8F | 0xD0..=0xD3 | 0xF6 | 0xF7 | 0xFE | 0xFF) => {
                        self.role = 3; self.next_imm = 0;
                    }
                    _ => self.reset_insn(),
                }
            }
            2 => {
                self.cur_op = b;
                match b {
                    0x80..=0x8F => { self.role = 5; self.rem = 4; }
                    0xBA | 0x71..=0x73 | 0xA4 | 0xAC | 0xC2 | 0xC4..=0xC6 => { self.role = 3; self.next_imm = 1; }
                    0x05 | 0x0B | 0x31 | 0xA2 | 0xC8..=0xCF => self.reset_insn(),
                    _ => { self.role = 3; self.next_imm = 0; }
                }
            }
            3 => {
                let md = b >> 6;
                let rm = b & 7;
                if self.cur_op == 0xF6 && ((b >> 3) & 7) <= 1 && !self.two_byte { self.next_imm = 1; }
                if self.cur_op == 0xF7 && ((b >> 3) & 7) <= 1 && !self.two_byte { self.next_imm = if self.has66 { 2 } else { 4 }; }
                let disp = match (md, rm) {
                    (0, 5) => 4,
                    (1, _) => 1,
                    (2, _) => 4,
                    _ => 0,
                };
                if md != 3 && rm == 4 { self.role = 4; self.rem = disp; }
                else if disp > 0 { self.role = 5; self.rem = disp; }
                else if self.next_imm > 0 { self.role = 6; self.rem = self.next_imm; self.next_imm = 0; }
                else { self.reset_insn(); }
            }
            4 => {
                let disp = if self.rem > 0 { self.rem } else if (b & 7) == 5 { 4 } else { 0 };
                if disp > 0 { self.role = 5; self.rem = disp; }
                else if self.next_imm > 0 { self.role = 6; self.rem = self.next_imm; self.next_imm = 0; }
                else { self.reset_insn(); }
            }
            5 => {
                self.rem = self.rem.saturating_sub(1);
                if self.rem == 0 {
                    if self.next_imm > 0 { self.role = 6; self.rem = self.next_imm; self.next_imm = 0; }
                    else { self.reset_insn(); }
                }
            }
            _ => {
                self.rem = self.rem.saturating_sub(1);
                if self.rem == 0 { self.reset_insn(); }
            }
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
#[inline(always)]
fn is_w(b: u8) -> bool { b.is_ascii_alphanumeric() || b == b'_' || b >= 128 }
#[inline(always)]
fn ccls(b: u8) -> u8 {
    if b == 0 { 0 } else if b == b' ' || b == b'\t' { 1 } else if b == b'\n' || b == b'\r' { 2 }
    else if b.is_ascii_digit() { 3 } else if b.is_ascii_lowercase() { 4 } else if b.is_ascii_uppercase() { 5 }
    else if b.is_ascii_punctuation() { 6 } else { 7 }
}

// ---------------------------------------------------------------------------
// Core SPP v2 Engine (12 byte-aligned CtxMaps + ISSE chain + Multi-Anchor Match + 6 Mixers + 2 APMs)
// ---------------------------------------------------------------------------
struct Engine {
    // 12 byte-aligned ContextMaps (probe ONCE per nibble = 2 probes/byte!):
    //  0: o1 (no tag collisions, 1<<10?) -> o1..o6 + sparse + word + ind + x86 + record!
    m_o1: CtxMap,     // 1: b1 (with run!)
    m_o2: CtxMap,     // 2: b1,b2 (with run!)
    m_o3: CtxMap,     // 3: b1..b3 (with run!)
    m_o4: CtxMap,     // 4: b1..b4 (with run!)
    m_o6: CtxMap,     // 5: b1..b6 (with run!)
    m_o8: CtxMap,     // 6: b1..b8 (with run!)
    m_sp: CtxMap,     // 7: gap (b2,b4) + x86-role / csv-col context
    m_w1: CtxMap,     // 8: current word hash (+ delim)
    m_w2: CtxMap,     // 9: prev word + cur word hash
    m_ind: CtxMap,    // 10: indirect (last byte after b1, b1) + (last byte after b1,b2)
    m_rec: CtxMap,    // 11: record/column/line/SQLite/HTML/JS structural
    m_x86: CtxMap,    // 12: x86-64 opcode-role / prev_op / b1  OR  brace/tag/quote!
    o0_st: [u8; 256],
    o0_sm: StateMap,
    // ISSE chain: o0 -> o1 -> o2 -> o3 -> o4 -> o6
    isse: [Isse; 5],
    // Multi-anchor MatchModel (h=2,4,6,8 + 2-way h=4)
    mht2: Vec<u32>,
    mht4: Vec<[u32; 2]>,
    mht6: Vec<u32>,
    mht8: Vec<u32>,
    mht12: Vec<u32>,
    m_mask: usize,
    m_pos: usize,
    m_len: usize,
    m_miss: u8,
    m_sm: StateMap,
    // Indirect byte history
    ind1: [u8; 256],
    ind2: Vec<u8>,
    // Rolling state
    buf: Vec<u8>,
    hist: [u8; 8],
    hw0: u64, hw1: u64, hw2: u64, w_delim: u8, w_len: u8,
    run_len: u8, col_nl: u16, lead_sp: u8, at_bol: bool,
    csv_col: u8, csv_coff: u8,
    prev_line_cols: [[u8; 32]; 16], // previous line first 32 bytes per column!
    cur_line_cols: [[u8; 32]; 16],
    brace_d: i32, paren_d: i32, in_q: u8, in_tag: u8, tag_h: u64,
    cls_hist: u32,
    x86: X86Tracker,
    is_x86_like: bool,
    is_csv_like: bool,
    // 4 Stage-1 FlatMixers + 2 Stage-2/APM
    mix: [FlatMixer; 4],
    apm1: Apm,
    apm2: Apm,
    // Byte-start cached hashes (computed ONCE per byte!)
    bh: [u64; 12],
}

impl Engine {
    fn new(tier: &str, cap: usize, is_x86_like: bool, is_csv_like: bool, tbl: &Tables) -> Self {
        let (l_s, l_m, l_l, mb) = match tier {
            "16k" => (11, 13, 14, 15),   // ~3.5 MiB L2-resident (few collisions on 16-64 KiB!)
            "fast" => (12, 14, 15, 16),  // ~7 MiB
            "med" => (13, 15, 16, 18),   // ~18 MiB
            _ => (14, 16, 17, 19),       // ~40 MiB ("big")
        };
        // Balanced initial weights: sum ≈ 1050 (so >> 10 ≈ 1.02× — ZERO initial overconfidence!)
        let wi: [i16; N_FEAT] = [
            // o0, o1, o2, o3, o4, o6, o8, sp, w1, w2, ind, rec, x86, isse2,4,6, match, run, m_raw, bias
            40, 65, 65, 55, 45, 30, 20, 35, 50, 40, 40, 45, 50, 60, 65, 65, 220, 40, 20, 0,
        ];
        Self {
            m_o1: CtxMap::new(10, true, tbl),   // 512 lo + 512 hi (exact for all 256 o1 bytes!)
            m_o2: CtxMap::new(l_s + 2, true, tbl),
            m_o3: CtxMap::new(l_m + 1, true, tbl),
            m_o4: CtxMap::new(l_m + 1, true, tbl),
            m_o6: CtxMap::new(l_l + 1, true, tbl),
            m_o8: CtxMap::new(l_l, true, tbl),
            m_sp: CtxMap::new(l_m, false, tbl),
            m_w1: CtxMap::new(l_m + 1, true, tbl),
            m_w2: CtxMap::new(l_l, true, tbl),
            m_ind: CtxMap::new(l_s + 1, false, tbl),
            m_rec: CtxMap::new(l_m + 1, true, tbl),
            m_x86: CtxMap::new(l_m + 1, true, tbl),
            o0_st: [0; 256],
            o0_sm: StateMap::from_tbl(tbl),
            isse: [Isse::new(), Isse::new(), Isse::new(), Isse::new(), Isse::new()],
            mht2: vec![u32::MAX; 65536],
            mht4: vec![[u32::MAX; 2]; 1usize << mb],
            mht6: vec![u32::MAX; 1usize << mb],
            mht8: vec![u32::MAX; 1usize << mb],
            mht12: vec![u32::MAX; 1usize << mb],
            m_mask: (1usize << mb) - 1,
            m_pos: usize::MAX, m_len: 0, m_miss: 0,
            m_sm: StateMap::uniform(1024),
            ind1: [0; 256],
            ind2: vec![0; 65536],
            buf: Vec::with_capacity(cap),
            hist: [0; 8],
            hw0: 0, hw1: 0, hw2: 0, w_delim: 0, w_len: 0,
            run_len: 1, col_nl: 0, lead_sp: 0, at_bol: true,
            csv_col: 0, csv_coff: 0,
            prev_line_cols: [[0; 32]; 16], cur_line_cols: [[0; 32]; 16],
            brace_d: 0, paren_d: 0, in_q: 0, in_tag: 0, tag_h: 0,
            cls_hist: 0,
            x86: X86Tracker::new(),
            is_x86_like, is_csv_like,
            mix: [
                FlatMixer::new(256, &wi, 13),  // (b1>>4, bit_i, has_m)
                FlatMixer::new(256, &wi, 13),  // (ccls(b1), partial_hi, bit_i)
                FlatMixer::new(256, &wi, 13),  // (o1_cls, x86_role/in_q/csv_col, bit_i)
                FlatMixer::new(256, &wi, 12),  // (log_m_len, ccls(b1), ccls(b2), bit_i)
            ],
            apm1: Apm::new(512, tbl),
            apm2: Apm::new(256, tbl),
            bh: [0; 12],
        }
    }

    #[inline(always)]
    fn byte_start(&mut self, i: usize) {
        // 1) Update MatchModel
        let mask = self.m_mask;
        if i >= 1 {
            if self.m_pos != usize::MAX && self.m_pos > 0 && self.buf[self.m_pos - 1] == self.buf[i - 1] {
                self.m_len = (self.m_len + 1).min(255);
            } else {
                self.m_pos = usize::MAX; self.m_len = 0; self.m_miss = (self.m_miss + 1).min(3);
            }
        }
        if i >= 2 {
            let mut found = (usize::MAX, 0usize);
            if self.m_len == 0 {
                if i >= 12 {
                    let mut h = 0u64; for k in 0..12 { h = mh(h, self.buf[i - 12 + k] as u64); }
                    let idx = (h as usize) & mask;
                    let c = self.mht12[idx] as usize;
                    self.mht12[idx] = i as u32;
                    if c != u32::MAX as usize && c >= 12 && c < i && self.buf[c-12..c] == self.buf[i-12..i] { found = (c, 12); }
                }
                if i >= 8 {
                    let mut h = 0u64; for k in 0..8 { h = mh(h, self.buf[i - 8 + k] as u64); }
                    let idx = (h as usize) & mask;
                    let c = self.mht8[idx] as usize;
                    self.mht8[idx] = i as u32;
                    if found.1 < 8 && c != u32::MAX as usize && c >= 8 && c < i && self.buf[c-8..c] == self.buf[i-8..i] { found = (c, 8); }
                }
                if i >= 6 {
                    let mut h = 0u64; for k in 0..6 { h = mh(h, self.buf[i - 6 + k] as u64); }
                    let idx = (h as usize) & mask;
                    let c = self.mht6[idx] as usize;
                    self.mht6[idx] = i as u32;
                    if found.1 < 6 && c != u32::MAX as usize && c >= 6 && c < i && self.buf[c-6..c] == self.buf[i-6..i] { found = (c, 6); }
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
                                let mut ml = 4usize;
                                while ml < 32 && c > ml && i > ml && self.buf[c - 1 - ml] == self.buf[i - 1 - ml] { ml += 1; }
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
                if i >= 12 { let mut h = 0u64; for k in 0..12 { h = mh(h, self.buf[i-12+k] as u64); } self.mht12[(h as usize) & mask] = i as u32; }
                if i >= 8 { let mut h = 0u64; for k in 0..8 { h = mh(h, self.buf[i-8+k] as u64); } self.mht8[(h as usize) & mask] = i as u32; }
                if i >= 6 { let mut h = 0u64; for k in 0..6 { h = mh(h, self.buf[i-6+k] as u64); } self.mht6[(h as usize) & mask] = i as u32; }
                if i >= 4 {
                    let k4 = u32::from_le_bytes([self.buf[i-4], self.buf[i-3], self.buf[i-2], self.buf[i-1]]);
                    let idx = (k4.wrapping_mul(0x9E37_79B1) as usize) & mask;
                    let p0 = self.mht4[idx][0];
                    self.mht4[idx] = [i as u32, p0];
                }
                let k2 = ((self.buf[i-2] as usize) << 8) | self.buf[i-1] as usize;
                self.mht2[k2] = i as u32;
            }
        }

        // 2) Compute all 12 base hashes ONCE per byte!
        let [b1, b2, b3, b4, b5, b6, b7, b8] = self.hist;
        let h1 = mh(1, b1 as u64);
        let h2 = mh(h1, b2 as u64);
        let h3 = mh(h2, b3 as u64);
        let h4 = mh(h3, b4 as u64);
        let h6 = mh(mh(h4, b5 as u64), b6 as u64);
        let h8 = mh(mh(h6, b7 as u64), b8 as u64);
        let ib1 = self.ind1[b1 as usize] as u64;
        let ib2 = self.ind2[((b1 as usize) << 8) | b2 as usize] as u64;
        let h_sp = if self.is_x86_like {
            mh(mh(7, (self.x86.role as u64) << 8 | self.x86.cur_op as u64), b1 as u64)
        } else {
            mh(mh(7, b2 as u64), b4 as u64)
        };
        let h_w1 = mh(mh(8, self.hw0), self.w_delim as u64 ^ ((self.w_len.min(7) as u64) << 8));
        let h_w2 = mh(mh(9, self.hw1), if self.hw0 != 0 { self.hw0 } else { b1 as u64 });
        let h_ind = mh(mh(10, ib1 | (ib2 << 8)), (b1 as u64) | ((ccls(b2) as u64) << 8));
        let h_rec = if self.is_csv_like {
            let pv = self.prev_line_cols[(self.csv_col & 15) as usize][(self.csv_coff & 31) as usize] as u64;
            mh(mh(11, (self.csv_col as u64) | ((self.csv_coff.min(15) as u64) << 5)), (b1 as u64) | (pv << 8))
        } else if self.buf.len() >= 4096 {
            let b_pg = self.buf[self.buf.len() - 4096] as u64;
            mh(mh(11, (i & 4095) as u64), (b1 as u64) | (b_pg << 8))
        } else {
            mh(mh(11, (self.col_nl.min(63) as u64) | ((self.lead_sp.min(15) as u64) << 6)), b1 as u64)
        };
        let h_x86 = if self.is_x86_like {
            mh(mh(12, (self.x86.role as u64) | ((self.x86.cur_op as u64) << 4) | ((self.x86.prev_op as u64) << 12)), ((self.x86.rex as u64) << 8) | b1 as u64)
        } else {
            mh(mh(12, (self.brace_d as u64) | ((self.paren_d as u64) << 4) | ((self.in_q as u64) << 8) | ((self.in_tag as u64) << 16)), (self.tag_h & 0xFFFF) ^ mh(self.cls_hist as u64, b1 as u64))
        };
        self.bh = [h1, h2, h3, h4, h6, h8, h_sp, h_w1, h_w2, h_ind, h_rec, h_x86];
        self.m_o1.probe_nibble(h1, true, h1);
        self.m_o2.probe_nibble(h2, true, h2);
        self.m_o3.probe_nibble(h3, true, h3);
        self.m_o4.probe_nibble(h4, true, h4);
        self.m_o6.probe_nibble(h6, true, h6);
        self.m_o8.probe_nibble(h8, true, h8);
        self.m_sp.probe_nibble(h_sp, true, h_sp);
        self.m_w1.probe_nibble(h_w1, true, h_w1);
        self.m_w2.probe_nibble(h_w2, true, h_w2);
        self.m_ind.probe_nibble(h_ind, true, h_ind);
        self.m_rec.probe_nibble(h_rec, true, h_rec);
        self.m_x86.probe_nibble(h_x86, true, h_x86);
    }

    #[inline(always)]
    fn probe_hi_nibble(&mut self, hi: usize) {
        let salt = mh(0xA55A_5AA5_1234_5678, hi as u64);
        self.m_o1.probe_nibble(self.bh[0] ^ salt, false, self.bh[0]);
        self.m_o2.probe_nibble(self.bh[1] ^ salt, false, self.bh[1]);
        self.m_o3.probe_nibble(self.bh[2] ^ salt, false, self.bh[2]);
        self.m_o4.probe_nibble(self.bh[3] ^ salt, false, self.bh[3]);
        self.m_o6.probe_nibble(self.bh[4] ^ salt, false, self.bh[4]);
        self.m_o8.probe_nibble(self.bh[5] ^ salt, false, self.bh[5]);
        self.m_sp.probe_nibble(self.bh[6] ^ salt, false, self.bh[6]);
        self.m_w1.probe_nibble(self.bh[7] ^ salt, false, self.bh[7]);
        self.m_w2.probe_nibble(self.bh[8] ^ salt, false, self.bh[8]);
        self.m_ind.probe_nibble(self.bh[9] ^ salt, false, self.bh[9]);
        self.m_rec.probe_nibble(self.bh[10] ^ salt, false, self.bh[10]);
        self.m_x86.probe_nibble(self.bh[11] ^ salt, false, self.bh[11]);
    }

    #[inline(always)]
    fn byte_end(&mut self, b: u8) {
        let [b1, b2, ..] = self.hist;
        self.m_o1.upd_run_byte(self.bh[0], b);
        self.m_o2.upd_run_byte(self.bh[1], b);
        self.m_o3.upd_run_byte(self.bh[2], b);
        self.m_o4.upd_run_byte(self.bh[3], b);
        self.m_o6.upd_run_byte(self.bh[4], b);
        self.m_o8.upd_run_byte(self.bh[5], b);
        self.m_w1.upd_run_byte(self.bh[7], b);
        self.m_w2.upd_run_byte(self.bh[8], b);
        self.m_rec.upd_run_byte(self.bh[10], b);
        self.m_x86.upd_run_byte(self.bh[11], b);

        self.ind1[b1 as usize] = b;
        self.ind2[((b1 as usize) << 8) | b2 as usize] = b;
        self.run_len = if b == b1 { self.run_len.saturating_add(1) } else { 1 };
        if self.is_x86_like { self.x86.feed(b); }
        if b == b'\n' {
            self.col_nl = 0; self.at_bol = true; self.lead_sp = 0;
            if self.is_csv_like {
                self.prev_line_cols = self.cur_line_cols;
                self.cur_line_cols = [[0; 32]; 16];
                self.csv_col = 0; self.csv_coff = 0;
            }
        } else {
            self.col_nl = self.col_nl.saturating_add(1);
            if self.at_bol {
                if b == b' ' || b == b'\t' { self.lead_sp = self.lead_sp.saturating_add(1); } else { self.at_bol = false; }
            }
            if self.is_csv_like {
                if b == b',' { self.csv_col = self.csv_col.saturating_add(1); self.csv_coff = 0; }
                else {
                    if self.csv_col < 16 && self.csv_coff < 32 {
                        self.cur_line_cols[self.csv_col as usize][self.csv_coff as usize] = b;
                    }
                    self.csv_coff = self.csv_coff.saturating_add(1);
                }
            }
        }
        match b {
            b'{' => self.brace_d = (self.brace_d + 1).min(15),
            b'}' => self.brace_d = (self.brace_d - 1).max(0),
            b'(' => self.paren_d = (self.paren_d + 1).min(15),
            b')' => self.paren_d = (self.paren_d - 1).max(0),
            b'"' | b'\'' => self.in_q = if self.in_q == b { 0 } else { b },
            b'<' => { self.in_tag = 1; self.tag_h = 0; }
            b'>' => { self.in_tag = 0; }
            _ if self.in_tag == 1 => {
                if b == b' ' || b == b'\n' || b == b'/' { if self.tag_h != 0 { self.in_tag = 2; } }
                else { self.tag_h = mh(self.tag_h, b as u64); }
            }
            _ => {}
        }
        self.cls_hist = (self.cls_hist << 3) | ccls(b) as u32;
        if is_w(b) {
            self.hw0 = self.hw0.wrapping_mul(131).wrapping_add(b as u64);
            self.w_len = self.w_len.saturating_add(1);
        } else {
            if self.hw0 != 0 { self.hw2 = self.hw1; self.hw1 = self.hw0; self.hw0 = 0; self.w_len = 0; }
            self.w_delim = b;
        }
        self.buf.push(b);
        self.hist.rotate_right(1);
        self.hist[0] = b;
        if self.m_pos != usize::MAX {
            self.m_pos += 1;
            if self.m_pos >= self.buf.len() { self.m_pos = usize::MAX; self.m_len = 0; }
        }
    }

    #[inline(always)]
    fn step_bit(&mut self, tbl: &Tables, bit_i: usize, partial: usize, nib_p: usize, known: u32, enc: Option<&mut RcEnc>, dec: Option<&mut RcDec>) -> u32 {
        let [b1, b2, ..] = self.hist;
        let o0_s = self.o0_st[partial];
        let l0 = tbl.st(self.o0_sm.get(o0_s as usize));
        let (s1, l1, r1) = self.m_o1.get(nib_p, bit_i, tbl);
        let (s2, l2, r2) = self.m_o2.get(nib_p, bit_i, tbl);
        let (s3, l3, r3) = self.m_o3.get(nib_p, bit_i, tbl);
        let (s4, l4, r4) = self.m_o4.get(nib_p, bit_i, tbl);
        let (s6, l6, r6) = self.m_o6.get(nib_p, bit_i, tbl);
        let (_, l8, r8) = self.m_o8.get(nib_p, bit_i, tbl);
        let (_, lsp, _) = self.m_sp.get(nib_p, bit_i, tbl);
        let (_, lw1, rw1) = self.m_w1.get(nib_p, bit_i, tbl);
        let (_, lw2, rw2) = self.m_w2.get(nib_p, bit_i, tbl);
        let (_, lind, _) = self.m_ind.get(nib_p, bit_i, tbl);
        let (_, lrec, rrec) = self.m_rec.get(nib_p, bit_i, tbl);
        let (_, lx86, rx86) = self.m_x86.get(nib_p, bit_i, tbl);

        // ISSE cascade: o0 -> o1 -> o2 -> o3 -> o4 -> o6
        let li1 = self.isse[0].map(s1, l0);
        let li2 = self.isse[1].map(s2, li1);
        let li3 = self.isse[2].map(s3, li2);
        let li4 = self.isse[3].map(s4, li3);
        let li6 = self.isse[4].map(s6, li4);

        // MatchModel (u32 shift prevents u8 >> 8 wrap bug!)
        let mut l_m = 0i32;
        let mut m_raw = 0i32;
        let mut m_ctx: Option<usize> = None;
        let mut m_act = 0usize;
        if self.m_pos != usize::MAX && self.m_len >= 2 {
            let mb = self.buf[self.m_pos];
            if bit_i == 0 || ((mb as u32) >> (8 - bit_i)) == ((partial as u32) & ((1u32 << bit_i) - 1)) {
                let exp_b = ((mb >> (7 - bit_i)) & 1) as usize;
                let lb = if self.m_len < 4 { 0 } else if self.m_len < 8 { 1 } else if self.m_len < 16 { 2 } else if self.m_len < 32 { 3 } else if self.m_len < 64 { 4 } else { 5 };
                let ctx = (lb << 5) | (exp_b << 4) | (bit_i << 1) | if self.m_len >= 8 { 1 } else { 0 };
                let mp = self.m_sm.get(ctx);
                l_m = tbl.st(mp);
                let mag = match self.m_len { 2 => 200, 3..=4 => 420, 5..=8 => 700, 9..=16 => 980, _ => 1300 };
                m_raw = if exp_b == 1 { mag } else { -mag };
                m_ctx = Some(ctx);
                m_act = lb + 1;
            } else {
                self.m_pos = usize::MAX; self.m_len = 0; self.m_miss = 3;
            }
        }
        // Combined run logit across all maps
        let l_run = ((r1 + r2 + r3 * 2 + r4 * 2 + r6 * 2 + r8 * 2 + rw1 + rw2 + rrec + rx86) >> 2).clamp(-1800, 1800);

        let xs: [i32; N_FEAT] = [
            l0, l1, l2, l3, l4, l6, l8, lsp, lw1, lw2, lind, lrec, lx86,
            li2, li4, li6, l_m, l_run, m_raw, 256,
        ];

        let mc0 = ((b1 as usize) >> 4) * 16 + bit_i * 2 + usize::from(m_act > 0);
        let mc1 = (ccls(b1) as usize) * 32 + ((partial & 7) << 2) + (bit_i >> 1);
        let mc2 = if self.is_x86_like {
            ((self.x86.role as usize) * 32 + (bit_i << 2) + (ccls(b1) as usize & 3)) & 255
        } else if self.is_csv_like {
            (((self.csv_col & 15) as usize) * 16 + bit_i * 2 + usize::from(self.in_q != 0)) & 255
        } else {
            (((ccls(b1) as usize) << 5) | ((ccls(b2) as usize) << 2) | (bit_i >> 1)) & 255
        };
        let mc3 = ((m_act.min(7)) * 32 + (bit_i << 2) + (self.m_miss as usize & 3)) & 255;

        let ml0 = self.mix[0].mix(mc0, &xs);
        let ml1 = self.mix[1].mix(mc1, &xs);
        let ml2 = self.mix[2].mix(mc2, &xs);
        let ml3 = self.mix[3].mix(mc3, &xs);
        let logit = ((ml0 + ml1 + ml2 + ml3) >> 2).clamp(-2047, 2047);

        let a1c = (bit_i << 6) | ((b1 as usize >> 4) << 2) | (self.m_miss as usize & 3);
        let (a1i0, a1i1, a1f, a1p) = self.apm1.map(a1c, logit);
        let p_blend1 = ((a1p as u32 * 3 + tbl.sq(logit) as u32) >> 2).clamp(1, 4095) as u16;
        let l_b1 = tbl.st(p_blend1);
        let a2c = ((b1 as usize & 0xF0) | (partial & 0x0F)) & 255;
        let (a2i0, a2i1, a2f, a2p) = self.apm2.map(a2c, l_b1);
        let p_final = ((a2p as u32 + p_blend1 as u32) >> 1).clamp(1, 4095) as u16;

        let bit = if let Some(e) = enc { e.enc(known, p_final); known }
        else if let Some(d) = dec { d.dec(p_final) }
        else { known };

        // Update all models identically on encoder & decoder
        let err = ((bit as i32) << 12) - tbl.sq(logit) as i32;
        self.mix[0].upd(mc0, &xs, err);
        self.mix[1].upd(mc1, &xs, err);
        self.mix[2].upd(mc2, &xs, err);
        self.mix[3].upd(mc3, &xs, err);
        self.apm1.upd(a1i0, a1i1, a1f, bit, 80);
        self.apm2.upd(a2i0, a2i1, a2f, bit, 80);

        self.isse[0].upd(s1, l0, bit, tbl.sq(li1));
        self.isse[1].upd(s2, li1, bit, tbl.sq(li2));
        self.isse[2].upd(s3, li2, bit, tbl.sq(li3));
        self.isse[3].upd(s4, li3, bit, tbl.sq(li4));
        self.isse[4].upd(s6, li4, bit, tbl.sq(li6));

        self.o0_sm.upd(o0_s as usize, bit, 128);
        self.o0_st[partial] = tbl.st_next[o0_s as usize][bit as usize];
        self.m_o1.upd_bit(bit, bit_i, tbl);
        self.m_o2.upd_bit(bit, bit_i, tbl);
        self.m_o3.upd_bit(bit, bit_i, tbl);
        self.m_o4.upd_bit(bit, bit_i, tbl);
        self.m_o6.upd_bit(bit, bit_i, tbl);
        self.m_o8.upd_bit(bit, bit_i, tbl);
        self.m_sp.upd_bit(bit, bit_i, tbl);
        self.m_w1.upd_bit(bit, bit_i, tbl);
        self.m_w2.upd_bit(bit, bit_i, tbl);
        self.m_ind.upd_bit(bit, bit_i, tbl);
        self.m_rec.upd_bit(bit, bit_i, tbl);
        self.m_x86.upd_bit(bit, bit_i, tbl);
        if let Some(c) = m_ctx { self.m_sm.upd(c, bit, 96); }
        bit
    }
}

fn sniff_types(data: &[u8]) -> (bool, bool) {
    let n = data.len().min(4096);
    if n < 64 { return (false, false); }
    let mut e8e9 = 0usize;
    let mut rex = 0usize;
    let mut non_ascii = 0usize;
    let mut commas = 0usize;
    let mut nl = 0usize;
    for &b in &data[..n] {
        if b == 0xE8 || b == 0xE9 { e8e9 += 1; }
        if b == 0x48 || b == 0x4C || b == 0x49 { rex += 1; }
        if b < 9 || (b > 13 && b < 32) || b > 126 { non_ascii += 1; }
        if b == b',' { commas += 1; }
        if b == b'\n' { nl += 1; }
    }
    let x86 = non_ascii * 10 > n && e8e9 * 100 >= n && rex * 50 >= n;
    let csv = !x86 && non_ascii * 50 < n && nl >= 4 && commas >= nl * 2;
    (x86, csv)
}

fn bcj_rip_enc(data: &[u8]) -> Vec<u8> {
    let mut b = data.to_vec();
    let n = b.len();
    let mut i = 0usize;
    while i + 5 <= n {
        let op = b[i];
        if op == 0xE8 || op == 0xE9 {
            let rel = i32::from_le_bytes(b[i+1..i+5].try_into().unwrap());
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                let av = (rel as i64 + (i + 5) as i64) as u32;
                b[i+1..i+5].copy_from_slice(&av.to_le_bytes());
            }
            i += 5; continue;
        }
        if op == 0x0F && i + 6 <= n && (0x80..=0x8F).contains(&b[i+1]) {
            let rel = i32::from_le_bytes(b[i+2..i+6].try_into().unwrap());
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                let av = (rel as i64 + (i + 6) as i64) as u32;
                b[i+2..i+6].copy_from_slice(&av.to_le_bytes());
            }
            i += 6; continue;
        }
        if (op == 0x48 || op == 0x4C) && i + 7 <= n && (b[i+1] == 0x8B || b[i+1] == 0x8D) && (b[i+2] & 0xC7) == 0x05 {
            let rel = i32::from_le_bytes(b[i+3..i+7].try_into().unwrap());
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                let av = (rel as i64 + (i + 7) as i64) as u32;
                b[i+3..i+7].copy_from_slice(&av.to_le_bytes());
            }
            i += 7; continue;
        }
        i += 1;
    }
    b
}

fn bcj_rip_dec(data: &[u8]) -> Vec<u8> {
    let mut b = data.to_vec();
    let n = b.len();
    let mut i = 0usize;
    while i + 5 <= n {
        let op = b[i];
        if op == 0xE8 || op == 0xE9 {
            let av = u32::from_le_bytes(b[i+1..i+5].try_into().unwrap());
            let rel = av.wrapping_sub((i + 5) as u32) as i32;
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                b[i+1..i+5].copy_from_slice(&rel.to_le_bytes());
            }
            i += 5; continue;
        }
        if op == 0x0F && i + 6 <= n && (0x80..=0x8F).contains(&b[i+1]) {
            let av = u32::from_le_bytes(b[i+2..i+6].try_into().unwrap());
            let rel = av.wrapping_sub((i + 6) as u32) as i32;
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                b[i+2..i+6].copy_from_slice(&rel.to_le_bytes());
            }
            i += 6; continue;
        }
        if (op == 0x48 || op == 0x4C) && i + 7 <= n && (b[i+1] == 0x8B || b[i+1] == 0x8D) && (b[i+2] & 0xC7) == 0x05 {
            let av = u32::from_le_bytes(b[i+3..i+7].try_into().unwrap());
            let rel = av.wrapping_sub((i + 7) as u32) as i32;
            if (-0x0100_0000..0x0100_0000).contains(&rel) {
                b[i+3..i+7].copy_from_slice(&rel.to_le_bytes());
            }
            i += 7; continue;
        }
        i += 1;
    }
    b
}

fn tier_id(t: &str) -> u8 { match t { "16k" => 0, "fast" => 1, "med" => 2, _ => 3 } }
fn id_tier(id: u8) -> &'static str { match id { 0 => "16k", 1 => "fast", 2 => "med", _ => "big" } }

fn enc_bytes(raw: &[u8], tier: &str, tbl: &Tables) -> Vec<u8> {
    let (is_x86, is_csv) = sniff_types(raw);
    let data = if is_x86 { bcj_rip_enc(raw) } else { raw.to_vec() };
    let mut eng = Engine::new(tier, data.len(), is_x86, is_csv, tbl);
    let mut rc = RcEnc::new(data.len() / 2 + 16);
    for (i, &b) in data.iter().enumerate() {
        eng.byte_start(i);
        let mut partial = 1usize;
        for bit_i in 0..4usize {
            let known = ((b >> (7 - bit_i)) & 1) as u32;
            eng.step_bit(tbl, bit_i, partial, partial, known, Some(&mut rc), None);
            partial = (partial << 1) | known as usize;
        }
        let hi = partial & 0xF;
        eng.probe_hi_nibble(hi);
        let mut nib_p = 1usize;
        for bit_i in 4..8usize {
            let known = ((b >> (7 - bit_i)) & 1) as u32;
            eng.step_bit(tbl, bit_i, partial, nib_p, known, Some(&mut rc), None);
            partial = (partial << 1) | known as usize;
            nib_p = (nib_p << 1) | known as usize;
        }
        eng.byte_end(b);
    }
    let body = rc.finish();
    let flags = (u8::from(is_x86)) | (u8::from(is_csv) << 1) | (tier_id(tier) << 2);
    let mut out = Vec::with_capacity(9 + body.len());
    out.extend_from_slice(b"A2V2");
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.push(flags);
    out.extend_from_slice(&body);
    out
}

fn dec_bytes(arch: &[u8], tbl: &Tables) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 9 || &arch[..4] != b"A2V2" { return Err("bad A2V2"); }
    let raw_len = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let flags = arch[8];
    let is_x86 = (flags & 1) != 0;
    let is_csv = (flags & 2) != 0;
    let tier = id_tier(flags >> 2);
    let mut eng = Engine::new(tier, raw_len, is_x86, is_csv, tbl);
    let mut rc = RcDec::new(&arch[9..]);
    let mut out = Vec::with_capacity(raw_len);
    for i in 0..raw_len {
        eng.byte_start(i);
        let mut partial = 1usize;
        for bit_i in 0..4usize {
            let bit = eng.step_bit(tbl, bit_i, partial, partial, 0, None, Some(&mut rc));
            partial = (partial << 1) | bit as usize;
        }
        let hi = partial & 0xF;
        eng.probe_hi_nibble(hi);
        let mut nib_p = 1usize;
        for bit_i in 4..8usize {
            let bit = eng.step_bit(tbl, bit_i, partial, nib_p, 0, None, Some(&mut rc));
            partial = (partial << 1) | bit as usize;
            nib_p = (nib_p << 1) | bit as usize;
        }
        let b = partial as u8;
        eng.byte_end(b);
        out.push(b);
    }
    Ok(if is_x86 { bcj_rip_dec(&out) } else { out })
}

fn collect_files(root: &Path, base: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    let mut ents: Vec<_> = fs::read_dir(root).unwrap().map(|e| e.unwrap().path()).collect();
    ents.sort();
    for p in ents {
        if p.is_dir() { collect_files(&p, base, out); }
        else if p.is_file() {
            let rel = p.strip_prefix(base).unwrap().to_string_lossy().to_string();
            out.push((rel, fs::read(&p).unwrap()));
        }
    }
}

fn enc_dir(dir: &Path, tier: &str, solid: bool, tbl: &Tables) -> Vec<u8> {
    let mut files = Vec::new();
    collect_files(dir, dir, &mut files);
    // Extension-sort for solid cohesion
    if solid {
        files.sort_by(|a, b| {
            let ea = Path::new(&a.0).extension().and_then(|s| s.to_str()).unwrap_or("");
            let eb = Path::new(&b.0).extension().and_then(|s| s.to_str()).unwrap_or("");
            (ea, &a.0).cmp(&(eb, &b.0))
        });
        let mut cat = Vec::new();
        let mut out = Vec::new();
        out.extend_from_slice(b"A2DS");
        out.extend_from_slice(&(files.len() as u32).to_le_bytes());
        for (nm, bytes) in &files {
            out.extend_from_slice(&(nm.len() as u16).to_le_bytes());
            out.extend_from_slice(nm.as_bytes());
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            cat.extend_from_slice(bytes);
        }
        let body = enc_bytes(&cat, tier, tbl);
        out.extend_from_slice(&body);
        out
    } else {
        // Parallel per-file archive!
        let parts: Vec<Vec<u8>> = thread::scope(|sc| {
            let hs: Vec<_> = files.iter().map(|(_, b)| {
                sc.spawn(move || enc_bytes(b, tier, tbl))
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = Vec::new();
        out.extend_from_slice(b"A2DP");
        out.extend_from_slice(&(files.len() as u32).to_le_bytes());
        for ((nm, _), part) in files.iter().zip(parts.iter()) {
            out.extend_from_slice(&(nm.len() as u16).to_le_bytes());
            out.extend_from_slice(nm.as_bytes());
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
        }
        for part in parts { out.extend_from_slice(&part); }
        out
    }
}

fn dec_dir(arch: &[u8], out_dir: &Path, tbl: &Tables) -> Result<usize, &'static str> {
    if arch.len() < 8 { return Err("short dir arch"); }
    let solid = &arch[..4] == b"A2DS";
    if !solid && &arch[..4] != b"A2DP" { return Err("bad dir magic"); }
    let nf = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let mut p = 8usize;
    let mut metas = Vec::with_capacity(nf);
    for _ in 0..nf {
        let nl = u16::from_le_bytes(arch[p..p+2].try_into().unwrap()) as usize; p += 2;
        let nm = String::from_utf8(arch[p..p+nl].to_vec()).map_err(|_| "utf8")?; p += nl;
        let ln = u32::from_le_bytes(arch[p..p+4].try_into().unwrap()) as usize; p += 4;
        metas.push((nm, ln));
    }
    if solid {
        let cat = dec_bytes(&arch[p..], tbl)?;
        let mut off = 0usize;
        for (nm, ln) in metas {
            let dst = out_dir.join(nm);
            if let Some(par) = dst.parent() { fs::create_dir_all(par).unwrap(); }
            fs::write(dst, &cat[off..off+ln]).unwrap();
            off += ln;
        }
        Ok(off)
    } else {
        let mut slices = Vec::with_capacity(nf);
        for &(_, ln) in &metas { slices.push(&arch[p..p+ln]); p += ln; }
        let parts: Vec<Result<Vec<u8>, &'static str>> = thread::scope(|sc| {
            let hs: Vec<_> = slices.into_iter().map(|sl| sc.spawn(move || dec_bytes(sl, tbl))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut tot = 0usize;
        for ((nm, _), pr) in metas.into_iter().zip(parts) {
            let b = pr?; tot += b.len();
            let dst = out_dir.join(nm);
            if let Some(par) = dst.parent() { fs::create_dir_all(par).unwrap(); }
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
            let raw = fs::read(&args[3]).expect("read");
            let t0 = Instant::now();
            let arch = enc_bytes(&raw, &args[2], &tbl);
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&args[4], &arch).expect("write");
            eprintln!("ENC tier={} raw={} arch={} ({:.2}%) enc_ms={:.2}", args[2], raw.len(), arch.len(), 100.0 * arch.len() as f64 / raw.len().max(1) as f64, dt);
        }
        "dec" => {
            let arch = fs::read(&args[2]).expect("read");
            let t0 = Instant::now();
            let raw = dec_bytes(&arch, &tbl).expect("dec");
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&args[3], &raw).expect("write");
            eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", arch.len(), raw.len(), dt, (raw.len() as f64 / 1e6) / (dt / 1000.0));
        }
        "enc_dir" => {
            let solid = args[2] == "solid";
            let t0 = Instant::now();
            let arch = enc_dir(Path::new(&args[4]), &args[3], solid, &tbl);
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&args[5], &arch).expect("write");
            eprintln!("ENC_DIR mode={} tier={} arch={} enc_ms={:.1}", args[2], args[3], arch.len(), dt);
        }
        "dec_dir" => {
            let arch = fs::read(&args[2]).expect("read");
            let t0 = Instant::now();
            let tot = dec_dir(&arch, Path::new(&args[3]), &tbl).expect("dec_dir");
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!("DEC_DIR arch={} raw={} dec_ms={:.2} ({:.1} MB/s)", arch.len(), tot, dt, (tot as f64 / 1e6) / (dt / 1000.0));
        }
        _ => panic!("unknown cmd"),
    }
}
