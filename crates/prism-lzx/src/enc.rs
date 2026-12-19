//! Encoder: match finders, parsers and the block entropy coder.

use crate::huff::{self, EncTable};
use crate::seq::{self, MIN_MATCH};
use crate::{write_varint, BLOCK_MAX, MAGIC};

#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub level: i32,
    pub window_log: u8,
}

impl Params {
    pub fn for_level(level: i32, input_len: usize) -> Params {
        let level = level.clamp(1, 22);
        let mut wlog: u8 = match level {
            1..=2 => 19,
            3..=5 => 21,
            6..=12 => 22,
            13..=17 => 23,
            18..=19 => 24,
            _ => 27,
        };
        // no point in a window larger than the input
        let need = (usize::BITS - input_len.max(1 << 10).saturating_sub(1).leading_zeros()) as u8;
        wlog = wlog.min(need.max(crate::MIN_WINDOW_LOG));
        Params { level, window_log: wlog }
    }
}

/// One LZ sequence: `ll` literals, then a match of `ml` bytes at distance `dist`.
#[derive(Clone, Copy, Debug)]
pub struct Seq {
    pub ll: u32,
    pub ml: u32,
    pub dist: u32,
}

pub fn compress(data: &[u8], level: i32) -> Vec<u8> {
    compress_with(data, Params::for_level(level, data.len()))
}

pub fn compress_with(data: &[u8], p: Params) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.extend_from_slice(&MAGIC);
    out.push(p.window_log);
    out.push(0);
    write_varint(&mut out, data.len() as u64);
    let mut parser = crate::enc::Parser::new(data, p);
    let mut reps: [u32; 3] = [1, 4, 8];
    let mut tabs = Tabs::default();
    let mut scratch = Scratch::default();
    if data.is_empty() {
        write_varint(&mut out, 4); // empty raw last block
        return out;
    }
    let mut bs = 0usize;
    let mut seqs: Vec<Seq> = Vec::new();
    while bs < data.len() {
        let be = (bs + BLOCK_MAX).min(data.len());
        let last = be == data.len();
        let block = &data[bs..be];
        // RLE block?
        if block.iter().all(|&b| b == block[0]) {
            write_varint(&mut out, ((block.len() as u64) << 3) | ((last as u64) << 2) | 1);
            out.push(block[0]);
            parser.skip(bs, be);
            bs = be;
            continue;
        }
        seqs.clear();
        parser.parse(bs, be, &reps, &mut seqs);
        let saved = reps;
        let saved_tabs = tabs.clone();
        let body = encode_block(data, bs, be, &seqs, &mut reps, &mut tabs, &mut scratch);
        match body {
            Some(b) if b.len() < block.len() => {
                write_varint(&mut out, ((b.len() as u64) << 3) | ((last as u64) << 2) | 2);
                out.extend_from_slice(&b);
            }
            _ => {
                reps = saved;
                tabs = saved_tabs;
                write_varint(&mut out, ((block.len() as u64) << 3) | ((last as u64) << 2));
                out.extend_from_slice(block);
            }
        }
        bs = be;
    }
    out
}

// ---------------------------------------------------------------- entropy


/// Aligned offset bits are sent when they save at least this many
/// thousandths of the block's bits.
#[inline(always)]
fn align_min() -> u64 {
    5
}

/// Table state shared by consecutive compressed blocks: the lengths each
/// table was last sent with (mode 0), which a later block may repeat (mode 3).
#[derive(Clone, Default)]
pub struct Tabs {
    prev: [Option<Vec<u8>>; 6],
}
const T_LIT: usize = 0;
const T_CMD: usize = 1;
const T_LL: usize = 2;
const T_ML: usize = 3;
const T_OF: usize = 4;
const T_AL: usize = 5;

/// Longest code length for every sequence table.
const SEQ_MAX_BITS: u32 = 11;

#[inline(always)]
fn rep_tol() -> u64 {
    0
}

fn bits_with(h: &[u32], lens: &[u8]) -> Option<u64> {
    let mut b = 0u64;
    for (&c, &l) in h.iter().zip(lens) {
        if c > 0 {
            if l == 0 {
                return None;
            }
            b += c as u64 * l as u64;
        }
    }
    Some(b)
}

/// Picks fresh lengths or the previous table, whichever codes `h` in fewer
/// bits counting the table header. Returns (lengths, repeat).
fn choose(h: &[u32], prev: &Option<Vec<u8>>, maxb: u32) -> (Vec<u8>, bool) {
    let lens = huff::build_lengths(h, maxb);
    if let Some(p) = prev {
        if let Some(pb) = bits_with(h, p) {
            let mut hdr = Vec::new();
            huff::write_lengths(&mut hdr, &lens);
            let nb = bits_with(h, &lens).unwrap_or(u64::MAX) + hdr.len() as u64 * 8;
            if pb * 1000 <= nb * (1000 + rep_tol()) {
                return (p.clone(), true);
            }
        }
    }
    (lens, false)
}

fn write_table(out: &mut Vec<u8>, h: &[u32], prev: &mut Option<Vec<u8>>, maxb: u32) -> EncTable {
    let used: Vec<usize> = (0..h.len()).filter(|&i| h[i] > 0).collect();
    if used.is_empty() {
        out.push(2);
        *prev = None;
        return EncTable::from_lengths(vec![0u8; h.len()]);
    }
    if used.len() == 1 {
        out.push(1);
        out.push(used[0] as u8);
        *prev = None;
        let mut lens = vec![0u8; h.len()];
        lens[used[0]] = 1;
        EncTable::from_lengths(lens)
    } else {
        let (lens, rep) = choose(h, prev, maxb);
        if rep {
            out.push(3);
        } else {
            out.push(0);
            huff::write_lengths(out, &lens);
            *prev = Some(lens.clone());
        }
        EncTable::from_lengths(lens)
    }
}

/// Encodes one block's literals and sequences. `reps` is updated to the
/// decoder's state after the block.
/// Literal buffers reused from block to block (allocated and zeroed once).
pub struct Scratch {
    lits: Vec<u8>,
    subs: Vec<u8>,
    /// coded literal streams
    lbuf: Vec<u8>,
    /// coded sequence streams A, B and C
    sbuf: Vec<u8>,
    codes: Vec<Codes>,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch { lits: vec![0u8; BLOCK_MAX + 16], subs: vec![0u8; BLOCK_MAX + 16], lbuf: Vec::new(), sbuf: Vec::new(), codes: Vec::new() }
    }
}

/// One sequence's symbols and extra bits, computed once for the histograms
/// and then written.
#[derive(Clone, Copy, Default)]
struct Codes {
    cmd: u8,
    llc: u8,
    mlc: u8,
    ofc: u8,
    lle: u8,
    mle: u8,
    ofe: u8,
    llv: u32,
    mlv: u32,
    ofv: u32,
}

/// LSB-first bit writer into a region the caller sized for the worst case,
/// with no bounds checks: `add` appends up to 56 - 7 bits, `flush` stores
/// the whole bytes.
struct RawBits {
    p: *mut u8,
    pos: usize,
    acc: u64,
    n: u32,
}

impl RawBits {
    #[inline(always)]
    fn add(&mut self, v: u64, nb: u32) {
        self.acc |= v << self.n;
        self.n += nb;
    }
    #[inline(always)]
    fn code(&mut self, e: u32) {
        self.add((e & 0xffff) as u64, e >> 16);
    }
    /// SAFETY: the caller keeps pos + 8 within the region.
    #[inline(always)]
    unsafe fn flush(&mut self) {
        unsafe { core::ptr::write_unaligned(self.p.add(self.pos) as *mut u64, self.acc.to_le()) };
        let bytes = (self.n >> 3) as usize;
        self.pos += bytes;
        self.acc >>= bytes * 8;
        self.n &= 7;
    }
    /// SAFETY: as for `flush`.
    unsafe fn finish(&mut self) -> usize {
        unsafe { self.flush() };
        if self.n > 0 {
            unsafe { *self.p.add(self.pos) = self.acc as u8 };
            self.pos += 1;
        }
        self.pos
    }
}

pub fn encode_block(data: &[u8], bs: usize, be: usize, seqs: &[Seq], reps: &mut [u32; 3], tabs: &mut Tabs, scratch: &mut Scratch) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((be - bs) / 2 + 64);
    write_varint(&mut out, (be - bs) as u64);
    // literals and sub-literals (byte minus the byte at rep0), gathered with
    // 16-byte wild copies into buffers that have 16 bytes of slack
    if scratch.lits.len() < be - bs + 16 {
        scratch.lits.resize(be - bs + 16, 0);
        scratch.subs.resize(be - bs + 16, 0);
    }
    let (lits, subs) = (&mut scratch.lits[..], &mut scratch.subs[..]);
    let mut nl = 0usize;
    let mut p = bs;
    let mut r = *reps;
    #[inline(always)]
    fn push(data: &[u8], lits: &mut [u8], subs: &mut [u8], nl: &mut usize, a: usize, b: usize, r0: usize) {
        let nl0 = *nl;
        let len = b - a;
        if a >= r0 && b + 16 <= data.len() && nl0 + len + 16 <= lits.len().min(subs.len()) {
            // SAFETY: reads stay below data.len() (b + 16 bound) and at or
            // above 0 (a >= r0); writes stay below nl0 + len + 16 <= buffer len
            unsafe {
                let dp = data.as_ptr();
                let (lp, sp) = (lits.as_mut_ptr().add(nl0), subs.as_mut_ptr().add(nl0));
                let mut k = 0;
                while k < len {
                    let x = core::ptr::read_unaligned(dp.add(a + k) as *const [u8; 16]);
                    let m = core::ptr::read_unaligned(dp.add(a + k - r0) as *const [u8; 16]);
                    let mut o = [0u8; 16];
                    for i in 0..16 {
                        o[i] = x[i].wrapping_sub(m[i]);
                    }
                    core::ptr::write_unaligned(lp.add(k) as *mut [u8; 16], x);
                    core::ptr::write_unaligned(sp.add(k) as *mut [u8; 16], o);
                    k += 16;
                }
            }
        } else {
            for q in a..b {
                let m = if q >= r0 { data[q - r0] } else { 0 };
                lits[nl0 + q - a] = data[q];
                subs[nl0 + q - a] = data[q].wrapping_sub(m);
            }
        }
        *nl += len;
    }
    for s in seqs {
        push(data, lits, subs, &mut nl, p, p + s.ll as usize, r[0] as usize);
        p += (s.ll + s.ml) as usize;
        let d = s.dist;
        if d == r[0] {
        } else if d == r[1] {
            r = [d, r[0], r[2]];
        } else if d == r[2] {
            r = [d, r[0], r[1]];
        } else {
            r = [d, r[0], r[1]];
        }
    }
    push(data, lits, subs, &mut nl, p, be, r[0] as usize);
    let (lits, subs) = (&lits[..nl], &subs[..nl]);
    let (hl, hs) = (byte_hist(lits), byte_hist(subs));
    let (cl, cs) = (lit_cost(&hl, nl), lit_cost(&hs, nl));
    if cs + cs / 50 < cl {
        encode_literals(&mut out, subs, &hs, 3, &mut tabs.prev[T_LIT], &mut scratch.lbuf);
    } else {
        encode_literals(&mut out, lits, &hl, 2, &mut tabs.prev[T_LIT], &mut scratch.lbuf);
    }
    write_varint(&mut out, seqs.len() as u64);
    if seqs.is_empty() {
        return Some(out);
    }
    // codes and every histogram in one pass
    let codes = &mut scratch.codes;
    codes.clear();
    codes.reserve(seqs.len());
    let mut hcmd = [0u32; seq::CMD_ALPHA];
    let mut hll = [0u32; seq::LL_ALPHA];
    let mut hml = [0u32; seq::ML_ALPHA];
    let mut hof = [0u32; seq::OF_ALPHA];
    let mut hal = [0u32; 16];
    for s in seqs {
        let cmd = seq::cmd_sym(s.ll, s.ml) as u8;
        hcmd[cmd as usize] += 1;
        // an escape's ll code and extra bits, or the class's raw bits
        let (llc, lle, llv) = if s.ll >= seq::LL_ESC_MIN {
            let (c, e, v) = seq::ll_code(s.ll);
            hll[c as usize] += 1;
            (c, e, v)
        } else {
            let (b, e) = seq::LL_CLASS[seq::ll_class(s.ll) as usize];
            (0, e, s.ll - b)
        };
        let (mlc, mle, mlv) = if s.ml >= seq::ML_ESC_MIN {
            let (c, e, v) = seq::ml_code(s.ml);
            hml[c as usize] += 1;
            (c, e, v)
        } else {
            let (b, e) = seq::ML_CLASS[seq::ml_class(s.ml) as usize];
            (0, e, s.ml - b)
        };
        let d = s.dist;
        let (ofc, ofe, ofv) = if d == reps[0] {
            (0, 0, 0)
        } else if d == reps[1] {
            reps[1] = reps[0];
            reps[0] = d;
            (1, 0, 0)
        } else if d == reps[2] {
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = d;
            (2, 0, 0)
        } else {
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = d;
            seq::of_code_dist(d)
        };
        hof[ofc as usize] += 1;
        if ofe as u32 >= seq::ALIGN_BITS {
            hal[(ofv & 15) as usize] += 1;
        }
        codes.push(Codes { cmd, llc: llc as u8, mlc: mlc as u8, ofc: ofc as u8, lle: lle as u8, mle: mle as u8, ofe: ofe as u8, llv, mlv, ofv });
    }
    let tcmd = write_table(&mut out, &hcmd, &mut tabs.prev[T_CMD], SEQ_MAX_BITS);
    let tll = write_table(&mut out, &hll, &mut tabs.prev[T_LL], SEQ_MAX_BITS);
    let tml = write_table(&mut out, &hml, &mut tabs.prev[T_ML], SEQ_MAX_BITS);
    let tof = write_table(&mut out, &hof, &mut tabs.prev[T_OF], SEQ_MAX_BITS);
    // the aligned low-bits code costs a second table lookup per offset on
    // decode; use it only when it saves a meaningful amount
    let n_al: u64 = hal.iter().map(|&c| c as u64).sum();
    if n_al > 0 {
        let lens = huff::build_lengths(&hal, huff::MAX_BITS);
        let coded: u64 = hal.iter().zip(&lens).map(|(&c, &l)| c as u64 * l as u64).sum();
        let gain = (n_al * 4).saturating_sub(coded + 64);
        if gain * 1000 < (be - bs) as u64 * 8 * align_min() {
            hal.iter_mut().for_each(|c| *c = 0);
        }
    }
    let use_al = hal.iter().any(|&c| c > 0);
    let tal = write_table(&mut out, &hal, &mut tabs.prev[T_AL], SEQ_MAX_BITS);
    // Each stream gets at most 11 + 5 + 11 + 15 (A: command, ml class
    // bits, ll escape), 11 + 17 + 11 (B) or 11 + 30 (C) bits per sequence,
    // so after a flush (< 8 bits left) one sequence always fits and every
    // stream flushes once per sequence without a branch on the bit count.
    // The aligned low offset bits go to B, not C, so the decoder's two
    // offset table reads do not wait on each other.
    // Worst case per sequence: 41 bits in C (11-bit code and 30 extra
    // bits when aligned bits are off), 42 in A, 39 in B, so 6 bytes each
    // plus one 8-byte store of slack.
    let cap = seqs.len() * 6 + 16;
    if scratch.sbuf.len() < 3 * cap {
        scratch.sbuf.resize(3 * cap, 0);
    }
    let base = scratch.sbuf.as_mut_ptr();
    // SAFETY: the three regions [0, cap), [cap, 2cap), [2cap, 3cap) lie
    // inside sbuf, and each flush below stores 8 bytes at a position at most
    // 6 bytes per sequence written so far, so it stays inside its region
    let (mut wa, mut wb, mut wc) = unsafe {
        (RawBits { p: base, pos: 0, acc: 0, n: 0 }, RawBits { p: base.add(cap), pos: 0, acc: 0, n: 0 }, RawBits { p: base.add(2 * cap), pos: 0, acc: 0, n: 0 })
    };
    let (pcmd, pll, pml, pof, pal) = (&tcmd.packed[..], &tll.packed[..], &tml.packed[..], &tof.packed[..], &tal.packed[..]);
    for (c, s) in codes.iter().zip(seqs) {
        // stream A: command, the ll and ml classes' raw bits, then an ll
        // escape; an ml escape goes to stream B
        wa.code(pcmd[c.cmd as usize]);
        let (lesc, mesc) = (s.ll >= seq::LL_ESC_MIN, s.ml >= seq::ML_ESC_MIN);
        if !lesc {
            wa.add(c.llv as u64, c.lle as u32);
        }
        if !mesc {
            wa.add(c.mlv as u64, c.mle as u32);
        }
        if lesc {
            wa.code(pll[c.llc as usize]);
            wa.add(c.llv as u64, c.lle as u32);
        }
        if mesc {
            wb.code(pml[c.mlc as usize]);
            wb.add(c.mlv as u64, c.mle as u32);
        }
        wc.code(pof[c.ofc as usize]);
        if use_al && c.ofe as u32 >= seq::ALIGN_BITS {
            wc.add((c.ofv >> 4) as u64, c.ofe as u32 - 4);
            wb.code(pal[(c.ofv & 15) as usize]);
        } else {
            wc.add(c.ofv as u64, c.ofe as u32);
        }
        // SAFETY: see above
        unsafe {
            wa.flush();
            wb.flush();
            wc.flush();
        }
    }
    // SAFETY: see above
    let (la, lb, lc) = unsafe { (wa.finish(), wb.finish(), wc.finish()) };
    let sb = &scratch.sbuf;
    let (a, b, c) = (&sb[..la], &sb[cap..cap + lb], &sb[2 * cap..2 * cap + lc]);
    write_varint(&mut out, a.len() as u64);
    write_varint(&mut out, b.len() as u64);
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.extend_from_slice(c);
    Some(out)
}

/// Estimated Huffman-coded size in bits (Shannon bound from the histogram;
/// Huffman lands within about 1% of it on literal data).
fn lit_cost(h: &[u32], len: usize) -> u64 {
    if len < 32 {
        return len as u64 * 8;
    }
    let n = len as f64;
    let mut bits = 0f64;
    for &c in h.iter() {
        if c > 0 {
            bits += c as f64 * (n / c as f64).log2();
        }
    }
    bits as u64
}

/// Byte histogram with four interleaved tables to avoid store stalls.
fn byte_hist(b: &[u8]) -> Vec<u32> {
    let mut t = [[0u32; 256]; 4];
    let mut c = b.chunks_exact(4);
    for q in &mut c {
        t[0][q[0] as usize] += 1;
        t[1][q[1] as usize] += 1;
        t[2][q[2] as usize] += 1;
        t[3][q[3] as usize] += 1;
    }
    for &x in c.remainder() {
        t[0][x as usize] += 1;
    }
    (0..256).map(|i| t[0][i] + t[1][i] + t[2][i] + t[3][i]).collect()
}

fn encode_literals(out: &mut Vec<u8>, lits: &[u8], h: &[u32], huff_mode: u8, prev: &mut Option<Vec<u8>>, buf: &mut Vec<u8>) {
    let n = lits.len();
    let raw = |out: &mut Vec<u8>| {
        out.push(0);
        write_varint(out, n as u64);
        out.extend_from_slice(lits);
    };
    if n < 32 {
        if huff_mode == 3 {
            // sub-literals must be Huffman coded (mode 3); tiny runs never choose it
            unreachable!();
        }
        return raw(out);
    }
    let used = h.iter().filter(|&&c| c > 0).count();
    if used == 1 && huff_mode == 2 {
        out.push(1);
        write_varint(out, n as u64);
        out.push(lits[0]);
        return;
    }
    let (lens, rep) = choose(h, prev, huff::MAX_BITS);
    let bits: u64 = h.iter().zip(&lens).map(|(&c, &l)| c as u64 * l as u64).sum();
    let est = bits / 8 + 20 + if rep { 0 } else { used as u64 / 2 };
    if huff_mode == 2 && est >= n as u64 - n as u64 / 64 {
        return raw(out);
    }
    let mut sec = Vec::with_capacity(bits as usize / 8 + 300);
    huff::encode_literals_4(&mut sec, lits, &lens, !rep, buf);
    if !rep {
        *prev = Some(lens.clone());
    }
    out.push(if rep { huff_mode + 2 } else { huff_mode });
    write_varint(out, n as u64);
    write_varint(out, sec.len() as u64);
    out.extend_from_slice(&sec);
}

// ---------------------------------------------------------------- parsing

#[inline(always)]
fn read32(d: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(d[p..p + 4].try_into().unwrap())
}
#[inline(always)]
fn read64(d: &[u8], p: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[p..p + 8]);
    u64::from_le_bytes(b)
}

/// Length of the common prefix of `d[a..]` and `d[b..]`, `b > a`, capped at `limit - b`.
#[inline(always)]
pub fn count(d: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let mut n = 0;
    let max = limit.saturating_sub(b);
    // every read below ends at or before b + max = limit (or below it for
    // a < b), so this one check covers them all
    assert!(limit <= d.len() && a < b);
    while n + 8 <= max {
        // SAFETY: a + n + 8 < b + n + 8 <= b + max <= limit <= d.len()
        let x = unsafe {
            core::ptr::read_unaligned(d.as_ptr().add(a + n) as *const u64) ^ core::ptr::read_unaligned(d.as_ptr().add(b + n) as *const u64)
        }
        .to_le();
        if x != 0 {
            return n + (x.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    while n < max && d[a + n] == d[b + n] {
        n += 1;
    }
    n
}

#[inline(always)]
fn hash(v: u64, bits: u32, mls: u32) -> usize {
    let v = if mls >= 8 { v } else { v << (64 - 8 * mls) };
    (v.wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - bits)) as usize
}

/// Bit i set where `tags[i] == tag` (tags.len() is 16, 32 or 64).
#[inline(always)]
fn tag_mask(tags: &[u8], tag: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        let t = _mm_set1_epi8(tag as i8);
        let mut m = 0u64;
        let mut i = 0;
        while i < tags.len() {
            let v = _mm_loadu_si128(tags.as_ptr().add(i) as *const __m128i);
            m |= ((_mm_movemask_epi8(_mm_cmpeq_epi8(v, t)) as u32 as u64) & 0xffff) << i;
            i += 16;
        }
        m
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut m = 0u64;
        for (i, &x) in tags.iter().enumerate() {
            m |= ((x == tag) as u64) << i;
        }
        m
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Strategy {
    Fast,
    Lazy,
    Opt,
}

pub struct Parser<'a> {
    d: &'a [u8],
    strat: Strategy,
    hash_bits: u32,
    mls: u32,
    depth: usize,
    lazy: u32,
    window: usize,
    head: Vec<u32>,
    chain: Vec<u32>,
    chain_mask: usize,
    next_insert: usize,
    row_log: u32,
    tags: Vec<u8>,
    rheads: Vec<u32>,
    pub opt: Option<crate::opt::OptState<'a>>,
}

impl<'a> Parser<'a> {
    pub fn new(d: &'a [u8], p: Params) -> Parser<'a> {
        let window = (1usize << p.window_log) - 64;
        let (strat, hash_bits, mls, depth, lazy) = match p.level {
            1 => (Strategy::Fast, 14, 7, 0, 0),
            2 => (Strategy::Fast, 16, 6, 0, 0),
            3 => (Strategy::Lazy, 17, 5, 4, 1),
            4 => (Strategy::Lazy, 18, 5, 8, 1),
            5 => (Strategy::Lazy, 18, 5, 16, 2),
            6 => (Strategy::Lazy, 19, 5, 32, 2),
            7 => (Strategy::Lazy, 19, 5, 48, 2),
            8 => (Strategy::Lazy, 20, 5, 64, 2),
            9 => (Strategy::Lazy, 21, 5, 64, 2),
            10..=12 => (Strategy::Lazy, 22, 5, 64, 2),
            _ => (Strategy::Opt, 20, 4, 0, 0),
        };
        // Levels 3-7 use a row-hash match finder (zstd-style tag rows): each
        // hash row keeps the last 2^row_log positions plus an 8-bit tag, and
        // a SIMD tag compare skips almost every wrong candidate.
        let row_log: u32 = match p.level { 3 | 4 => 4, 5 | 6 => 5, 7..=12 => 6, _ => 0 };
        let rows = row_log > 0;
        let chain_log = if strat == Strategy::Lazy && !rows { (p.window_log as u32).min(hash_bits + 2) } else { 0 };
        let opt = if strat == Strategy::Opt { Some(crate::opt::OptState::new(d, p)) } else { None };
        Parser {
            d,
            strat,
            hash_bits,
            mls,
            depth,
            lazy,
            window,
            head: if strat == Strategy::Opt { Vec::new() } else { vec![u32::MAX; 1 << hash_bits] },
            chain: if strat == Strategy::Lazy && !rows { vec![u32::MAX; 1 << chain_log] } else { Vec::new() },
            chain_mask: if rows { usize::MAX >> 1 } else { (1 << chain_log) - 1 },
            next_insert: 0,
            row_log,
            tags: if rows { vec![0u8; 1 << hash_bits] } else { Vec::new() },
            rheads: if rows { vec![0u32; 1 << (hash_bits - row_log)] } else { Vec::new() },
            opt,
        }
    }

    pub fn skip(&mut self, _bs: usize, be: usize) {
        if let Some(o) = self.opt.as_mut() {
            o.skip_to(be);
        }
        self.next_insert = self.next_insert.max(be.saturating_sub(8));
    }

    pub fn parse(&mut self, bs: usize, be: usize, reps: &[u32; 3], seqs: &mut Vec<Seq>) {
        match self.strat {
            Strategy::Fast => self.parse_fast(bs, be, reps, seqs),
            Strategy::Lazy => self.parse_lazy(bs, be, reps, seqs),
            Strategy::Opt => self.opt.as_mut().unwrap().parse(bs, be, reps, seqs),
        }
    }

    fn parse_fast(&mut self, bs: usize, be: usize, reps_in: &[u32; 3], seqs: &mut Vec<Seq>) {
        let d = self.d;
        // every position examined is below ilimit, so 8 bytes can be read there
        let ilimit = be.saturating_sub(4).min(d.len().saturating_sub(8));
        if ilimit < bs + 8 {
            return;
        }
        let mut rep0 = reps_in[0] as usize;
        let mut rep1 = reps_in[1] as usize;
        let mut anchor = bs;
        let (hb, mls) = (self.hash_bits, self.mls);
        let window = self.window;
        let head = &mut self.head[..];
        // Every position read below is < ilimit + 8 <= d.len() (ilimit is
        // at most d.len() - 8, candidates and rep sources lie below the
        // current position), and every hash is < 2^hb <= head.len(); the
        // asserts make that hold for the unchecked accesses (each SAFETY
        // note on an `unsafe` below refers to this).
        assert!(ilimit + 8 <= d.len() && head.len() >= 1usize << hb && hb <= 32);
        #[inline(always)]
        unsafe fn r32(d: &[u8], p: usize) -> u32 {
            debug_assert!(p + 4 <= d.len());
            // SAFETY: the caller keeps p + 4 <= d.len()
            unsafe { core::ptr::read_unaligned(d.as_ptr().add(p) as *const u32) }.to_le()
        }
        #[inline(always)]
        unsafe fn r64(d: &[u8], p: usize) -> u64 {
            debug_assert!(p + 8 <= d.len());
            // SAFETY: the caller keeps p + 8 <= d.len()
            unsafe { core::ptr::read_unaligned(d.as_ptr().add(p) as *const u64) }.to_le()
        }
        let hp = |p: usize| hash(unsafe { r64(d, p) }, hb, mls);
        // A candidate at c is usable for position p when 1 <= p - c <= window
        // (empty slots hold u32::MAX, which fails this).
        let ok = |p: usize, c: usize| p.wrapping_sub(c).wrapping_sub(1) < window;
        // The search pipeline follows zstd's fast strategy: positions ip0 and
        // ip1 are next to each other, ip2 and ip3 lie `step` further on. The
        // table slot for ip1 is read one position early and the hash of ip2
        // computed two positions early, so the table misses overlap with the
        // match checks; repeat offsets are tried at ip2. `step` grows by one
        // every 128 bytes without a match.
        const STEP_INCR: usize = 128;
        let mut ip0 = bs + (bs == 0) as usize;
        'start: loop {
            let mut step = 2usize;
            let mut next_step = ip0 + STEP_INCR;
            let mut ip1 = ip0 + 1;
            let mut ip2 = ip0 + step;
            let mut ip3 = ip2 + 1;
            if ip3 >= ilimit {
                break;
            }
            let mut h0 = hp(ip0);
            let mut h1 = hp(ip1);
            // SAFETY: h0 < 2^hb <= head.len()
            let mut idx = unsafe { *head.get_unchecked(h0) } as usize;
            // (match start, source position)
            let (mut ms, mut src);
            'search: loop {
                // a repeat match at ip2
                let rv = if rep0 <= ip2 { unsafe { r32(d, ip2 - rep0) } } else { !unsafe { r32(d, ip2) } };
                // SAFETY: h0 < 2^hb
                unsafe { *head.get_unchecked_mut(h0) = ip0 as u32 };
                if unsafe { r32(d, ip2) } == rv {
                    // SAFETY: h1 < 2^hb
                    unsafe { *head.get_unchecked_mut(h1) = ip1 as u32 };
                    ms = ip2;
                    src = ip2 - rep0;
                    if ms > anchor && src > 0 && d[ms - 1] == d[src - 1] {
                        ms -= 1;
                        src -= 1;
                    }
                    break 'search;
                }
                if ok(ip0, idx) && unsafe { r32(d, idx) } == unsafe { r32(d, ip0) } {
                    // SAFETY: h1 < 2^hb
                    unsafe { *head.get_unchecked_mut(h1) = ip1 as u32 };
                    ms = ip0;
                    src = idx;
                    break 'search;
                }
                // SAFETY: h1 < 2^hb
                idx = unsafe { *head.get_unchecked(h1) } as usize;
                h0 = h1;
                h1 = hp(ip2);
                ip0 = ip1;
                ip1 = ip2;
                ip2 = ip3;
                // second, unrolled position
                // SAFETY: h0 < 2^hb
                unsafe { *head.get_unchecked_mut(h0) = ip0 as u32 };
                if ok(ip0, idx) && unsafe { r32(d, idx) } == unsafe { r32(d, ip0) } {
                    // SAFETY: h1 < 2^hb
                    unsafe { *head.get_unchecked_mut(h1) = ip1 as u32 };
                    ms = ip0;
                    src = idx;
                    break 'search;
                }
                // SAFETY: h1 < 2^hb
                idx = unsafe { *head.get_unchecked(h1) } as usize;
                h0 = h1;
                h1 = hp(ip2);
                ip0 = ip1;
                ip1 = ip2;
                ip2 = ip0 + step;
                ip3 = ip1 + step;
                if ip2 >= next_step {
                    step += 1;
                    next_step += STEP_INCR;
                }
                if ip3 >= ilimit {
                    break 'start;
                }
            }
            let dist = ms - src;
            let mut l = 4 + count(d, src + 4, ms + 4, be);
            while ms > anchor && src > 0 && d[ms - 1] == d[src - 1] {
                ms -= 1;
                src -= 1;
                l += 1;
            }
            if dist != rep0 {
                rep1 = rep0;
                rep0 = dist;
            }
            let cur = ms;
            seqs.push(Seq { ll: (ms - anchor) as u32, ml: l as u32, dist: dist as u32 });
            let mut ip = ms + l;
            anchor = ip;
            if ip < ilimit {
                head[hp(cur + 2)] = (cur + 2) as u32;
                head[hp(ip - 2)] = (ip - 2) as u32;
                while ip < ilimit && rep1 <= ip && unsafe { r32(d, ip) } == unsafe { r32(d, ip - rep1) } {
                    let rl = 4 + count(d, ip + 4 - rep1, ip + 4, be);
                    core::mem::swap(&mut rep0, &mut rep1);
                    head[hp(ip)] = ip as u32;
                    seqs.push(Seq { ll: 0, ml: rl as u32, dist: rep0 as u32 });
                    ip += rl;
                    anchor = ip;
                }
            }
            ip0 = ip;
        }
    }

    #[inline(always)]
    fn insert_upto(&mut self, target: usize) {
        let d = self.d;
        let (hb, mls) = (self.hash_bits, self.mls);
        let lim = d.len().saturating_sub(8);
        let mut p = self.next_insert;
        if self.row_log > 0 {
            let rl = self.row_log;
            let rmask = (1usize << rl) - 1;
            while p < target && p < lim {
                #[cfg(target_arch = "x86_64")]
                if p + 16 < lim {
                    let hf = hash(read64(d, p + 16), hb + 8, mls) >> (8 + rl);
                    unsafe {
                        use core::arch::x86_64::*;
                        _mm_prefetch(self.head.as_ptr().add(hf << rl) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(self.tags.as_ptr().add(hf << rl) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(self.rheads.as_ptr().add(hf) as *const i8, _MM_HINT_T0);
                    }
                }
                let h = hash(read64(d, p), hb + 8, mls);
                let row = h >> (8 + rl);
                let w = self.rheads[row] as usize;
                let slot = (row << rl) | (w & rmask);
                self.head[slot] = p as u32;
                self.tags[slot] = h as u8;
                self.rheads[row] = (w + 1) as u32;
                p += 1;
            }
        } else {
        while p < target && p < lim {
            let h = hash(read64(d, p), hb, mls);
            self.chain[p & self.chain_mask] = self.head[h];
            self.head[h] = p as u32;
            p += 1;
        }
        }
        if p > self.next_insert {
            self.next_insert = p;
        }
    }

    /// Best match at `ip` from the hash chain: (len, dist), len 0 if none.
    #[inline(always)]
    fn find(&mut self, ip: usize, be: usize) -> (usize, usize) {
        if self.row_log > 0 {
            return self.find_row(ip, be);
        }
        self.insert_upto(ip);
        let d = self.d;
        let h = hash(read64(d, ip), self.hash_bits, self.mls);
        let mut cand = self.head[h] as usize;
        let mut best = (0usize, 0usize);
        let lowest = ip.saturating_sub(self.window.min(self.chain_mask));
        let mut n = self.depth;
        while cand != u32::MAX as usize && cand >= lowest && cand < ip && n > 0 {
            n -= 1;
            let bl = best.0;
            if ip + bl < be && d[cand + bl] == d[ip + bl] {
                let l = count(d, cand, ip, be);
                if l > bl {
                    best = (l, ip - cand);
                    if ip + l >= be {
                        break;
                    }
                }
            }
            cand = self.chain[cand & self.chain_mask] as usize;
        }
        if best.0 < self.mls.min(4) as usize {
            (0, 0)
        } else {
            best
        }
    }

    #[inline(always)]
    fn find_row(&mut self, ip: usize, be: usize) -> (usize, usize) {
        self.insert_upto(ip);
        let d = self.d;
        let rl = self.row_log;
        let r = 1usize << rl;
        let h = hash(read64(d, ip), self.hash_bits + 8, self.mls);
        let row = h >> (8 + rl);
        let tag = h as u8;
        let base = row << rl;
        let m = tag_mask(&self.tags[base..base + r], tag);
        // rotate so the newest slot is the top bit
        let s = (self.rheads[row] as usize) & (r - 1);
        let full = if r == 64 { u64::MAX } else { (1u64 << r) - 1 };
        let mut m = if s == 0 { m } else { ((m >> s) | (m << (r - s))) & full };
        let lowest = ip.saturating_sub(self.window);
        let mut best = (0usize, 0usize);
        let mut n = self.depth;
        assert!(be <= d.len());
        while m != 0 && n > 0 {
            let j = 63 - m.leading_zeros() as usize;
            m &= !(1u64 << j);
            let slot = base + ((j + s) & (r - 1));
            let cand = self.head[slot] as usize;
            if cand >= ip || cand < lowest {
                continue;
            }
            n -= 1;
            let bl = best.0;
            // SAFETY: cand < ip and ip + bl < be <= d.len()
            if ip + bl < be && unsafe { *d.get_unchecked(cand + bl) == *d.get_unchecked(ip + bl) } {
                let l = count(d, cand, ip, be);
                if l > bl {
                    best = (l, ip - cand);
                    if ip + l >= be {
                        break;
                    }
                }
            }
        }
        if best.0 < self.mls.min(4) as usize {
            (0, 0)
        } else {
            best
        }
    }

    fn parse_lazy(&mut self, bs: usize, be: usize, reps_in: &[u32; 3], seqs: &mut Vec<Seq>) {
        let d = self.d;
        let ilimit = be.saturating_sub(4).min(d.len().saturating_sub(8));
        if ilimit < bs + 8 {
            return;
        }
        let mut rep0 = reps_in[0] as usize;
        let mut rep1 = reps_in[1] as usize;
        let mut anchor = bs;
        let mut ip = bs + (bs == 0) as usize;
        #[inline(always)]
        fn gain(ml: usize, dist: usize) -> isize {
            (ml as isize) * 4 - (usize::BITS - dist.leading_zeros()) as isize
        }
        while ip < ilimit {
            // rep0 at ip+1
            let mut best_ml = 0usize;
            let mut best_dist = 0usize;
            let mut start = ip;
            if rep0 <= ip + 1 && read32(d, ip + 1) == read32(d, ip + 1 - rep0) {
                best_ml = 4 + count(d, ip + 1 + 4 - rep0, ip + 1 + 4, be);
                best_dist = rep0;
                start = ip + 1;
            }
            let (ml, dist) = self.find(ip, be);
            if ml > best_ml || (start != ip && ml == best_ml && ml > 0 && gain(ml, dist) > gain(best_ml, 1) + 1) {
                if best_ml == 0 || gain(ml, dist) > gain(best_ml, 1) + 4 {
                    best_ml = ml;
                    best_dist = dist;
                    start = ip;
                }
            }
            if best_ml < 4 {
                ip += 1 + ((ip - anchor) >> 8);
                continue;
            }
            // lazy evaluation
            let mut depth = 0;
            while depth < self.lazy && start + 1 < ilimit {
                let p = start + 1;
                let mut improved = false;
                let cur_gain = gain(best_ml, if best_dist == rep0 { 1 } else { best_dist }) + 4;
                if rep0 <= p && read32(d, p) == read32(d, p - rep0) {
                    let l = 4 + count(d, p + 4 - rep0, p + 4, be);
                    if gain(l, 1) > cur_gain {
                        best_ml = l;
                        best_dist = rep0;
                        start = p;
                        improved = true;
                    }
                }
                let (l, dd) = self.find(p, be);
                if l >= 4 && gain(l, dd) > gain(best_ml, if best_dist == rep0 { 1 } else { best_dist }) + 4 + (!improved) as isize * 0 {
                    best_ml = l;
                    best_dist = dd;
                    start = p;
                    improved = true;
                }
                if !improved {
                    break;
                }
                depth += 1;
            }
            // catch up
            if best_dist != rep0 || start != ip + 1 {
                while start > anchor && start > best_dist && d[start - 1] == d[start - 1 - best_dist] {
                    start -= 1;
                    best_ml += 1;
                }
            }
            seqs.push(Seq { ll: (start - anchor) as u32, ml: best_ml as u32, dist: best_dist as u32 });
            if best_dist != rep0 {
                rep1 = rep0;
                rep0 = best_dist;
            }
            ip = start + best_ml;
            anchor = ip;
            while ip < ilimit && rep1 <= ip && read32(d, ip) == read32(d, ip - rep1) {
                let ml = 4 + count(d, ip + 4 - rep1, ip + 4, be);
                core::mem::swap(&mut rep0, &mut rep1);
                seqs.push(Seq { ll: 0, ml: ml as u32, dist: rep0 as u32 });
                ip += ml;
                anchor = ip;
            }
        }
    }
}

/// Parses `data` at `level` and returns each block's (start, end, sequences).
/// For analysis tools; the result is what `compress` would entropy-code.
pub fn parse_blocks(data: &[u8], level: i32) -> Vec<(usize, usize, Vec<Seq>)> {
    let p = Params::for_level(level, data.len());
    let mut parser = Parser::new(data, p);
    let mut reps: [u32; 3] = [1, 4, 8];
    let mut tabs = Tabs::default();
    let mut scratch = Scratch::default();
    let mut out = Vec::new();
    let mut bs = 0;
    while bs < data.len() {
        let be = (bs + BLOCK_MAX).min(data.len());
        let mut seqs = Vec::new();
        parser.parse(bs, be, &reps, &mut seqs);
        let _ = encode_block(data, bs, be, &seqs, &mut reps, &mut tabs, &mut scratch);
        out.push((bs, be, seqs));
        bs = be;
    }
    out
}
