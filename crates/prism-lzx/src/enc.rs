//! Encoder: match finders, parsers and the block entropy coder.

use crate::huff::{self, EncTable};
use crate::seq;
use crate::{write_varint, BLOCK_CHUNK, BLOCK_MAX, MAGIC};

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
            3..=6 => 21,
            7..=8 | 10..=12 => 22,
            // level 9 looks back 8 MiB: 0.9% smaller on silesia.tar for
            // about a tenth of its speed
            9 => 23,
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
    if data.is_empty() {
        write_varint(&mut out, 4); // empty raw last block
        return out;
    }
    encode_body(data, p, 0, &mut out);
    out
}

/// Bytes sent raw at the end of every segment but the last (at least the
/// decoder's SLACK, so its wild copies stay inside the segment).
const SEG_TAIL: usize = 64;

/// Compresses `data` at `level` as a segmented frame on up to `threads`
/// threads, with a segment size picked for the level (see `seg_log_for`).
/// Inputs of one segment or less give the same frame as `compress`.
pub fn compress_mt(data: &[u8], level: i32, threads: usize) -> Vec<u8> {
    let p = Params::for_level(level, data.len());
    compress_segmented(data, p, seg_log_for(p), threads)
}

/// Segment size for `compress_mt`: large enough that cutting matches at
/// segment starts costs little, small enough to give the threads work.
pub fn seg_log_for(p: Params) -> u32 {
    (p.window_log as u32 + 2).clamp(crate::SEG_LOG_MIN, 24)
}

/// Compresses `data` as a segmented frame with segments of `1 << seg_log`
/// bytes, encoding them on up to `threads` threads.
pub fn compress_segmented(data: &[u8], p: Params, seg_log: u32, threads: usize) -> Vec<u8> {
    let seg_log = seg_log.clamp(crate::SEG_LOG_MIN, crate::SEG_LOG_MAX);
    let seg = 1usize << seg_log;
    if data.len() <= seg {
        return compress_with(data, p);
    }
    // no match can cross a segment start, so no window beyond a segment
    let p = Params { window_log: p.window_log.min(seg_log as u8), ..p };
    let nseg = data.len().div_ceil(seg);
    let bodies: Vec<std::sync::Mutex<Vec<u8>>> = (0..nseg).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    let run = |k: usize| {
        let s = &data[k * seg..((k + 1) * seg).min(data.len())];
        let tail = if k + 1 < nseg { SEG_TAIL } else { 0 };
        let mut b = Vec::with_capacity(s.len() / 2 + 64);
        encode_body(s, p, tail, &mut b);
        *bodies[k].lock().unwrap() = b;
    };
    let threads = threads.clamp(1, nseg);
    if threads == 1 {
        (0..nseg).for_each(run);
    } else {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let next = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nseg {
                        break;
                    }
                    run(k);
                });
            }
        });
    }
    let bodies: Vec<Vec<u8>> = bodies.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut out = Vec::with_capacity(bodies.iter().map(|b| b.len() + 5).sum::<usize>() + 32);
    out.extend_from_slice(&MAGIC);
    out.push(p.window_log);
    out.push(crate::FLAG_SEGMENTED);
    write_varint(&mut out, data.len() as u64);
    out.push(seg_log as u8);
    for b in &bodies {
        write_varint(&mut out, b.len() as u64);
    }
    for b in &bodies {
        out.extend_from_slice(b);
    }
    out
}

/// Appends the blocks for non-empty `data` to `out`, the last one flagged.
/// With `tail` > 0 the final `tail` bytes go out as a raw block of their
/// own (the end of a segment; see `compress_segmented`).
fn encode_body(data: &[u8], p: Params, tail: usize, out: &mut Vec<u8>) {
    debug_assert!(!data.is_empty() && data.len() > tail);
    let mut parser = crate::enc::Parser::new(data, p);
    let mut reps: [u32; 3] = [1, 4, 8];
    let mut tabs = Tabs { ctx: p.level >= ctx_min_level(), ..Tabs::default() };
    let mut scratch = Scratch::default();
    let mut bs = 0usize;
    let stop = data.len() - tail;
    // The block coded so far but not yet written: it may still take in the
    // next chunk. `st0` is the coder state before it, `reps`/`tabs` after.
    struct Pend {
        bs: usize,
        be: usize,
        seqs: Vec<Seq>,
        body: Vec<u8>,
        reps0: [u32; 3],
        tabs0: Tabs,
    }
    let mut pend: Option<Pend> = None;
    let emit = |out: &mut Vec<u8>, pd: Pend| {
        let last = pd.be == data.len();
        write_varint(out, ((pd.body.len() as u64) << 3) | ((last as u64) << 2) | 2);
        out.extend_from_slice(&pd.body);
    };
    while bs < stop {
        let be = (bs + BLOCK_CHUNK).min(stop);
        let last = be == data.len();
        let block = &data[bs..be];
        // RLE block?
        if block.iter().all(|&b| b == block[0]) {
            if let Some(pd) = pend.take() {
                emit(out, pd);
            }
            write_varint(out, ((block.len() as u64) << 3) | ((last as u64) << 2) | 1);
            out.push(block[0]);
            parser.skip(bs, be);
            bs = be;
            continue;
        }
        let mut seqs: Vec<Seq> = Vec::new();
        parser.parse(bs, be, &reps, &mut seqs);
        let saved = reps;
        let saved_tabs = tabs.clone();
        let body = encode_block(data, bs, be, &seqs, &mut reps, &mut tabs, &mut scratch);
        let body = match body {
            Some(b) if b.len() < block.len() => b,
            _ => {
                reps = saved;
                tabs = saved_tabs;
                if let Some(pd) = pend.take() {
                    emit(out, pd);
                }
                write_varint(out, ((block.len() as u64) << 3) | ((last as u64) << 2));
                out.extend_from_slice(block);
                bs = be;
                continue;
            }
        };
        // Only chunks that code to under a sixth of their size are tried
        // together: there the table headers are a large share, and coding
        // everything twice would slow the fast levels for nothing.
        let dense = |b: usize, n: usize| b * 6 < n;
        if let Some(pd) = pend.as_mut().filter(|pd| be - pd.bs <= BLOCK_MAX && dense(body.len(), be - bs) && dense(pd.body.len(), pd.be - pd.bs)) {
            // one block for both: the pending block's trailing literals join
            // the chunk's first sequence
            let used: usize = pd.seqs.iter().map(|s| (s.ll + s.ml) as usize).sum();
            let trail = (pd.be - pd.bs - used) as u32;
            let mut ms = pd.seqs.clone();
            let mut first = true;
            for s in &seqs {
                let mut s = *s;
                if first {
                    s.ll += trail;
                    first = false;
                }
                ms.push(s);
            }
            let (mut r2, mut t2) = (pd.reps0, pd.tabs0.clone());
            if let Some(mb) = encode_block(data, pd.bs, be, &ms, &mut r2, &mut t2, &mut scratch) {
                let hdr = |n: usize| { let mut v = Vec::new(); write_varint(&mut v, (n as u64) << 3); v.len() };
                if mb.len() + hdr(mb.len()) < pd.body.len() + hdr(pd.body.len()) + body.len() + hdr(body.len()) && mb.len() < be - pd.bs {
                    pd.be = be;
                    pd.seqs = ms;
                    pd.body = mb;
                    reps = r2;
                    tabs = t2;
                    bs = be;
                    continue;
                }
            }
        }
        if let Some(pd) = pend.take() {
            emit(out, pd);
        }
        pend = Some(Pend { bs, be, seqs, body, reps0: saved, tabs0: saved_tabs });
        bs = be;
    }
    if let Some(pd) = pend.take() {
        emit(out, pd);
    }
    if tail > 0 {
        write_varint(out, ((tail as u64) << 3) | 4);
        out.extend_from_slice(&data[stop..]);
    }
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
    /// try context-picked command and offset tables (higher levels)
    pub ctx: bool,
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

/// Header bytes for fresh lengths `lens`: in full (mode 0), or as deltas
/// from `prev` (mode 4) when that is shorter.
fn fresh_header(lens: &[u8], prev: &Option<Vec<u8>>) -> (u8, Vec<u8>) {
    let mut full = Vec::new();
    huff::write_lengths(&mut full, lens);
    if let Some(p) = prev {
        if p.len() == lens.len() {
            let dl: Vec<u8> = lens.iter().zip(p).map(|(&a, &b)| (a + 12 - b) % 12).collect();
            let mut dh = Vec::new();
            huff::write_lengths(&mut dh, &dl);
            if dh.len() < full.len() {
                return (4, dh);
            }
        }
    }
    (0, full)
}


/// Picks fresh lengths or the previous table, whichever codes `h` in fewer
/// bits counting the table header. Returns (lengths, repeat).
fn choose(h: &[u32], prev: &Option<Vec<u8>>, maxb: u32) -> (Vec<u8>, bool) {
    let lens = huff::build_lengths(h, maxb);
    if let Some(p) = prev {
        if let Some(pb) = bits_with(h, p) {
            let (_, hdr) = fresh_header(&lens, prev);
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
            let (mode, hdr) = fresh_header(&lens, prev);
            out.push(mode);
            out.extend_from_slice(&hdr);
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
    /// sampled literal runs
    samp: Vec<u8>,
    /// coded literal streams
    lbuf: Vec<u8>,
    /// coded sequence streams A, B and C
    sbuf: Vec<u8>,
    codes: Vec<Codes>,
    /// (previous command, command) pairs
    ckeys: Vec<u32>,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch { lits: vec![0u8; BLOCK_CHUNK + 32], subs: vec![0u8; BLOCK_CHUNK + 32], samp: vec![0u8; BLOCK_CHUNK + 32], lbuf: Vec::new(), sbuf: Vec::new(), codes: Vec::new(), ckeys: Vec::new() }
    }
}

/// (class, extra bits, base) for every literal length below the escape.
const LL_TAB: [(u8, u8, u8); seq::LL_ESC_MIN as usize] = {
    let mut t = [(0u8, 0u8, 0u8); seq::LL_ESC_MIN as usize];
    let mut i = 0;
    while i < seq::LL_ESC_MIN as usize {
        let c = seq::ll_class(i as u32) as usize;
        t[i] = (c as u8, seq::LL_CLASS[c].1 as u8, seq::LL_CLASS[c].0 as u8);
        i += 1;
    }
    t
};

/// (class, extra bits, base) for every match length below the escape
/// (entries under MIN_MATCH are unused).
const ML_TAB: [(u8, u8, u8); seq::ML_ESC_MIN as usize] = {
    let mut t = [(0u8, 0u8, 0u8); seq::ML_ESC_MIN as usize];
    let mut i = seq::MIN_MATCH as usize;
    while i < seq::ML_ESC_MIN as usize {
        let c = seq::ml_class(i as u32) as usize;
        t[i] = (c as u8, seq::ML_CLASS[c].1 as u8, seq::ML_CLASS[c].0 as u8);
        i += 1;
    }
    t
};

/// One sequence's symbols, computed once for the histograms and then
/// written: its symbols (command, ll and ml escape codes, offset code)
/// and extra-bit counts (ll, ml, offset), one byte each from the low end
/// of `w`, then the three extra-bit values.
#[derive(Clone, Copy, Default)]
struct Codes {
    w: u64,
    llv: u32,
    mlv: u32,
    ofv: u32,
}

impl Codes {
    #[inline(always)]
    fn byte(&self, i: u32) -> u32 {
        (self.w >> (8 * i)) as u8 as u32
    }
    #[inline(always)]
    fn cmd(&self) -> u32 {
        self.byte(0)
    }
    #[inline(always)]
    fn llc(&self) -> u32 {
        self.byte(1)
    }
    #[inline(always)]
    fn mlc(&self) -> u32 {
        self.byte(2)
    }
    #[inline(always)]
    fn ofc(&self) -> u32 {
        self.byte(3)
    }
    #[inline(always)]
    fn lle(&self) -> u32 {
        self.byte(4)
    }
    #[inline(always)]
    fn mle(&self) -> u32 {
        self.byte(5)
    }
    #[inline(always)]
    fn ofe(&self) -> u32 {
        self.byte(6)
    }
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
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("lzcnt") {
            // SAFETY: the CPU supports the features enabled on this variant
            return unsafe { encode_block_bmi2(data, bs, be, seqs, reps, tabs, scratch) };
        }
    }
    encode_block_impl(data, bs, be, seqs, reps, tabs, scratch)
}

/// Same code compiled with BMI1/BMI2, whose variable shifts are one
/// instruction; the bit writers shift on every code.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn encode_block_bmi2(data: &[u8], bs: usize, be: usize, seqs: &[Seq], reps: &mut [u32; 3], tabs: &mut Tabs, scratch: &mut Scratch) -> Option<Vec<u8>> {
    encode_block_impl(data, bs, be, seqs, reps, tabs, scratch)
}

#[inline(always)]
fn encode_block_impl(data: &[u8], bs: usize, be: usize, seqs: &[Seq], reps: &mut [u32; 3], tabs: &mut Tabs, scratch: &mut Scratch) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((be - bs) / 2 + 64);
    write_varint(&mut out, (be - bs) as u64);
    // literals and sub-literals (byte minus the byte at rep0), gathered with
    // 16-byte wild copies into buffers that have 16 bytes of slack
    if scratch.lits.len() < be - bs + 32 {
        scratch.lits.resize(be - bs + 32, 0);
        scratch.subs.resize(be - bs + 32, 0);
    }
    let (lits, subs) = (&mut scratch.lits[..], &mut scratch.subs[..]);
    let mut nl = 0usize;
    let mut p = bs;
    let mut r = *reps;
    /// Appends literals data[a..b] to `lits` and, with SUB, their
    /// differences from the bytes r0 back to `subs`.
    #[inline(always)]
    fn push<const SUB: bool>(data: &[u8], lits: &mut [u8], subs: &mut [u8], nl: &mut usize, a: usize, b: usize, r0: usize) {
        let nl0 = *nl;
        let len = b - a;
        if !SUB && b + 32 <= data.len() && nl0 + len + 32 <= lits.len() {
            // Literals alone: 32 bytes copied whatever the length, so the
            // usual run of up to 32 takes no data-dependent branch.
            // SAFETY: reads end at most at a + len + 32 = b + 32 <=
            // data.len(); writes end at most at nl0 + len + 32 <= lits.len()
            unsafe {
                let (dp, lp) = (data.as_ptr().add(a), lits.as_mut_ptr().add(nl0));
                core::ptr::write_unaligned(lp as *mut [u8; 32], core::ptr::read_unaligned(dp as *const [u8; 32]));
                let mut k = 32;
                while k < len {
                    core::ptr::write_unaligned(lp.add(k) as *mut [u8; 16], core::ptr::read_unaligned(dp.add(k) as *const [u8; 16]));
                    k += 16;
                }
            }
            *nl += len;
            return;
        }
        if (!SUB || a >= r0) && b + 16 <= data.len() && nl0 + len + 16 <= lits.len().min(subs.len()) {
            // SAFETY: reads stay below data.len() (b + 16 bound) and at or
            // above 0 (a >= r0); writes stay below nl0 + len + 16 <= buffer len
            unsafe {
                let dp = data.as_ptr();
                let (lp, sp) = (lits.as_mut_ptr().add(nl0), subs.as_mut_ptr().add(nl0));
                let mut k = 0;
                while k < len {
                    let x = core::ptr::read_unaligned(dp.add(a + k) as *const [u8; 16]);
                    core::ptr::write_unaligned(lp.add(k) as *mut [u8; 16], x);
                    if SUB {
                        let m = core::ptr::read_unaligned(dp.add(a + k - r0) as *const [u8; 16]);
                        let mut o = [0u8; 16];
                        for i in 0..16 {
                            o[i] = x[i].wrapping_sub(m[i]);
                        }
                        core::ptr::write_unaligned(sp.add(k) as *mut [u8; 16], o);
                    }
                    k += 16;
                }
            }
        } else {
            for q in a..b {
                lits[nl0 + q - a] = data[q];
                if SUB {
                    let m = if q >= r0 { data[q - r0] } else { 0 };
                    subs[nl0 + q - a] = data[q].wrapping_sub(m);
                }
            }
        }
        *nl += len;
    }
    #[inline(always)]
    fn next_reps(r: [u32; 3], d: u32) -> [u32; 3] {
        // selects, not branches (reps stay distinct; see the codes pass)
        let (e0, e1) = (d == r[0], d == r[1]);
        [d, if e0 { r[1] } else { r[0] }, if e0 | e1 { r[2] } else { r[1] }]
    }
    // Literals alone first. Whether sub-literals (byte minus the byte at
    // rep0) code smaller is judged on a sample of the runs, both forms
    // counted on the same bytes; only then are they built in full.
    let step = if seqs.len() < 256 { 1 } else { 16 };
    // sampled runs are copied twice more: as literals to `samp` and as
    // sub-literals to `subs`, both from offset 0
    if scratch.samp.len() < be - bs + 32 {
        scratch.samp.resize(be - bs + 32, 0);
    }
    let samp = &mut scratch.samp[..];
    let mut ns = 0usize;
    for (i, s) in seqs.iter().enumerate() {
        let (a, b) = (p, p + s.ll as usize);
        if i & (step - 1) == 0 {
            let mut n2 = ns;
            push::<true>(data, samp, subs, &mut n2, a, b, r[0] as usize);
            ns = n2;
        }
        push::<false>(data, lits, subs, &mut nl, a, b, r[0] as usize);
        p += (s.ll + s.ml) as usize;
        r = next_reps(r, s.dist);
    }
    push::<false>(data, lits, subs, &mut nl, p, be, r[0] as usize);
    let (hl_s, hs_s) = (byte_hist(&samp[..ns]), byte_hist(&subs[..ns]));
    let hl = byte_hist(&lits[..nl]);
    let mut use_sub = false;
    let mut hs = Vec::new();
    if lit_cost(&hs_s, ns) + lit_cost(&hs_s, ns) / 50 < lit_cost(&hl_s, ns) {
        // the sample favours sub-literals: build them and decide on the
        // whole block
        let (mut nl2, mut p2, mut r2) = (0usize, bs, *reps);
        for s in seqs {
            push::<true>(data, lits, subs, &mut nl2, p2, p2 + s.ll as usize, r2[0] as usize);
            p2 += (s.ll + s.ml) as usize;
            r2 = next_reps(r2, s.dist);
        }
        push::<true>(data, lits, subs, &mut nl2, p2, be, r2[0] as usize);
        hs = byte_hist(&subs[..nl]);
        let (cl, cs) = (lit_cost(&hl, nl), lit_cost(&hs, nl));
        use_sub = cs + cs / 50 < cl;
    }
    let (lits, subs) = (&lits[..nl], &subs[..nl]);
    if use_sub {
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
    let mut hist = Hists::default();
    codes_pass(seqs, reps, codes, &mut hist);
    let Hists { cmd: hcmd, ll: hll, ml: hml, of: hof, al: mut hal } = hist;
    let plan = if tabs.ctx { ctx_plan(codes, &hcmd, &hof, tabs, &mut scratch.ckeys, be - bs) } else { None };
    let mut pkc = [0u32; 4 * seq::CMD_ALPHA];
    let mut pko = [0u32; 3 * seq::OF_ALPHA];
    let mut cmap = [0u8; 256];
    let mut of_split = false;
    let tcmd = if let Some(pl) = &plan {
        out.push(5);
        out.push(pl.k as u8);
        if pl.k > 1 {
            write_map(&mut out, &pl.map);
        }
        cmap = pl.map;
        for (i, h) in pl.cmd.iter().enumerate() {
            let t = write_table(&mut out, h, &mut None, SEQ_MAX_BITS);
            pkc[i * seq::CMD_ALPHA..(i + 1) * seq::CMD_ALPHA].copy_from_slice(&t.packed[..seq::CMD_ALPHA]);
        }
        tabs.prev[T_CMD] = None;
        None
    } else {
        Some(write_table(&mut out, &hcmd, &mut tabs.prev[T_CMD], SEQ_MAX_BITS))
    };
    let tll = write_table(&mut out, &hll, &mut tabs.prev[T_LL], SEQ_MAX_BITS);
    let tml = write_table(&mut out, &hml, &mut tabs.prev[T_ML], SEQ_MAX_BITS);
    let tof = if let Some(ho) = plan.as_ref().and_then(|pl| pl.of.as_ref()) {
        out.push(5);
        for (i, h) in ho.iter().enumerate() {
            let t = write_table(&mut out, h, &mut None, SEQ_MAX_BITS);
            pko[i * seq::OF_ALPHA..(i + 1) * seq::OF_ALPHA].copy_from_slice(&t.packed[..seq::OF_ALPHA]);
        }
        tabs.prev[T_OF] = None;
        of_split = true;
        None
    } else {
        let t = write_table(&mut out, &hof, &mut tabs.prev[T_OF], SEQ_MAX_BITS);
        pko[..seq::OF_ALPHA].copy_from_slice(&t.packed[..seq::OF_ALPHA]);
        Some(t)
    };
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
    // every code table in one array, so the write loop reaches them all
    // from one base register
    let mut pk = [0u32; PK_LEN];
    if let Some(t) = &tcmd {
        pk[PK_CMD..PK_CMD + seq::CMD_ALPHA].copy_from_slice(&t.packed[..seq::CMD_ALPHA]);
    }
    pk[PK_LL..PK_LL + seq::LL_ALPHA].copy_from_slice(&tll.packed[..seq::LL_ALPHA]);
    pk[PK_ML..PK_ML + seq::ML_ALPHA].copy_from_slice(&tml.packed[..seq::ML_ALPHA]);
    if let Some(t) = &tof {
        pk[PK_OF..PK_OF + seq::OF_ALPHA].copy_from_slice(&t.packed[..seq::OF_ALPHA]);
    }
    pk[PK_AL..PK_AL + 16].copy_from_slice(&tal.packed[..16]);
    // SAFETY: sbuf holds 3 * cap bytes, as write_seqs requires.
    let (la, lb, lc) = if plan.is_some() {
        let cx = CtxTabs { cmd: &pkc, of: &pko, map: &cmap, of_split };
        unsafe { write_seqs::<true>(codes, &pk, &cx, use_al, scratch.sbuf.as_mut_ptr(), cap) }
    } else {
        let cx = CtxTabs { cmd: &pkc, of: &pko, map: &cmap, of_split };
        unsafe { write_seqs::<false>(codes, &pk, &cx, use_al, scratch.sbuf.as_mut_ptr(), cap) }
    };
    let sb = &scratch.sbuf;
    let (a, b, c) = (&sb[..la], &sb[cap..cap + lb], &sb[2 * cap..2 * cap + lc]);
    write_varint(&mut out, a.len() as u64);
    write_varint(&mut out, b.len() as u64);
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.extend_from_slice(c);
    Some(out)
}

const PK_CMD: usize = 0;
const PK_LL: usize = PK_CMD + seq::CMD_ALPHA;
const PK_ML: usize = PK_LL + seq::LL_ALPHA;
const PK_OF: usize = PK_ML + seq::ML_ALPHA;
const PK_AL: usize = PK_OF + seq::OF_ALPHA;
const PK_LEN: usize = PK_AL + 16;

/// Writes the sequence streams A, B and C to `base`, `base + cap` and
/// `base + 2 cap` and returns their lengths.
///
/// SAFETY: `base` must point to 3 * cap writable bytes, with cap at least
/// 6 bytes per sequence plus 16.
// Inherit the runtime-selected x86 features from encode_block.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
unsafe fn write_seqs<const CTX: bool>(codes: &[Codes], pk: &[u32; PK_LEN], cx: &CtxTabs, use_al: bool, base: *mut u8, cap: usize) -> (usize, usize, usize) {
    // Each stream gets at most 11 + 5 + 11 + 15 (A: command, ml class
    // bits, ll escape), 11 + 17 + 11 (B) or 11 + 30 (C) bits per sequence,
    // so after a flush (< 8 bits left) one sequence always fits and every
    // stream flushes once per sequence without a branch on the bit count:
    // 6 bytes each plus one 8-byte store of slack.
    debug_assert!(cap >= codes.len() * 6 + 16);
    // SAFETY: each region lies inside the 3 * cap bytes
    let (mut wa, mut wb, mut wc) = unsafe {
        (RawBits { p: base, pos: 0, acc: 0, n: 0 }, RawBits { p: base.add(cap), pos: 0, acc: 0, n: 0 }, RawBits { p: base.add(2 * cap), pos: 0, acc: 0, n: 0 })
    };
    let mut prev = 0usize;
    for c in codes {
        // stream A: command, the ll and ml classes' raw bits, then an ll
        // escape; an ml escape goes to stream B
        let cmd = c.cmd();
        if CTX {
            wa.code(cx.cmd[cx.map[prev] as usize * seq::CMD_ALPHA + cmd as usize]);
            prev = cmd as usize;
        } else {
            wa.code(pk[PK_CMD + cmd as usize]);
        }
        let (lesc, mesc) = (cmd >> 4 == seq::CMD_ESC, cmd & 15 == seq::CMD_ESC);
        if !lesc {
            wa.add(c.llv as u64, c.lle());
        }
        if !mesc {
            wa.add(c.mlv as u64, c.mle());
        }
        if lesc {
            wa.code(pk[PK_LL + c.llc() as usize]);
            wa.add(c.llv as u64, c.lle());
        }
        if mesc {
            wb.code(pk[PK_ML + c.mlc() as usize]);
            wb.add(c.mlv as u64, c.mle());
        }
        if CTX {
            let k = if cx.of_split { (cmd & 15).min(2) as usize } else { 0 };
            wc.code(cx.of[k * seq::OF_ALPHA + c.ofc() as usize]);
        } else {
            wc.code(pk[PK_OF + c.ofc() as usize]);
        }
        // aligned low bits go to B as a code; selects, not a branch
        let al = use_al & (c.ofe() >= seq::ALIGN_BITS);
        let sh = if al { 4 } else { 0 };
        wc.add((c.ofv >> sh) as u64, c.ofe() - sh);
        wb.code(if al { pk[PK_AL + (c.ofv & 15) as usize] } else { 0 });
        // SAFETY: see above
        unsafe {
            wa.flush();
            wb.flush();
            wc.flush();
        }
    }
    // SAFETY: see above
    unsafe { (wa.finish(), wb.finish(), wc.finish()) }
}


/// Context-picked tables of one block, for the sequence writer.
struct CtxTabs<'a> {
    cmd: &'a [u32; 4 * seq::CMD_ALPHA],
    of: &'a [u32; 3 * seq::OF_ALPHA],
    map: &'a [u8; 256],
    of_split: bool,
}

/// Levels from which blocks may use context-picked tables (below it the
/// planning costs more speed than the 0.5% it saves).
fn ctx_min_level() -> i32 {
    9
}

/// Least gain, in thousandths of the block's raw bits, for context tables.
fn ctx_gain_min() -> u64 {
    1
}

/// A block's context-picked tables: the command code split by the
/// previous command into `k` clusters (`map`: previous command -> cluster),
/// and optionally the offset code split by match-length class (3, 4, 5+).
struct CtxPlan {
    k: usize,
    map: [u8; 256],
    cmd: Vec<[u32; seq::CMD_ALPHA]>,
    of: Option<[[u32; seq::OF_ALPHA]; 3]>,
}

/// The cluster map as runs: one byte each, cluster | (run - 1) << 2.
fn write_map(out: &mut Vec<u8>, map: &[u8; 256]) {
    let mut i = 0;
    while i < 256 {
        let v = map[i];
        let mut n = 1;
        while i + n < 256 && n < 64 && map[i + n] == v {
            n += 1;
        }
        out.push(v | ((n - 1) as u8) << 2);
        i += n;
    }
}

/// Exact bits of a table sent fresh (no previous table) plus its symbols.
fn fresh_bits(h: &[u32], maxb: u32) -> u64 {
    let used = h.iter().filter(|&&c| c > 0).count();
    match used {
        0 => 8,
        1 => 16,
        _ => {
            let lens = huff::build_lengths(h, maxb);
            let mut hdr = Vec::new();
            huff::write_lengths(&mut hdr, &lens);
            bits_with(h, &lens).unwrap_or(u64::MAX / 4) + 8 * (1 + hdr.len() as u64)
        }
    }
}

/// Exact bits of the table `write_table` would send, plus its symbols.
fn table_bits(h: &[u32], prev: &Option<Vec<u8>>, maxb: u32) -> u64 {
    let used = h.iter().filter(|&&c| c > 0).count();
    match used {
        0 => 8,
        1 => 16,
        _ => {
            let (lens, rep) = choose(h, prev, maxb);
            let b = bits_with(h, &lens).unwrap_or(u64::MAX / 4);
            if rep { b + 8 } else { b + 8 * (1 + fresh_header(&lens, prev).1.len() as u64) }
        }
    }
}

#[inline]
fn nlog2n(c: u32) -> f64 {
    c as f64 * fast_log2(c) as f64
}

/// Rough cost in bits of coding `h` with its own table (entropy plus a
/// guess at the header).
fn est_bits(h: &[u32; 256]) -> f64 {
    let mut t = 0u32;
    let mut s = 0f64;
    let mut n = 0;
    for &c in h.iter() {
        if c > 0 {
            t += c;
            s += nlog2n(c);
            n += 1;
        }
    }
    nlog2n(t) - s + 24.0 + 4.5 * n as f64
}

fn add_h(a: &mut [u32; 256], b: &[u32; 256]) {
    for i in 0..256 {
        a[i] += b[i];
    }
}

/// Clusters of the 256 command contexts, refined: each context goes to
/// the cluster whose code costs it least. Returns (map, cluster hists).
fn refine(used: &[usize], sparse: &[(u8, u32)], spans: &[(usize, usize)], mut cl: Vec<[u32; 256]>, mut map: [u8; 256]) -> ([u8; 256], Vec<[u32; 256]>) {
    for _ in 0..2 {
        // cost of each symbol in each cluster, in quarter counts so that
        // unseen symbols stay finite: log2(4t + 256) - log2(4h + 1)
        let costs: Vec<[f32; 256]> = cl
            .iter()
            .map(|h| {
                let t: u32 = h.iter().sum();
                let d = fast_log2(4 * t + 256);
                let mut c = [0f32; 256];
                for s in 0..256 {
                    c[s] = d - fast_log2(4 * h[s] + 1);
                }
                c
            })
            .collect();
        let mut nh = vec![[0u32; 256]; cl.len()];
        for (ui, &c) in used.iter().enumerate() {
            let sp = &sparse[spans[ui].0..spans[ui].1];
            let mut best = (f32::MAX, 0usize);
            for (k, ck) in costs.iter().enumerate() {
                let mut b = 0f32;
                for &(s, n) in sp {
                    b += n as f32 * ck[s as usize];
                }
                if b < best.0 {
                    best = (b, k);
                }
            }
            map[c] = best.1 as u8;
            for &(sym, n) in sp {
                nh[best.1][sym as usize] += n;
            }
        }
        // drop empty clusters, renumbering the map
        let mut ren = [0u8; 8];
        let mut out = Vec::new();
        for (k, h) in nh.into_iter().enumerate() {
            if h.iter().any(|&c| c > 0) {
                ren[k] = out.len() as u8;
                out.push(h);
            }
        }
        for &c in used {
            map[c] = ren[map[c] as usize];
        }
        cl = out;
    }
    (map, cl)
}

fn ctx_plan(codes: &[Codes], hcmd: &[u32; seq::CMD_ALPHA], hof: &[u32; seq::OF_ALPHA], tabs: &Tabs, keys: &mut Vec<u32>, raw: usize) -> Option<CtxPlan> {
    if codes.len() < 256 {
        return None;
    }
    // (previous command, command) pairs, sorted, give each context's
    // histogram as a sparse row
    keys.clear();
    let mut ho = [[0u32; seq::OF_ALPHA]; 3];
    let mut prev = 0u32;
    for c in codes {
        let cmd = c.cmd();
        keys.push(prev << 8 | cmd);
        prev = cmd;
        ho[(cmd & 15).min(2) as usize][c.ofc() as usize] += 1;
    }
    keys.sort_unstable();
    let base_cmd = table_bits(hcmd, &tabs.prev[T_CMD], SEQ_MAX_BITS);
    let base_of = table_bits(hof, &tabs.prev[T_OF], SEQ_MAX_BITS);
    let k1_cmd = 16 + fresh_bits(hcmd, SEQ_MAX_BITS);
    let split_of = 8 + ho.iter().map(|h| fresh_bits(h, SEQ_MAX_BITS)).sum::<u64>();
    let mut sparse: Vec<(u8, u32)> = Vec::new();
    // (total, context, start, end) of each context's row in `sparse`
    let mut rows: Vec<(u32, usize, usize, usize)> = Vec::new();
    let mut hcond = 0f64;
    let mut i = 0;
    while i < keys.len() {
        let ctx = (keys[i] >> 8) as usize;
        let start = sparse.len();
        let mut tot = 0u32;
        while i < keys.len() && (keys[i] >> 8) as usize == ctx {
            let k = keys[i];
            let mut n = 0u32;
            while i < keys.len() && keys[i] == k {
                n += 1;
                i += 1;
            }
            sparse.push((k as u8, n));
            hcond -= nlog2n(n);
            tot += n;
        }
        hcond += nlog2n(tot);
        rows.push((tot, ctx, start, sparse.len()));
    }
    rows.sort_unstable_by(|a, b| b.cmp(a));
    let used: Vec<usize> = rows.iter().map(|r| r.1).collect();
    let spans: Vec<(usize, usize)> = rows.iter().map(|r| (r.2, r.3)).collect();
    let dense = |r: &(u32, usize, usize, usize), h: &mut [u32; 256]| {
        for &(sym, n) in &sparse[r.2..r.3] {
            h[sym as usize] += n;
        }
    };
    // the gain the 256 contexts could give at best (no table costs): when
    // it, with the offset split's, cannot reach the bar, stop here
    let mut h0 = nlog2n(codes.len() as u32);
    for &x in hcmd.iter() {
        h0 -= nlog2n(x);
    }
    let bar = (raw as u64 * 8 * ctx_gain_min()) as f64 / 1000.0;
    let of_gain = base_of as f64 - split_of as f64;
    let cmd_room = h0 - hcond;
    if cmd_room + of_gain.max(0.0) < bar {
        return None;
    }
    let mut best_cmd: Option<(u64, [u8; 256], Vec<[u32; 256]>)> = None;
    if used.len() >= 2 && cmd_room >= bar * 0.5 {
        const SEEDS: usize = 10;
        let mut groups: Vec<[u32; 256]> = Vec::new();
        for r in rows.iter().take(SEEDS) {
            let mut h = [0u32; 256];
            dense(r, &mut h);
            groups.push(h);
        }
        if rows.len() > SEEDS {
            let mut rest = [0u32; 256];
            for r in &rows[SEEDS..] {
                dense(r, &mut rest);
            }
            groups.push(rest);
        }
        let mut gc: Vec<f64> = groups.iter().map(est_bits).collect();
        let n = groups.len();
        let mut pair = vec![0f64; n * n];
        let merged = |a: &[u32; 256], b: &[u32; 256]| {
            let mut m = *a;
            add_h(&mut m, b);
            m
        };
        for i in 0..n {
            for j in i + 1..n {
                pair[i * n + j] = est_bits(&merged(&groups[i], &groups[j])) - gc[i] - gc[j];
            }
        }
        let mut alive: Vec<bool> = vec![true; n];
        let mut left = n;
        let mut snaps: Vec<Vec<[u32; 256]>> = Vec::new();
        while left > 2 {
            let mut b = (f64::MAX, 0, 0);
            for i in 0..n {
                if !alive[i] {
                    continue;
                }
                for j in i + 1..n {
                    if alive[j] && pair[i * n + j] < b.0 {
                        b = (pair[i * n + j], i, j);
                    }
                }
            }
            let (_, i, j) = b;
            let m = merged(&groups[i], &groups[j]);
            groups[i] = m;
            gc[i] = est_bits(&groups[i]);
            alive[j] = false;
            left -= 1;
            for o in 0..n {
                if alive[o] && o != i {
                    let (a, c) = if o < i { (o, i) } else { (i, o) };
                    pair[a * n + c] = est_bits(&merged(&groups[a], &groups[c])) - gc[a] - gc[c];
                }
            }
            if left <= 4 {
                snaps.push((0..n).filter(|&k| alive[k]).map(|k| groups[k]).collect());
            }
        }
        for cl in snaps {
            let (map, cl) = refine(&used, &sparse, &spans, cl, [0u8; 256]);
            if cl.len() < 2 {
                continue;
            }
            // contexts never seen take their neighbour's cluster, for
            // longer runs in the map
            let mut map = map;
            let usedset: Vec<bool> = {
                let mut v = vec![false; 256];
                for &c in &used {
                    v[c] = true;
                }
                v
            };
            for c in 1..256 {
                if !usedset[c] {
                    map[c] = map[c - 1];
                }
            }
            if !usedset[0] {
                map[0] = map[(1..256).find(|&c| usedset[c]).unwrap_or(0)];
            }
            let mut mb = Vec::new();
            write_map(&mut mb, &map);
            let bits = 16 + 8 * mb.len() as u64 + cl.iter().map(|h| fresh_bits(h, SEQ_MAX_BITS)).sum::<u64>();
            if best_cmd.as_ref().map_or(true, |b| bits < b.0) {
                best_cmd = Some((bits, map, cl));
            }
        }
    }
    // options: (ctx cmd?, split of?)
    let cmd_ctx_bits = best_cmd.as_ref().map(|b| b.0);
    let mut best = (0i64, false, false);
    let base = (base_cmd + base_of) as i64;
    let opts = [(true, false), (false, true), (true, true)];
    for (cc, so) in opts {
        let cb = if cc { match cmd_ctx_bits { Some(b) => b, None => continue } } else { k1_cmd };
        let ob = if so { split_of } else { base_of };
        let gain = base - (cb + ob) as i64;
        if gain > best.0 {
            best = (gain, cc, so);
        }
    }
    let (gain, cc, so) = best;
    if gain <= 0 || (gain as u64) * 1000 < raw as u64 * 8 * ctx_gain_min() {
        return None;
    }
    let (k, map, cmd) = if cc {
        let (_, map, cl) = best_cmd.unwrap();
        let cmd: Vec<[u32; 256]> = cl;
        (cmd.len(), map, cmd)
    } else {
        (1, [0u8; 256], vec![*hcmd])
    };
    Some(CtxPlan { k, map, cmd, of: if so { Some(ho) } else { None } })
}

/// The sequence histograms, in one struct so the codes pass reaches all
/// of them from one base register.
struct Hists {
    cmd: [u32; seq::CMD_ALPHA],
    ll: [u32; seq::LL_ALPHA],
    ml: [u32; seq::ML_ALPHA],
    of: [u32; seq::OF_ALPHA],
    al: [u32; 16],
}

impl Default for Hists {
    fn default() -> Self {
        Hists { cmd: [0; seq::CMD_ALPHA], ll: [0; seq::LL_ALPHA], ml: [0; seq::ML_ALPHA], of: [0; seq::OF_ALPHA], al: [0; 16] }
    }
}

/// Symbols, raw bits and histograms of a block's sequences, and the repeat
/// offsets after it.
#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
fn codes_pass(
    seqs: &[Seq],
    reps: &mut [u32; 3],
    codes: &mut Vec<Codes>,
    h: &mut Hists,
) {
    codes.clear();
    codes.reserve(seqs.len());
    let cp = codes.as_mut_ptr();
    let mut n = 0usize;
    let (mut r0, mut r1, mut r2) = (reps[0], reps[1], reps[2]);
    // The command and offset histograms take one increment per sequence;
    // runs of equal symbols are common, so they are spread over four
    // tables (by sequence number) to keep increments from waiting on each
    // other, and summed at the end.
    let mut hc = [[0u32; seq::CMD_ALPHA]; 4];
    let mut ho = [[0u32; seq::OF_ALPHA]; 4];
    for s in seqs {
        let (ll, ml) = (s.ll, s.ml);
        // classes from small tables; escapes are rare and predictable
        let (lcl, llc, lle, llv) = if ll < seq::LL_ESC_MIN {
            let (c, e, b) = LL_TAB[ll as usize];
            (c as u32, 0u32, e as u32, ll - b as u32)
        } else {
            let (c, e, v) = seq::ll_code(ll);
            h.ll[c as usize] += 1;
            (seq::CMD_ESC, c, e, v)
        };
        let (mcl, mlc, mle, mlv) = if ml < seq::ML_ESC_MIN {
            let (c, e, b) = ML_TAB[ml as usize];
            (c as u32, 0u32, e as u32, ml - b as u32)
        } else {
            let (c, e, v) = seq::ml_code(ml);
            h.ml[c as usize] += 1;
            (seq::CMD_ESC, c, e, v)
        };
        let cmd = (lcl * 16 + mcl) as u8;
        // SAFETY: n & 3 < 4 and cmd < 256 = CMD_ALPHA
        unsafe { *hc.get_unchecked_mut(n & 3).get_unchecked_mut(cmd as usize) += 1 };
        // reps stay distinct, so at most one matches; written with selects
        // rather than branches, which miss often on real data
        let d = s.dist;
        let (e0, e1, e2) = (d == r0, d == r1, d == r2);
        let rep = e0 | e1 | e2;
        let (c, e, v) = seq::of_code_dist(d);
        let ofc = if rep { e1 as u32 + 2 * e2 as u32 } else { c };
        let ofe = if rep { 0 } else { e };
        let ofv = if rep { 0 } else { v };
        let n1 = if e0 { r1 } else { r0 };
        let n2 = if e0 | e1 { r2 } else { r1 };
        r0 = d;
        r1 = n1;
        r2 = n2;
        ho[n & 3][ofc as usize] += 1;
        h.al[(ofv & 15) as usize] += (ofe >= seq::ALIGN_BITS) as u32;
        let w = cmd as u64 | (llc as u64) << 8 | (mlc as u64) << 16 | (ofc as u64) << 24 | (lle as u64) << 32 | (mle as u64) << 40 | (ofe as u64) << 48;
        // SAFETY: n < seqs.len() <= the capacity reserved above
        unsafe { cp.add(n).write(Codes { w, llv, mlv, ofv }) };
        n += 1;
    }
    // SAFETY: the first n entries were written above
    unsafe { codes.set_len(n) };
    *reps = [r0, r1, r2];
    for t in 0..4 {
        for i in 0..seq::CMD_ALPHA {
            h.cmd[i] += hc[t][i];
        }
        for i in 0..seq::OF_ALPHA {
            h.of[i] += ho[t][i];
        }
    }
}

/// Estimated Huffman-coded size in bits (Shannon bound from the histogram;
/// Huffman lands within about 1% of it on literal data).
fn lit_cost(h: &[u32], len: usize) -> u64 {
    if len < 32 {
        return len as u64 * 8;
    }
    // n*log2(n) - sum c*log2(c), with a fast log2 (error under 0.0002 bit,
    // far below the margins the callers compare with)
    let mut s = 0f32;
    for &c in h.iter() {
        s += c as f32 * fast_log2(c);
    }
    let n = len as u32;
    (n as f32 * fast_log2(n) - s).max(0.0) as u64
}

/// log2(x) for x >= 1, from the float's exponent plus a cubic on the
/// mantissa; log2(0) is treated as 0 (callers multiply by the count).
#[inline(always)]
fn fast_log2(x: u32) -> f32 {
    if x == 0 {
        return 0.0;
    }
    let b = (x as f32).to_bits();
    let e = ((b >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((b & 0x007f_ffff) | 0x3f80_0000) - 1.0;
    // least-squares fit of log2(1+m) on [0,1), max error 0.0002
    e + m * (1.4385476 + m * (-0.6780875 + m * (0.3236423 - m * 0.0842923)))
}

/// Byte histogram with four interleaved tables to avoid store stalls.
#[inline(always)]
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

#[inline(always)]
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

#[inline(always)]
fn prefetch<T>(_ptr: *const T) {
    // SAFETY: both hints are non-faulting and do not dereference the pointer.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        _mm_prefetch(_ptr.cast(), _MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{ptr}]", ptr = in(reg) _ptr,
                         options(readonly, nostack, preserves_flags));
    }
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let mut mask = 0;
        // Each group of eight lanes contributes distinct bit weights, so
        // horizontal addition packs the comparison into a byte without carry.
        let weights = [1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        for (i, chunk) in tags.chunks_exact(16).enumerate() {
            // SAFETY: both loads have 16 readable bytes and NEON is enabled.
            let bits = unsafe {
                let matches = vceqq_u8(vld1q_u8(chunk.as_ptr()), vdupq_n_u8(tag));
                let lanes = vandq_u8(matches, vld1q_u8(weights.as_ptr()));
                u16::from_le_bytes([vaddv_u8(vget_low_u8(lanes)), vaddv_u8(vget_high_u8(lanes))])
            };
            mask |= (bits as u64) << (16 * i);
        }
        mask
    }
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_feature = "neon"))))]
    {
        let mut m = 0u64;
        for (i, &x) in tags.iter().enumerate() {
            m |= ((x == tag) as u64) << i;
        }
        m
    }
}

#[test]
fn tag_mask_preserves_lane_order() {
    for size in [16, 32, 64] {
        let mut tags = vec![0; size];
        for i in 0..size {
            tags[i] = 255;
            assert_eq!(tag_mask(&tags, 255), 1u64 << i);
            tags[i] = 0;
        }
        assert_eq!(tag_mask(&tags, 0), u64::MAX >> (64 - size));
        assert_eq!(tag_mask(&tags, 255), 0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Strategy {
    Fast,
    DFast,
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
    head: crate::Table<u32>,
    chain: crate::Table<u32>,
    chain_mask: usize,
    next_insert: usize,
    row_log: u32,
    tags: crate::Table<u8>,
    /// Hashes of the next positions to insert, by position mod 32, so
    /// each is computed once (when its row is prefetched).
    hcache: [u32; 32],
    hcache_from: usize,
    pub opt: Option<crate::opt::OptState<'a>>,
}

impl<'a> Parser<'a> {
    pub fn new(d: &'a [u8], p: Params) -> Parser<'a> {
        let window = (1usize << p.window_log) - 64;
        let (strat, hash_bits, mls, depth, lazy) = match p.level {
            1 => (Strategy::Fast, 14, 7, 0, 0),
            2 => (Strategy::Fast, 16, 6, 0, 0),
            // double fast: hash_bits is the 8-byte table, depth the log2
            // size of the mls-byte table
            3 => (Strategy::DFast, 17, 5, 16, 0),
            4 => (Strategy::DFast, 18, 5, 18, 0),
            // lazy levels: hash bits, bytes hashed, candidates, lazy steps
            5 => (Strategy::Lazy, 19, 5, 8, 0),
            6 => (Strategy::Lazy, 20, 5, 8, 1),
            7 => (Strategy::Lazy, 20, 5, 16, 1),
            8 => (Strategy::Lazy, 20, 5, 16, 2),
            9 => (Strategy::Lazy, 23, 5, 16, 2),
            10 => (Strategy::Lazy, 22, 5, 32, 2),
            11 => (Strategy::Lazy, 22, 5, 64, 2),
            12 => (Strategy::Lazy, 23, 5, 64, 2),
            _ => (Strategy::Opt, 20, 4, 0, 0),
        };
        // The lazy levels use a row-hash match finder (zstd-style tag rows): each
        // hash row keeps the last 2^row_log positions plus an 8-bit tag, and
        // a SIMD tag compare skips almost every wrong candidate.
        let mut row_log: u32 = if strat != Strategy::Lazy { 0 } else { match p.level { 5..=9 => 4, 10 => 5, 11 | 12 => 6, _ => 0 } };
        // Small inputs (as in zstd's tables for them): 4-byte matches pay,
        // and a deeper search costs little. Row log 0 is the hash chain.
        let (strat, hash_bits, mls, depth, lazy) = if strat == Strategy::Lazy && d.len() <= 256 << 10 {
            let small = d.len() <= 128 << 10;
            let (hb, mls, depth, lazy, rl) = match (small, p.level) {
                (true, 5) => (17, 4, 8, 0, 4),
                (true, 6) => (17, 4, 8, 1, 4),
                (true, 7) => (17, 4, 8, 2, 4),
                (true, 8) => (17, 4, 16, 2, 4),
                (true, 9) => (17, 4, 32, 2, 5),
                (true, 10) => (17, 4, 64, 2, 6),
                (true, 11) => (17, 4, 96, 2, 0),
                (true, _) => (17, 4, 128, 2, 0),
                (false, 5) => (18, 5, 16, 0, 4),
                (false, 6) => (19, 5, 8, 1, 4),
                (false, 7) => (19, 4, 16, 1, 4),
                (false, 8) => (19, 4, 16, 2, 4),
                (false, 9) => (19, 4, 32, 2, 5),
                (false, 10) => (19, 4, 64, 2, 6),
                (false, 11) => (19, 4, 96, 2, 0),
                (false, _) => (19, 4, 128, 2, 0),
            };
            row_log = rl;
            (strat, hb, mls, depth, lazy)
        } else {
            (strat, hash_bits, mls, depth, lazy)
        };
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
            head: if strat == Strategy::Opt { crate::Table::empty() } else { crate::Table::new(1 << hash_bits, u32::MAX) },
            chain: if strat == Strategy::Lazy && !rows {
                crate::Table::new(1 << chain_log, u32::MAX)
            } else if strat == Strategy::DFast {
                crate::Table::new(1 << depth, u32::MAX)
            } else {
                crate::Table::empty()
            },
            chain_mask: if rows { usize::MAX >> 1 } else { (1 << chain_log) - 1 },
            next_insert: 0,
            row_log,
            tags: if rows { crate::Table::new(1 << hash_bits, 0u8) } else { crate::Table::empty() },
            hcache: [0; 32],
            hcache_from: usize::MAX,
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
            Strategy::DFast => self.parse_dfast(bs, be, reps, seqs),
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

    /// Double-fast parse (zstd's dfast): an 8-byte hash table `head` and
    /// an `mls`-byte table `chain` (2^depth entries), one candidate each.
    /// A long candidate is tried first; a short one is backed by a long
    /// check one byte on. Without a match the step grows with the distance
    /// from the last match.
    fn parse_dfast(&mut self, bs: usize, be: usize, reps_in: &[u32; 3], seqs: &mut Vec<Seq>) {
        let d = self.d;
        // a long match read at ip + 1 needs 8 bytes before be
        let ilimit = be.saturating_sub(9).min(d.len().saturating_sub(16));
        if ilimit < bs + 8 {
            return;
        }
        let mut rep0 = reps_in[0] as usize;
        let mut rep1 = reps_in[1] as usize;
        let mut anchor = bs;
        let (hbl, hbs, mls) = (self.hash_bits, self.depth as u32, self.mls);
        let window = self.window;
        let (hl, hs) = (&mut self.head[..], &mut self.chain[..]);
        assert!(ilimit + 16 <= d.len() && hl.len() >= 1usize << hbl && hs.len() >= 1usize << hbs && hbl <= 32 && hbs <= 32);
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
        // Every position hashed or compared below is < ilimit + 9 and
        // reads at most 8 bytes, so stays below d.len() (asserted above);
        // candidates lie below the position they are compared with.
        let hlp = |p: usize| hash(unsafe { r64(d, p) }, hbl, 8);
        let hsp = |p: usize| hash(unsafe { r64(d, p) }, hbs, mls);
        let ok = |p: usize, c: usize| p.wrapping_sub(c).wrapping_sub(1) < window;
        // The search follows zstd's pipelined dfast loop: the long-table
        // slot for the next position is read before the current position
        // is checked, so the table misses overlap. `step` grows by one
        // every STEP_INCR bytes without a match.
        const STEP_INCR: usize = 128;
        let mut ip = bs + (bs == 0) as usize;
        'outer: while ip + 1 < ilimit {
            let mut step = 1usize;
            let mut next_step = ip + STEP_INCR;
            let mut ip1 = ip + step;
            let mut h_l = hlp(ip);
            // SAFETY: hashes are below the table sizes (asserted above)
            let mut il = unsafe { *hl.get_unchecked(h_l) } as usize;
            let (mut ms, mut src, mut l);
            loop {
                let h_s = hsp(ip);
                let is = unsafe { *hs.get_unchecked(h_s) } as usize;
                let h_l1 = hlp(ip1);
                let il1 = unsafe { *hl.get_unchecked(h_l1) } as usize;
                unsafe {
                    *hl.get_unchecked_mut(h_l) = ip as u32;
                    *hs.get_unchecked_mut(h_s) = ip as u32;
                }
                if rep0 <= ip + 1 && rep0 > 0 && unsafe { r32(d, ip + 1 - rep0) == r32(d, ip + 1) } {
                    ms = ip + 1;
                    src = ms - rep0;
                    l = 4 + count(d, src + 4, ms + 4, be);
                    break;
                }
                if ok(ip, il) && unsafe { r64(d, il) == r64(d, ip) } {
                    ms = ip;
                    src = il;
                    l = 8 + count(d, src + 8, ms + 8, be);
                    break;
                }
                if ok(ip, is) && unsafe { r32(d, is) == r32(d, ip) } {
                    // a long match at the next position beats the short
                    // one when present (with step 1 that is ip + 1)
                    let h3 = if ip1 == ip + 1 { h_l1 } else { hlp(ip + 1) };
                    let m3 = if ip1 == ip + 1 { il1 } else { (unsafe { *hl.get_unchecked(h3) }) as usize };
                    unsafe { *hl.get_unchecked_mut(h3) = (ip + 1) as u32 };
                    if ok(ip + 1, m3) && unsafe { r64(d, m3) == r64(d, ip + 1) } {
                        ms = ip + 1;
                        src = m3;
                        l = 8 + count(d, src + 8, ms + 8, be);
                    } else {
                        ms = ip;
                        src = is;
                        l = 4 + count(d, src + 4, ms + 4, be);
                    }
                    break;
                }
                if ip1 >= next_step {
                    step += 1;
                    next_step += STEP_INCR;
                }
                ip = ip1;
                ip1 += step;
                h_l = h_l1;
                il = il1;
                if ip1 >= ilimit {
                    break 'outer;
                }
            }
            // extend backwards (a repeat match is not: its source byte
            // before differs or the match would have been found at ip)
            while ms > anchor && src > 0 && d[ms - 1] == d[src - 1] {
                ms -= 1;
                src -= 1;
                l += 1;
            }
            let dist = ms - src;
            if dist != rep0 {
                rep1 = rep0;
                rep0 = dist;
            }
            let cur = ms;
            seqs.push(Seq { ll: (ms - anchor) as u32, ml: l as u32, dist: dist as u32 });
            ip = ms + l;
            anchor = ip;
            if ip < ilimit {
                // fill both tables around the match
                let p = cur + 2;
                unsafe {
                    *hl.get_unchecked_mut(hlp(p)) = p as u32;
                    *hs.get_unchecked_mut(hsp(p)) = p as u32;
                    *hl.get_unchecked_mut(hlp(ip - 2)) = (ip - 2) as u32;
                    *hs.get_unchecked_mut(hsp(ip - 1)) = (ip - 1) as u32;
                }
                while ip < ilimit && rep1 <= ip && rep1 > 0 && unsafe { r32(d, ip) == r32(d, ip - rep1) } {
                    let rl = 4 + count(d, ip + 4 - rep1, ip + 4, be);
                    core::mem::swap(&mut rep0, &mut rep1);
                    unsafe {
                        *hs.get_unchecked_mut(hsp(ip)) = ip as u32;
                        *hl.get_unchecked_mut(hlp(ip)) = ip as u32;
                    }
                    seqs.push(Seq { ll: 0, ml: rl as u32, dist: rep0 as u32 });
                    ip += rl;
                    anchor = ip;
                }
            }
        }
    }

    #[inline(never)]
    fn insert_upto(&mut self, target: usize) {
        let d = self.d;
        let lim = d.len().saturating_sub(8);
        let p = self.next_insert;
        if self.row_log > 0 {
            // Inside a long match, insert only its first 96 and last 32
            // positions (as zstd does): the rest rarely start a better match.
            if target > p + 384 {
                self.insert_rows(p, p + 96);
                self.insert_rows(target - 32, target);
            } else {
                self.insert_rows(p, target);
            }
        } else {
            let (hb, mls) = (self.hash_bits, self.mls);
            let mut p = p;
            while p < target && p < lim {
                let h = hash(read64(d, p), hb, mls);
                self.chain[p & self.chain_mask] = self.head[h];
                self.head[h] = p as u32;
                p += 1;
            }
            if p > self.next_insert {
                self.next_insert = p;
            }
        }
    }

    /// Inserts positions `p..target` into the hash rows. Each position's
    /// hash is computed once, PFD positions ahead, when its row is
    /// prefetched, and kept in `hcache` until it is inserted.
    #[inline(always)]
    fn insert_rows(&mut self, mut p: usize, target: usize) {
        const PFD: usize = 16;
        let d = self.d;
        let (hb, mls) = (self.hash_bits, self.mls);
        let lim = d.len().saturating_sub(8);
        let rl = self.row_log;
        let rmask = (1usize << rl) - 1;
        if self.hcache_from != p {
            for q in p..(p + PFD).min(lim) {
                self.hcache[q & 31] = hash(read64(d, q), hb + 8, mls) as u32;
            }
        }
        while p < target && p < lim {
            if p + PFD < lim {
                let hf = hash(read64(d, p + PFD), hb + 8, mls);
                self.hcache[(p + PFD) & 31] = hf as u32;
                let base = (hf >> (8 + rl)) << rl;
                prefetch(self.head.as_ptr().wrapping_add(base));
                prefetch(self.tags.as_ptr().wrapping_add(base));
            }
            let h = self.hcache[p & 31] as usize;
            let base = (h >> (8 + rl)) << rl;
            // tags[base] holds the row's newest slot; slots 1..r are used,
            // and going up from the newest gives older ones (as in zstd)
            let mut next = (self.tags[base].wrapping_sub(1) as usize) & rmask;
            if next == 0 {
                next = rmask;
            }
            self.tags[base] = next as u8;
            self.head[base + next] = p as u32;
            self.tags[base + next] = h as u8;
            p += 1;
        }
        self.hcache_from = p;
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
        let h = if self.hcache_from == ip && ip + 8 < d.len() { self.hcache[ip & 31] as usize } else { hash(read64(d, ip), self.hash_bits + 8, self.mls) };
        let row = h >> (8 + rl);
        let tag = h as u8;
        let base = row << rl;
        let m = tag_mask(&self.tags[base..base + r], tag) & !1;
        // rotate so the newest slot is bit 0, then go up (older)
        let s = self.tags[base] as usize;
        let full = if r == 64 { u64::MAX } else { (1u64 << r) - 1 };
        let mut m = if s == 0 { m } else { ((m >> s) | (m << (r - s))) & full };
        let lowest = ip.saturating_sub(self.window);
        let mut best = (0usize, 0usize);
        assert!(be <= d.len());
        // Candidates are gathered first, newest first, and their data
        // prefetched, so the cache misses on them overlap (as in zstd's
        // row matcher); then they are compared in order.
        // only cands[..nc] is ever read, so it is left uninitialised
        let mut cands = core::mem::MaybeUninit::<[u32; 64]>::uninit();
        let cp = cands.as_mut_ptr() as *mut u32;
        let mut nc = 0usize;
        while m != 0 && nc < self.depth.min(64) {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            let pos = (j + s) & (r - 1);
            if pos == 0 {
                continue;
            }
            let slot = base + pos;
            let cand = self.head[slot] as usize;
            if cand >= ip || cand < lowest {
                continue;
            }
            prefetch(d.as_ptr().wrapping_add(cand));
            // SAFETY: nc < 64
            unsafe { cp.add(nc).write(cand as u32) };
            nc += 1;
        }
        // SAFETY: the first nc entries were written above
        let cands = unsafe { core::slice::from_raw_parts(cp as *const u32, nc) };
        for &c in cands {
            let cand = c as usize;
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

    /// Lazy parse, following zstd's lazy matcher: after a match is found
    /// at `start`, the next positions are tried while each one gives a
    /// better match (by length against offset cost), and with `lazy == 2`
    /// one more position is tried, with a higher bar, before giving up.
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
        // offset cost in bits: 0 for a repeat, else highbit(dist + 3)
        #[inline(always)]
        fn hb(x: usize) -> isize {
            (usize::BITS - 1 - x.leading_zeros()) as isize
        }
        while ip < ilimit {
            let mut ml = 0usize;
            let mut dist = 0usize;
            let mut ocost = 0isize;
            let mut start = ip + 1;
            if rep0 <= ip + 1 && read32(d, ip + 1) == read32(d, ip + 1 - rep0) {
                ml = 4 + count(d, ip + 1 + 4 - rep0, ip + 1 + 4, be);
                dist = rep0;
                ocost = 0;
            }
            let (ml2, d2) = self.find(ip, be);
            if ml2 > ml {
                ml = ml2;
                dist = d2;
                ocost = if d2 == rep0 { 0 } else { hb(d2 + 3) };
                start = ip;
            }
            if ml < 4 {
                ip += 1 + ((ip - anchor) >> 8);
                continue;
            }
            if self.lazy > 0 {
                let mut p = ip;
                'better: while p < ilimit {
                    p += 1;
                    if rep0 <= p && read32(d, p) == read32(d, p - rep0) {
                        let l = 4 + count(d, p + 4 - rep0, p + 4, be);
                        if (l * 3) as isize > (ml * 3) as isize - ocost + 1 {
                            ml = l;
                            dist = rep0;
                            ocost = 0;
                            start = p;
                        }
                    }
                    let (l, dd) = self.find(p, be);
                    let oc = if dd == rep0 { 0 } else { hb(dd + 3) };
                    if l >= 4 && (l * 4) as isize - oc > (ml * 4) as isize - ocost + 4 {
                        ml = l;
                        dist = dd;
                        ocost = oc;
                        start = p;
                        continue 'better;
                    }
                    if self.lazy >= 2 && p < ilimit {
                        p += 1;
                        if rep0 <= p && read32(d, p) == read32(d, p - rep0) {
                            let l = 4 + count(d, p + 4 - rep0, p + 4, be);
                            if (l * 4) as isize > (ml * 4) as isize - ocost + 1 {
                                ml = l;
                                dist = rep0;
                                ocost = 0;
                                start = p;
                            }
                        }
                        let (l, dd) = self.find(p, be);
                        let oc = if dd == rep0 { 0 } else { hb(dd + 3) };
                        if l >= 4 && (l * 4) as isize - oc > (ml * 4) as isize - ocost + 7 {
                            ml = l;
                            dist = dd;
                            ocost = oc;
                            start = p;
                            continue 'better;
                        }
                    }
                    break;
                }
            }
            // catch up (a repeat match already starts as early as it can)
            if ocost != 0 {
                while start > anchor && start > dist && d[start - 1] == d[start - 1 - dist] {
                    start -= 1;
                    ml += 1;
                }
            }
            seqs.push(Seq { ll: (start - anchor) as u32, ml: ml as u32, dist: dist as u32 });
            if dist != rep0 {
                rep1 = rep0;
                rep0 = dist;
            }
            ip = start + ml;
            anchor = ip;
            while ip < ilimit && rep1 <= ip && read32(d, ip) == read32(d, ip - rep1) {
                let l = 4 + count(d, ip + 4 - rep1, ip + 4, be);
                core::mem::swap(&mut rep0, &mut rep1);
                seqs.push(Seq { ll: 0, ml: l as u32, dist: rep0 as u32 });
                ip += l;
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
        let be = (bs + BLOCK_CHUNK).min(data.len());
        let mut seqs = Vec::new();
        parser.parse(bs, be, &reps, &mut seqs);
        let _ = encode_block(data, bs, be, &seqs, &mut reps, &mut tabs, &mut scratch);
        out.push((bs, be, seqs));
        bs = be;
    }
    out
}
