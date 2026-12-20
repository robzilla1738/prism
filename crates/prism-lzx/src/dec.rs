//! Decoder.

use crate::huff::{self, DecTable};
use crate::seq::{self, MIN_MATCH};
use crate::{hint_huge_pages, read_varint, Error, BLOCK_MAX, FLAG_SEGMENTED, MAGIC, MAX_WINDOW_LOG, MIN_WINDOW_LOG, SEG_LOG_MAX, SEG_LOG_MIN};

const SLACK: usize = 64;
const LONG_OFF: u32 = 1 << 16;
/// Use the prefetching sequence loop when at least this many of every 256
/// offset-table entries (by weight) code offsets of 64 KiB or more.
#[inline(always)]
fn long_share() -> usize {
    40
}

/// Decodes a whole frame held in memory.
pub fn decompress(data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    decompress_into(data, &mut out)?;
    Ok(out)
}

/// Decodes a whole frame held in memory into `out`, replacing its contents
/// and reusing its capacity, so a caller decoding many frames can avoid a
/// fresh allocation for each. On error `out` is left empty.
pub fn decompress_into(data: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
    decompress_into_mt(data, out, 1)
}

/// Decodes like `decompress_into`, using up to `threads` threads when the
/// frame is segmented (see `compress_mt`). A frame that is not segmented
/// decodes on one thread whatever `threads` is.
pub fn decompress_into_mt(data: &[u8], out: &mut Vec<u8>, threads: usize) -> Result<(), Error> {
    decompress_into_mt_limited(data, out, threads, usize::MAX)
}

/// Reject frames exceeding the caller's output budget before allocation.
pub fn decompress_into_mt_limited(data: &[u8], out: &mut Vec<u8>, threads: usize, max_output: usize) -> Result<(), Error> {
    out.clear();
    if data.len() < 6 || data[..4] != MAGIC {
        return Err(Error::Corrupt("bad magic"));
    }
    let wlog = data[4];
    if !(MIN_WINDOW_LOG..=MAX_WINDOW_LOG).contains(&wlog) {
        return Err(Error::Corrupt("window log"));
    }
    let flags = data[5];
    if flags & !FLAG_SEGMENTED != 0 {
        return Err(Error::Corrupt("flags"));
    }
    let mut pos = 6;
    let total = read_varint(data, &mut pos)?;
    // every block of up to 128 KiB costs at least 2 bytes of input
    if total > (data.len() as u64) * (BLOCK_MAX as u64) {
        return Err(Error::TooLarge);
    }
    let total = usize::try_from(total).map_err(|_| Error::TooLarge)?;
    if total > max_output || total > isize::MAX as usize - SLACK {
        return Err(Error::TooLarge);
    }
    let window = 1usize << wlog;
    if flags & FLAG_SEGMENTED != 0 {
        return decode_segmented(data, pos, total, window, out, threads);
    }
    let _ = threads;
    // The output is written through raw pointers and never read before it
    // is written (every match source lies below the write position), so it
    // need not be zeroed; its length is set once all of it is written.
    reserve_out(out, total);
    // SAFETY: out has room for total + SLACK bytes
    let end = unsafe { decode_body(data, pos, out.as_mut_ptr(), total, total, window)? };
    if end != data.len() {
        return Err(Error::Corrupt("length mismatch"));
    }
    // SAFETY: decode_body wrote bytes 0..total
    unsafe { out.set_len(total) };
    Ok(())
}

fn reserve_out(out: &mut Vec<u8>, total: usize) {
    if out.capacity() < total + SLACK {
        *out = Vec::with_capacity(total + SLACK);
        hint_huge_pages(out.as_mut_ptr(), total + SLACK);
    }
}

fn new_state() -> State {
    State {
        reps: [1, 4, 8],
        lits: Vec::new(),
        sbuf: Vec::new(),
        ll_base: seq::code_table(seq::LL_DIRECT, seq::LL_ALPHA),
        ml_base: seq::code_table(seq::ML_DIRECT, seq::ML_ALPHA),
        of_base: {
            let mut v = vec![(0u32, 0u8); seq::OF_REPS as usize];
            v.extend(seq::code_table(seq::OF_DIRECT, seq::OF_ALPHA - seq::OF_REPS as usize));
            v
        },
        lit_tab: None,
        tab: Box::new(SeqTab { cmd: [0; 4 * TN], nt: [0; 4 * TN], of: [Fused::default(); 3 * TN], al: [0; TN] }),
        has_cmd: false,
        prev_lens: Default::default(),
        c_ll: None,
        c_ml: None,
        of_pf: None,
        al: None,
    }
}

/// Decodes blocks from `data[pos..]` up to and including the last one into
/// `outp[..total]` and returns the input position after them. Matches can
/// reach no further back than `outp`. A compressed block must end at or
/// before `comp_lim`; its decoding may write up to SLACK bytes past its end.
///
/// # Safety
/// `outp` must have room for `comp_lim + SLACK` bytes and for `total` bytes,
/// and no other thread may touch `outp[..max(total, comp_lim + SLACK)]`.
unsafe fn decode_body(data: &[u8], mut pos: usize, outp: *mut u8, total: usize, comp_lim: usize, window: usize) -> Result<usize, Error> {
    let mut op = 0usize;
    let mut st = new_state();
    loop {
        let hdr = read_varint(data, &mut pos)?;
        let ty = hdr & 3;
        let last = hdr & 4 != 0;
        let size = (hdr >> 3) as usize;
        let body_end = pos.checked_add(size).ok_or(Error::Corrupt("block size"))?;
        match ty {
            0 => {
                if size > BLOCK_MAX || body_end > data.len() || op + size > total {
                    return Err(Error::Corrupt("raw block"));
                }
                // SAFETY: op + size <= total, within the room the caller gave;
                // the source is in bounds
                unsafe { core::ptr::copy_nonoverlapping(data.as_ptr().add(pos), outp.add(op), size) };
                op += size;
                pos = body_end;
            }
            1 => {
                if size > BLOCK_MAX || pos >= data.len() || op + size > total {
                    return Err(Error::Corrupt("rle block"));
                }
                let b = data[pos];
                // SAFETY: op + size <= total
                unsafe { core::ptr::write_bytes(outp.add(op), b, size) };
                op += size;
                pos += 1;
            }
            2 => {
                if body_end > data.len() {
                    return Err(Error::Corrupt("block size"));
                }
                // decode_block rejects a block that would end past comp_lim,
                // so its slack writes stay below comp_lim + SLACK
                // SAFETY: outp has room for comp_lim + SLACK bytes and every
                // byte below op has been written
                let n = unsafe { decode_block(data, pos, body_end, outp, op, comp_lim.min(total), window, &mut st) }?;
                op += n;
                pos = body_end;
            }
            _ => return Err(Error::Corrupt("block type")),
        }
        if last {
            break;
        }
    }
    if op != total {
        return Err(Error::Corrupt("length mismatch"));
    }
    Ok(pos)
}

/// An output pointer that worker threads share; each writes only its own
/// segment (see decode_segmented).
#[derive(Clone, Copy)]
struct OutPtr(*mut u8);
// SAFETY: the threads write disjoint ranges of the buffer (see below)
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// Segmented frame: `seg_log:u8`, then each segment's compressed size as a
/// varint, then the segments. Segment k holds output bytes
/// `k << seg_log ..` and is decoded on its own, so segments decode in
/// parallel. Every segment but the last must keep its compressed blocks
/// SLACK bytes clear of its end (the encoder ends it with a raw block), so
/// no thread writes into another's segment.
fn decode_segmented(data: &[u8], mut pos: usize, total: usize, window: usize, out: &mut Vec<u8>, threads: usize) -> Result<(), Error> {
    let seg_log = *data.get(pos).ok_or(Error::Corrupt("segment header"))? as u32;
    pos += 1;
    if !(SEG_LOG_MIN..=SEG_LOG_MAX).contains(&seg_log) {
        return Err(Error::Corrupt("segment size"));
    }
    let seg = 1usize << seg_log;
    let nseg = total.div_ceil(seg).max(1);
    // each segment costs at least one byte of size and two of block header
    if nseg > data.len() {
        return Err(Error::Corrupt("segment count"));
    }
    let mut spans = Vec::with_capacity(nseg);
    let mut sizes = Vec::with_capacity(nseg);
    for _ in 0..nseg {
        sizes.push(read_varint(data, &mut pos)?);
    }
    for (k, &c) in sizes.iter().enumerate() {
        let c = usize::try_from(c).map_err(|_| Error::Corrupt("segment size"))?;
        let e = pos.checked_add(c).filter(|&e| e <= data.len()).ok_or(Error::Corrupt("segment size"))?;
        let o = k * seg;
        spans.push((pos, e, o, (total - o).min(seg)));
        pos = e;
    }
    if pos != data.len() {
        return Err(Error::Corrupt("length mismatch"));
    }
    reserve_out(out, total);
    let base = OutPtr(out.as_mut_ptr());
    let run = |k: usize| -> Result<(), Error> {
        let (s, e, o, len) = spans[k];
        let last = k + 1 == nseg;
        // segments other than the last keep compressed blocks SLACK clear
        // of their end; the last may use the buffer's own SLACK
        let comp_lim = if last { len } else { len.saturating_sub(SLACK) };
        let b = base;
        // SAFETY: the buffer holds total + SLACK bytes; this segment is
        // out[o..o + len] and, with comp_lim as above, its writes stay
        // inside it (or inside the trailing SLACK for the last), so no two
        // threads write the same byte
        let end = unsafe { decode_body(&data[..e], s, b.0.add(o), len, comp_lim, window)? };
        if end != e {
            return Err(Error::Corrupt("segment length"));
        }
        Ok(())
    };
    let threads = threads.clamp(1, nseg);
    if threads == 1 {
        for k in 0..nseg {
            run(k)?;
        }
    } else {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let next = AtomicUsize::new(0);
        let err = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nseg {
                        break;
                    }
                    if let Err(e) = run(k) {
                        // stop handing out segments
                        next.store(nseg, Ordering::Relaxed);
                        *err.lock().unwrap() = Some(e);
                        break;
                    }
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e);
        }
    }
    // SAFETY: every segment decoded without error wrote all of its bytes,
    // and the segments cover 0..total
    unsafe { out.set_len(total) };
    Ok(())
}

struct State {
    reps: [u32; 3],
    lits: Vec<u8>,
    sbuf: Vec<u8>,
    ll_base: Vec<(u32, u8)>,
    ml_base: Vec<(u32, u8)>,
    of_base: Vec<(u32, u8)>,
    // tables of the last block that sent each one (table mode 3 repeats them)
    lit_tab: Option<DecTable>,
    tab: Box<SeqTab>,
    has_cmd: bool,
    /// lengths of each sequence table as last sent in full (mode 0 or 4),
    /// which a delta table (mode 4) is relative to
    prev_lens: [Option<Vec<u8>>; 5],
    c_ll: Option<(Vec<Fused>, u32)>,
    c_ml: Option<(Vec<Fused>, u32)>,
    /// whether the offset table calls for the prefetch pipeline
    of_pf: Option<bool>,
    /// whether the align table is in use
    al: Option<bool>,
}

#[derive(Clone, Copy, Default)]
struct Fused {
    base: u32,
    eb: u8,
    len: u8,
}

/// A block's code for one alphabet: checked code lengths and the longest.
struct Code {
    lens: Vec<u8>,
    max: u32,
}

impl Code {
    fn single(s: usize) -> Code {
        let mut lens = vec![0u8; s + 1];
        lens[s] = 1;
        Code { lens, max: 0 }
    }
}

/// Folds a symbol's base value and extra-bit count into its table entry.
#[inline(always)]
fn fused(sym: usize, len: u8, bases: &[(u32, u8)], add: u32, is_of: bool, max_eb: u8) -> Fused {
    if is_of && sym < seq::OF_REPS as usize {
        return Fused { base: sym as u32, eb: 0xff, len };
    }
    match bases.get(sym) {
        // cannot occur in a valid stream; fails the bounds check
        Some(&(_, eb)) if eb > max_eb => Fused { base: u32::MAX, eb: 0, len },
        Some(&(b, eb)) => Fused { base: b.saturating_add(add), eb, len },
        None => Fused { base: u32::MAX, eb: 0, len },
    }
}

/// An ll or ml escape table, sized to its code.
fn esc_table(c: &Code, bases: &[(u32, u8)], add: u32) -> (Vec<Fused>, u32) {
    let mut v = vec![Fused { base: 0, eb: 0, len: 0 }; 1 << c.max];
    huff::fill_table(&c.lens, c.max, &mut v, |s, l| fused(s, l, bases, add, false, 16));
    (v, c.max)
}

fn read_table(body: &[u8], pos: &mut usize, alpha: usize, prev: &mut Option<Vec<u8>>) -> Result<Option<Code>, Error> {
    let mode = *body.get(*pos).ok_or(Error::Corrupt("table mode"))?;
    *pos += 1;
    match mode {
        0 => {
            let lens = huff::read_lengths(body, pos, alpha)?;
            let max = huff::check_lengths(&lens)?;
            *prev = Some(lens.clone());
            Ok(Some(Code { lens, max }))
        }
        1 => {
            let s = *body.get(*pos).ok_or(Error::Corrupt("table"))? as usize;
            *pos += 1;
            if s >= alpha {
                return Err(Error::Corrupt("table symbol"));
            }
            *prev = None;
            Ok(Some(Code::single(s)))
        }
        2 => {
            *prev = None;
            Ok(Some(Code::single(0)))
        }
        3 => Ok(None),
        4 => {
            // each length is the previous table's plus a delta, mod 12
            let dl = huff::read_lengths(body, pos, alpha)?;
            let p = prev.as_ref().ok_or(Error::Corrupt("delta table without a base"))?;
            if p.len() != alpha {
                return Err(Error::Corrupt("delta table base"));
            }
            let lens: Vec<u8> = p.iter().zip(&dl).map(|(&a, &b)| (a + b) % 12).collect();
            let max = huff::check_lengths(&lens)?;
            *prev = Some(lens.clone());
            Ok(Some(Code { lens, max }))
        }
        _ => Err(Error::Corrupt("table mode")),
    }
}

/// Sub-literals: out[p] = lit + out[p - rep0] (0 before the stream start).
/// Exact (no wild writes), since the bytes may feed each other when rep0 < 16.
#[inline(always)]
unsafe fn sub_lits(outp: *mut u8, op: usize, s: *const u8, ll: usize, rep0: usize) {
    let d = outp.add(op);
    if rep0 >= 16 && rep0 <= op {
        // wild 16-byte lanes: bytes past `ll` are scratch that the match copy
        // and later sequences overwrite; reads stay at or before d+ll-1.
        let mut k = 0;
        loop {
            #[cfg(target_arch = "x86_64")]
            {
                use core::arch::x86_64::*;
                let a = _mm_loadu_si128(s.add(k) as *const __m128i);
                let b = _mm_loadu_si128(d.add(k).sub(rep0) as *const __m128i);
                _mm_storeu_si128(d.add(k) as *mut __m128i, _mm_add_epi8(a, b));
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let a = core::ptr::read_unaligned(s.add(k) as *const u128);
                let b = core::ptr::read_unaligned(d.add(k).sub(rep0) as *const u128);
                let h = 0x8080_8080_8080_8080_8080_8080_8080_8080u128;
                let sum = ((a & !h) + (b & !h)) ^ ((a ^ b) & h);
                core::ptr::write_unaligned(d.add(k) as *mut u128, sum);
            }
            k += 16;
            if k >= ll {
                break;
            }
        }
    } else if rep0 <= op {
        for k in 0..ll {
            *d.add(k) = (*s.add(k)).wrapping_add(*d.add(k).sub(rep0));
        }
    } else {
        for k in 0..ll {
            let p = op + k;
            let m = if p >= rep0 { *outp.add(p - rep0) } else { 0 };
            *d.add(k) = (*s.add(k)).wrapping_add(m);
        }
    }
}

/// Bits of a table index in the fixed-size sequence tables (the longest code).
const TB: u32 = huff::MAX_BITS;
const TN: usize = 1 << TB;
const TM: u64 = (TN - 1) as u64;
/// Zero bytes after each sequence stream, so refills never check the end.
const PAD: usize = 64;

/// The sequence tables the hot loop reads, kept in one allocation. Codes
/// shorter than TB bits fill their entries cyclically, so any table is read
/// with the same mask.
#[repr(C, align(64))]
struct SeqTab {
    /// ll class | ml class << 8 | code length << 16; with context tables,
    /// up to four of them, one after the other
    cmd: [u32; 4 * TN],
    /// with context tables: the cluster each command entry selects for the
    /// next command
    nt: [u8; 4 * TN],
    /// one offset table, or three (by match length 3, 4, 5+)
    of: [Fused; 3 * TN],
    /// symbol | code length << 8
    al: [u16; TN],
}

#[derive(Clone, Copy)]
struct Bits {
    n: u32,
    p: *const u8,
}

struct SeqRun {
    tab: *const SeqTab,
    esc: Esc,
    litp: *const u8,
    outp: *mut u8,
    op: usize,
    lp: usize,
    block_end: usize,
    window: usize,
    nseq: usize,
    a: Bits,
    b: Bits,
    c: Bits,
    a_lim: *const u8,
    b_lim: *const u8,
    c_lim: *const u8,
    reps: [u32; 3],
    /// context tables: first command table's offset, offset table stride
    tsel0: usize,
    ofstride: usize,
}

/// What the rare escape paths need: the ll and ml escape tables, kept out
/// of the hot loop's registers.
struct Esc {
    fll: *const Fused,
    llm: u64,
    fml: *const Fused,
    mlm: u64,
}

/// A length no block can hold, so the bounds check rejects the sequence.

/// Reads an escaped literal length from the peeked bits `x` of stream A;
/// returns (bits used, length).
#[inline(always)]
fn ll_escape(x: u64, x_: &Esc) -> (u64, usize) {
    // SAFETY: the table holds llm + 1 entries
    let el = unsafe { *x_.fll.add((x & x_.llm) as usize) };
    let k = el.eb as u32;
    let v = (x >> el.len) & ((1u64 << k) - 1);
    (el.len as u64 + k as u64, el.base as usize + v as usize)
}

/// Reads an escaped match length from the peeked bits `x` of stream B;
/// returns (bits used, length).
#[inline(always)]
fn ml_escape(x: u64, x_: &Esc) -> (u64, usize) {
    // SAFETY: the table holds mlm + 1 entries
    let em = unsafe { *x_.fml.add((x & x_.mlm) as usize) };
    let k = em.eb as u32;
    let v = (x >> em.len) & ((1u64 << k) - 1);
    (em.len as u64 + k as u64, em.base as usize + v as usize)
}

/// Picks the sequence loop built for this block's literal mode, prefetch
/// choice and align table, each compiled on its own so it gets the
/// registers to itself.
#[inline(always)]
unsafe fn run_dispatch<const BMI: bool>(r: &mut SeqRun, sub: bool, pf: bool, al: bool, ctx: bool) -> Result<(), Error> {
    macro_rules! go {
        ($s:literal, $p:literal, $a:literal, $c:literal) => {{
            #[cfg(target_arch = "x86_64")]
            if BMI {
                return seqs_bmi2::<$s, $p, $a, $c>(r);
            }
            seqs_base::<$s, $p, $a, $c>(r)
        }};
    }
    macro_rules! go_c {
        ($s:literal, $p:literal, $a:literal) => {{
            if ctx {
                go!($s, $p, $a, true)
            } else {
                go!($s, $p, $a, false)
            }
        }};
    }
    match (sub, pf, al) {
        (false, false, false) => go_c!(false, false, false),
        (false, false, true) => go_c!(false, false, true),
        (false, true, false) => go_c!(false, true, false),
        (false, true, true) => go_c!(false, true, true),
        (true, false, false) => go_c!(true, false, false),
        (true, false, true) => go_c!(true, false, true),
        (true, true, false) => go_c!(true, true, false),
        (true, true, true) => go_c!(true, true, true),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2")]
#[inline(never)]
unsafe fn seqs_bmi2<const SUB: bool, const PF: bool, const AL: bool, const CTX: bool>(r: &mut SeqRun) -> Result<(), Error> {
    run_seqs::<SUB, PF, AL, CTX>(r)
}

#[inline(never)]
unsafe fn seqs_base<const SUB: bool, const PF: bool, const AL: bool, const CTX: bool>(r: &mut SeqRun) -> Result<(), Error> {
    run_seqs::<SUB, PF, AL, CTX>(r)
}

/// # Safety
/// The tables, literals and streams in `r` must be valid for the block, the
/// streams padded with PAD readable bytes, the literal buffer must hold
/// the block's raw size + 32 bytes, and `outp` must have SLACK bytes of room past
/// `block_end` with everything below `op` written.
///
/// Literal positions are not checked per sequence: `lp` never exceeds the
/// bytes written in this block (each sequence adds `ll` to it and
/// `ll + ml` to the output), so literal reads stay inside the buffer, and
/// the caller rejects the block afterwards if `lp > n_lit`.
#[inline(always)]
unsafe fn run_seqs<const SUB: bool, const PF: bool, const AL: bool, const CTX: bool>(r: &mut SeqRun) -> Result<(), Error> {
    let tab = r.tab;
    let cmdp = (*tab).cmd.as_ptr();
    let ntp = (*tab).nt.as_ptr();
    let mut tsel = r.tsel0;
    let ofstride = r.ofstride;
    let ofp = (*tab).of.as_ptr();
    let alp = (*tab).al.as_ptr();
    let outp = r.outp;
    let end = outp.add(r.block_end);
    let window = r.window;
    let nseq = r.nseq;
    // Streams A, B and C are each held as one number, the address of the next
    // unread bit (byte address * 8 + bit), so a sequence reads each stream
    // with one load and the loop carries one register per stream.
    debug_assert!(r.a.n == 0 && r.b.n == 0 && r.c.n == 0);
    let (pa, pb, pc) = (r.a.p, r.b.p, r.c.p);
    let mut ab = (pa as u64) << 3;
    let mut bb = (pb as u64) << 3;
    let mut cb = (pc as u64) << 3;
    let (a_lim, b_lim, c_lim) = ((r.a_lim as u64) << 3, (r.b_lim as u64) << 3, (r.c_lim as u64) << 3);
    let (mut rp0, mut rp1, mut rp2) = (r.reps[0], r.reps[1], r.reps[2]);
    // write and literal cursors
    let mut d = outp.add(r.op);
    let mut lit = r.litp.add(r.lp);
    let esc = &mut r.esc;
    macro_rules! peek {
        ($base:ident, $b:ident) => {
            core::ptr::read_unaligned($base.with_addr(($b >> 3) as usize) as *const u64).to_le() >> ($b & 7)
        };
    }
    // Decodes one sequence whose output starts at `$dd`.
    macro_rules! decode_seq {
        ($dd:ident) => {{
            if (ab > a_lim) | (bb > b_lim) | (cb > c_lim) {
                return Err(Error::Corrupt("sequence stream overrun"));
            }
            // at least 57 bits each; a sequence takes at most 42 bits from
            // any stream
            let xa = peek!(pa, ab);
            let xc = peek!(pc, cb);
            let ci = if CTX { tsel + (xa & TM) as usize } else { (xa & TM) as usize };
            let e = *cmdp.add(ci);
            if CTX {
                tsel = (*ntp.add(ci) as usize) << TB;
            }
            // with context tables the offset table follows the match length
            // class: base 3, 4, or anything else (5+ or an escape)
            let eo = if CTX {
                let k = (((e >> 8) & 0xff).wrapping_sub(3)).min(2) as usize;
                *ofp.add(k * ofstride + (xc & TM) as usize)
            } else {
                *ofp.add((xc & TM) as usize)
            };
            // entry: ll class base | ml class base << 8 (0xff: escape) |
            // code length << 16 | ll raw bits << 20 | ml raw bits << 23 |
            // all three summed << 26
            let clen = ((e >> 16) & 15) as u64;
            let leb = ((e >> 20) & 7) as u64;
            let meb = ((e >> 23) & 7) as u64;
            let cl = e & 0xff;
            let cm = (e >> 8) & 0xff;
            let xl = xa >> clen;
            let mut ll = cl as usize + (xl & ((1u64 << leb) - 1)) as usize;
            let mut ml = cm as usize + ((xl >> leb) & ((1u64 << meb) - 1)) as usize;
            ab += (e >> 26) as u64;
            if cl == 0xff {
                let (used, v) = ll_escape(xa >> (e >> 26), esc);
                ab += used;
                ll = v;
            }
            // stream B: the ml escape, then (with AL) the aligned low bits
            let xb = if AL || cm == 0xff { peek!(pb, bb) } else { 0 };
            let mut ub = 0u64;
            if cm == 0xff {
                let (used, v) = ml_escape(xb, esc);
                ub = used;
                ml = v;
            }
            let xc = xc >> eo.len;
            cb += eo.len as u64;
            let lrep = rp0 as usize;
            let off: usize;
            if eo.eb == 0xff {
                // branchless LRU rotate: i=0 keeps, 1 -> [r1,r0,r2], 2 -> [r2,r0,r1]
                let i = eo.base as usize;
                let (r0, r1, r2) = (rp0, rp1, rp2);
                let v = if i == 0 { r0 } else if i == 1 { r1 } else { r2 };
                off = v as usize;
                rp0 = v;
                rp1 = if i == 0 { r1 } else { r0 };
                rp2 = if i == 2 { r1 } else { r2 };
            } else {
                let v = if AL && eo.eb as u32 >= seq::ALIGN_BITS {
                    let k = (eo.eb - 4) as u32;
                    let hi = (xc & ((1u64 << k) - 1)) as usize;
                    cb += k as u64;
                    let e = *alp.add(((xb >> ub) & TM) as usize);
                    ub += (e >> 8) as u64;
                    (hi << 4) | (e & 15) as usize
                } else {
                    let k = eo.eb as u32;
                    cb += k as u64;
                    (xc & ((1u64 << k) - 1)) as usize
                };
                off = eo.base as usize + v + 1;
                rp2 = rp1;
                rp1 = rp0;
                rp0 = off as u32;
            }
            bb += ub;
            // the match must fit the block and start inside both the output
            // and the window (off >= 1 always holds)
            let ms = $dd as usize + ll;
            if ll + ml > end as usize - $dd as usize || off > ms - outp as usize || off > window {
                return Err(Error::Corrupt("sequence out of bounds"));
            }
            (ll, ml, off, lrep)
        }};
    }
    macro_rules! exec_seq {
        ($e:expr) => {{
            let (ll, ml, off, lrep) = $e;
            let _ = lrep;
            if SUB {
                sub_lits(outp, d as usize - outp as usize, lit, ll, lrep);
            } else {
                // 32 bytes up front, for the same reason as matches below:
                // a run over 16 is common and random, over 32 much rarer
                copy16(d, lit);
                copy16(d.add(16), lit.add(16));
                if ll > 32 {
                    let mut k = 32;
                    while k < ll {
                        copy16(d.add(k), lit.add(k));
                        k += 16;
                    }
                }
            }
            d = d.add(ll);
            lit = lit.add(ll);
            let src = d.sub(off);
            if off >= 16 {
                // two chunks up front: most matches end within 32 bytes, so
                // the loop below is rarely entered and its exit rarely missed
                copy16(d, src);
                copy16(d.add(16), src.add(16));
                let mut k = 32;
                while k < ml {
                    copy16(d.add(k), src.add(k));
                    k += 16;
                }
            } else if off >= 8 {
                core::ptr::copy_nonoverlapping(src, d, 8);
                core::ptr::copy_nonoverlapping(src.add(8), d.add(8), 8);
                let mut k = 16;
                while k < ml {
                    core::ptr::copy_nonoverlapping(src.add(k), d.add(k), 8);
                    k += 8;
                }
            } else {
                // short offset: spread the first 8 bytes so the rest can be
                // copied 8 at a time (zstd's dec32/dec64 trick)
                const INC: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
                const SUB_: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
                *d = *src;
                *d.add(1) = *src.add(1);
                *d.add(2) = *src.add(2);
                *d.add(3) = *src.add(3);
                let m = src.add(INC[off]);
                core::ptr::copy_nonoverlapping(m, d.add(4), 4);
                // from here on the gap between output and source is >= 8
                let m = m.add(8).sub(SUB_[off]);
                core::ptr::copy_nonoverlapping(m, d.add(8), 8);
                let mut k = 16;
                while k < ml {
                    core::ptr::copy_nonoverlapping(m.add(k - 8), d.add(k), 8);
                    k += 8;
                }
            }
            d = d.add(ml);
        }};
    }
    if PF {
        // decode stage runs PF sequences ahead of the copy stage so the far
        // match sources can be prefetched before they are needed
        const PF_N: usize = 16;
        let mut ring = [(0usize, 0usize, 0usize, 0usize); PF_N];
        let mut dd = d;
        macro_rules! dec_pf {
            () => {{
                let s = decode_seq!(dd);
                #[cfg(target_arch = "x86_64")]
                core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(dd.add(s.0).sub(s.2) as *const i8);
                dd = dd.add(s.0 + s.1);
                s
            }};
        }
        let pre = nseq.min(PF_N);
        for i in 0..pre {
            ring[i] = dec_pf!();
        }
        for i in pre..nseq {
            let s = dec_pf!();
            let e = ring[i % PF_N];
            ring[i % PF_N] = s;
            exec_seq!(e);
        }
        for i in nseq - pre..nseq {
            exec_seq!(ring[i % PF_N]);
        }
    } else {
        for _ in 0..nseq {
            let s = decode_seq!(d);
            exec_seq!(s);
        }
    }
    r.op = d as usize - outp as usize;
    r.lp = lit as usize - r.litp as usize;
    r.reps = [rp0, rp1, rp2];
    // leave each stream as a pointer and the bits of its byte already used
    // (n holds minus that count, which the caller's overrun check expects)
    r.a = Bits { n: (ab & 7) as u32, p: pa.with_addr((ab >> 3) as usize) };
    r.b = Bits { n: (bb & 7) as u32, p: pb.with_addr((bb >> 3) as usize) };
    r.c = Bits { n: (cb & 7) as u32, p: pc.with_addr((cb >> 3) as usize) };
    Ok(())
}

#[inline(always)]
unsafe fn copy16(dst: *mut u8, src: *const u8) {
    core::ptr::copy_nonoverlapping(src, dst, 16);
}

/// # Safety
/// `out` must have room for `total + SLACK` bytes, with `out[..op0]` written.
unsafe fn decode_block(data: &[u8], start: usize, end: usize, out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("lzcnt") {
            // SAFETY: the CPU supports the features enabled on this variant
            return unsafe { decode_block_bmi2(data, start, end, out, op0, total, window, st) };
        }
    }
    unsafe { decode_block_base(data, start, end, out, op0, total, window, st) }
}

/// Same code compiled with BMI1/BMI2, whose shift and bit-extract
/// instructions shorten every bitstream read.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
#[inline(never)]
unsafe fn decode_block_bmi2(data: &[u8], start: usize, end: usize, out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    decode_block_impl::<true>(data, start, end, out, op0, total, window, st)
}

#[inline(never)]
unsafe fn decode_block_base(data: &[u8], start: usize, end: usize, out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    decode_block_impl::<false>(data, start, end, out, op0, total, window, st)
}

#[inline(always)]
unsafe fn decode_block_impl<const BMI: bool>(data: &[u8], start: usize, end: usize, out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    let body = &data[start..end];
    let mut pos = 0usize;
    let raw_size = read_varint(body, &mut pos)? as usize;
    if raw_size == 0 || raw_size > BLOCK_MAX || op0 + raw_size > total {
        return Err(Error::Corrupt("block raw size"));
    }
    let block_end = op0 + raw_size;
    // the literal buffer holds the block's literals plus SLACK bytes that
    // wild copies may read
    if st.lits.len() < raw_size + SLACK {
        st.lits.resize(raw_size + SLACK, 0);
    }
    // literals
    let lmode = *body.get(pos).ok_or(Error::Corrupt("lit mode"))?;
    pos += 1;
    let n_lit = read_varint(body, &mut pos)? as usize;
    if n_lit > raw_size {
        return Err(Error::Corrupt("literal count"));
    }
    let lits = &mut st.lits;
    match lmode {
        0 => {
            let src = body.get(pos..pos + n_lit).ok_or(Error::Corrupt("raw literals"))?;
            lits[..n_lit].copy_from_slice(src);
            pos += n_lit;
        }
        1 => {
            let b = *body.get(pos).ok_or(Error::Corrupt("rle literals"))?;
            lits[..n_lit].fill(b);
            pos += 1;
        }
        2..=5 => {
            let sec = read_varint(body, &mut pos)? as usize;
            let end = pos.checked_add(sec).filter(|&e| e <= body.len()).ok_or(Error::Corrupt("literal section"))?;
            let s = &body[pos..end];
            let mut p = 0;
            if lmode <= 3 {
                let lens = huff::read_lengths(s, &mut p, 256)?;
                match st.lit_tab.as_mut() {
                    Some(t) => t.rebuild(&lens)?,
                    None => st.lit_tab = Some(DecTable::new(&lens)?),
                }
            }
            let t = st.lit_tab.as_ref().ok_or(Error::Corrupt("repeated table missing"))?;
            huff::decode_literals_4::<BMI>(s, &mut p, n_lit, &mut lits[..], t)?;
            pos = end;
        }
        _ => return Err(Error::Corrupt("lit mode")),
    }
    let sub = lmode == 3 || lmode == 5;
    let nseq = read_varint(body, &mut pos)? as usize;
    let mut op = op0;
    let mut lp = 0usize;
    if nseq > 0 {
        // tables: cmd, offset and align are expanded to a fixed 2^11 entries
        // in one arena, so the hot loop indexes them with a constant mask off
        // one base pointer; the rarely used ll/ml escape tables stay as is.
        let cmd_entry = |sym: usize, len: u8| {
            let (lb, le) = seq::LL_CLASS.get(sym >> 4).copied().unwrap_or((0xff, 0));
            let (mb, me) = seq::ML_CLASS.get(sym & 15).copied().unwrap_or((0xff, 0));
            let len = len as u32;
            lb | mb << 8 | len << 16 | le << 20 | me << 23 | (len + le + me) << 26
        };
        let ctx = body.get(pos) == Some(&5);
        let mut tsel0 = 0usize;
        if ctx {
            // context tables: k command tables picked by the previous
            // command through a cluster map, sent as runs
            pos += 1;
            let k = *body.get(pos).ok_or(Error::Corrupt("ctx tables"))? as usize;
            pos += 1;
            if !(1..=4).contains(&k) {
                return Err(Error::Corrupt("ctx tables"));
            }
            let mut map = [0u8; 256];
            if k > 1 {
                let mut i = 0usize;
                while i < 256 {
                    let b = *body.get(pos).ok_or(Error::Corrupt("ctx map"))?;
                    pos += 1;
                    let (v, n) = (b & 3, (b >> 2) as usize + 1);
                    if v as usize >= k || i + n > 256 {
                        return Err(Error::Corrupt("ctx map"));
                    }
                    map[i..i + n].fill(v);
                    i += n;
                }
            }
            for t in 0..k {
                let c = read_table(body, &mut pos, seq::CMD_ALPHA, &mut None)?.ok_or(Error::Corrupt("ctx table repeat"))?;
                huff::fill_table(&c.lens, c.max, &mut st.tab.cmd[t * TN..(t + 1) * TN], cmd_entry);
                huff::fill_table(&c.lens, c.max, &mut st.tab.nt[t * TN..(t + 1) * TN], |sym, _| map[sym]);
            }
            tsel0 = (map[0] as usize) << TB;
            // the plain table is overwritten and may not be repeated
            st.has_cmd = false;
            st.prev_lens[0] = None;
        } else {
            if let Some(c) = read_table(body, &mut pos, seq::CMD_ALPHA, &mut st.prev_lens[0])? {
                huff::fill_table(&c.lens, c.max, &mut st.tab.cmd[..TN], cmd_entry);
                st.has_cmd = true;
            }
            if !st.has_cmd {
                return Err(Error::Corrupt("repeated table missing"));
            }
        }
        if let Some(c) = read_table(body, &mut pos, seq::LL_ALPHA, &mut st.prev_lens[1])? {
            st.c_ll = Some(esc_table(&c, &st.ll_base, 0));
        }
        let (fll, ll_bits) = st.c_ll.as_ref().ok_or(Error::Corrupt("repeated table missing"))?;
        if let Some(c) = read_table(body, &mut pos, seq::ML_ALPHA, &mut st.prev_lens[2])? {
            st.c_ml = Some(esc_table(&c, &st.ml_base, MIN_MATCH));
        }
        let (fml, ml_bits) = st.c_ml.as_ref().ok_or(Error::Corrupt("repeated table missing"))?;
        let far_share = |c: &Code, ob: &[(u32, u8)]| {
            // prefetch pipeline only pays when many matches reach far back:
            // weigh each far code by its share of the table
            let mut far = 0usize;
            for (s, &l) in c.lens.iter().enumerate() {
                if l > 0 && s >= seq::OF_REPS as usize && ob.get(s).is_some_and(|b| b.0 >= LONG_OFF) {
                    far += 1 << (c.max - (l as u32).min(c.max));
                }
            }
            far * 256 >= (1usize << c.max) * long_share()
        };
        let mut ofstride = 0usize;
        let mut pf_split = None;
        if body.get(pos) == Some(&5) {
            // three offset tables by match length class; only with context
            // command tables
            if !ctx {
                return Err(Error::Corrupt("offset ctx tables"));
            }
            pos += 1;
            let mut any_far = 0;
            for t in 0..3 {
                let c = read_table(body, &mut pos, seq::OF_ALPHA, &mut None)?.ok_or(Error::Corrupt("ctx table repeat"))?;
                any_far += far_share(&c, &st.of_base) as usize;
                let ob = &st.of_base;
                huff::fill_table(&c.lens, c.max, &mut st.tab.of[t * TN..(t + 1) * TN], |sym, len| fused(sym, len, ob, 0, true, 28));
            }
            ofstride = TN;
            pf_split = Some(any_far >= 2);
            st.prev_lens[3] = None;
            st.of_pf = None;
        } else if let Some(c) = read_table(body, &mut pos, seq::OF_ALPHA, &mut st.prev_lens[3])? {
            let f = far_share(&c, &st.of_base);
            let ob = &st.of_base;
            huff::fill_table(&c.lens, c.max, &mut st.tab.of[..TN], |sym, len| fused(sym, len, ob, 0, true, 28));
            st.of_pf = Some(f);
        }
        let pf = match pf_split { Some(p) => p, None => st.of_pf.ok_or(Error::Corrupt("repeated table missing"))? };
        // an empty align table means offsets carry their low bits raw
        let tal_empty = body.get(pos) == Some(&2);
        if let Some(c) = read_table(body, &mut pos, 16, &mut st.prev_lens[4])? {
            huff::fill_table(&c.lens, c.max, &mut st.tab.al[..], |sym, len| sym as u16 | (len as u16) << 8);
            st.al = Some(!tal_empty);
        }
        let al = st.al.ok_or(Error::Corrupt("repeated table missing"))?;
        // three independent bitstreams (ll, ml, of), copied with padding so
        // refills never branch on the end
        let la = read_varint(body, &mut pos)? as usize;
        let lb = read_varint(body, &mut pos)? as usize;
        let rest = body.len().checked_sub(pos).ok_or(Error::Corrupt("seq streams"))?;
        if la > rest || lb > rest - la {
            return Err(Error::Corrupt("seq streams"));
        }
        let lc = rest - la - lb;
        let (sa, sb, sc) = if data.len() - end >= PAD {
            // read the streams where they are: each is followed by at least
            // PAD bytes of the same input (the next stream, block or frame
            // data), and bits read past a stream's end are never used
            let sp = data.as_ptr().add(start + pos);
            (sp, sp.add(la), sp.add(la + lb))
        } else {
            st.sbuf.clear();
            st.sbuf.extend_from_slice(&body[pos..pos + la]);
            st.sbuf.resize(la + PAD, 0);
            st.sbuf.extend_from_slice(&body[pos + la..pos + la + lb]);
            st.sbuf.resize(la + lb + 2 * PAD, 0);
            st.sbuf.extend_from_slice(&body[pos + la + lb..]);
            st.sbuf.resize(la + lb + lc + 3 * PAD, 0);
            let sp = st.sbuf.as_ptr();
            (sp, sp.add(la + PAD), sp.add(la + lb + 2 * PAD))
        };
        let mut r = SeqRun {
            tab: &*st.tab,
            esc: Esc {
                fll: fll.as_ptr(),
                llm: (1u64 << ll_bits) - 1,
                fml: fml.as_ptr(),
                mlm: (1u64 << ml_bits) - 1,
            },
            litp: st.lits.as_ptr(),
            outp: out,
            op,
            lp,
            block_end,
            window,
            nseq,
            a: Bits { n: 0, p: sa },
            b: Bits { n: 0, p: sb },
            c: Bits { n: 0, p: sc },
            a_lim: sa.add(la + 8),
            b_lim: sb.add(lb + 8),
            c_lim: sc.add(lc + 8),
            reps: st.reps,
            tsel0,
            ofstride,
        };
        run_dispatch::<BMI>(&mut r, sub, pf, al, ctx)?;
        // bits used: each stream stops n bits into the byte at p
        let used = |b: &Bits, start: *const u8| (b.p.offset_from(start) as u64) * 8 + b.n as u64;
        if r.lp > n_lit || used(&r.a, sa) > la as u64 * 8 || used(&r.b, sb) > lb as u64 * 8 || used(&r.c, sc) > lc as u64 * 8 {
            return Err(Error::Corrupt("sequence stream overrun"));
        }
        op = r.op;
        lp = r.lp;
        st.reps = r.reps;
    }
    let rest = n_lit - lp;
    if op + rest != block_end {
        return Err(Error::Corrupt("block length"));
    }
    if sub {
        unsafe { sub_lits(out, op, st.lits.as_ptr().add(lp), rest, st.reps[0] as usize) };
    } else {
        // SAFETY: op + rest == block_end <= total; lits holds n_lit >= lp + rest
        unsafe { core::ptr::copy_nonoverlapping(st.lits.as_ptr().add(lp), out.add(op), rest) };
    }
    let _ = total;
    Ok(raw_size)
}

