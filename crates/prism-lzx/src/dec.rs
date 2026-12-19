//! Decoder.

use crate::huff::{self, DecTable};
use crate::seq::{self, MIN_MATCH};
use crate::{read_varint, Error, BLOCK_MAX, MAGIC, MAX_WINDOW_LOG, MIN_WINDOW_LOG};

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
    if data.len() < 6 || data[..4] != MAGIC {
        return Err(Error::Corrupt("bad magic"));
    }
    let wlog = data[4];
    if !(MIN_WINDOW_LOG..=MAX_WINDOW_LOG).contains(&wlog) {
        return Err(Error::Corrupt("window log"));
    }
    let flags = data[5];
    if flags != 0 {
        return Err(Error::Corrupt("flags"));
    }
    let mut pos = 6;
    let total = read_varint(data, &mut pos)?;
    // every block of up to 128 KiB costs at least 2 bytes of input
    if total > (data.len() as u64) * (BLOCK_MAX as u64) {
        return Err(Error::TooLarge);
    }
    let total = total as usize;
    // The output is written through raw pointers and never read before it
    // is written (every match source lies below the write position), so it
    // need not be zeroed; its length is set once all of it is written.
    let mut out: Vec<u8> = Vec::with_capacity(total + SLACK);
    let outp = out.as_mut_ptr();
    let mut op = 0usize;
    let window = 1usize << wlog;
    let mut st = State {
        reps: [1, 4, 8],
        lits: vec![0u8; BLOCK_MAX + SLACK],
        sbuf: Vec::new(),
        ll_base: seq::code_table(seq::LL_DIRECT, seq::LL_ALPHA),
        ml_base: seq::code_table(seq::ML_DIRECT, seq::ML_ALPHA),
        of_base: {
            let mut v = vec![(0u32, 0u8); seq::OF_REPS as usize];
            v.extend(seq::code_table(seq::OF_DIRECT, seq::OF_ALPHA - seq::OF_REPS as usize));
            v
        },
        lit_tab: None,
        c_cmd: None,
        c_ll: None,
        c_ml: None,
        c_of: None,
        c_al: None,
    };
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
                // SAFETY: op + size <= total <= capacity; the source is in bounds
                unsafe { core::ptr::copy_nonoverlapping(data.as_ptr().add(pos), outp.add(op), size) };
                op += size;
                pos = body_end;
            }
            1 => {
                if size > BLOCK_MAX || pos >= data.len() || op + size > total {
                    return Err(Error::Corrupt("rle block"));
                }
                let b = data[pos];
                // SAFETY: op + size <= total <= capacity
                unsafe { core::ptr::write_bytes(outp.add(op), b, size) };
                op += size;
                pos += 1;
            }
            2 => {
                if body_end > data.len() {
                    return Err(Error::Corrupt("block size"));
                }
                let body = &data[pos..body_end];
                // SAFETY: outp has room for total + SLACK bytes and every byte
                // below op has been written
                let n = unsafe { decode_block(body, outp, op, total, window, &mut st) }?;
                op += n;
                pos = body_end;
            }
            _ => return Err(Error::Corrupt("block type")),
        }
        if last {
            break;
        }
    }
    if op != total || pos != data.len() {
        return Err(Error::Corrupt("length mismatch"));
    }
    // SAFETY: bytes 0..total have all been written (op == total)
    unsafe { out.set_len(total) };
    Ok(out)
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
    c_cmd: Option<(Vec<(u8, u8, u8)>, u32)>,
    c_ll: Option<(Vec<Fused>, u32)>,
    c_ml: Option<(Vec<Fused>, u32)>,
    c_of: Option<(Vec<Fused>, u32, bool)>,
    c_al: Option<(DecTable, bool)>,
}

#[derive(Clone, Copy, Default)]
struct Fused {
    base: u32,
    eb: u8,
    len: u8,
}

/// Folds the code's base value and extra-bit count into the Huffman LUT.
/// For offsets, codes below OF_REPS become rep markers (eb = 0xff, base = index).
fn fuse(t: &DecTable, bases: &[(u32, u8)], add: u32, is_of: bool, max_eb: u8) -> Vec<Fused> {
    t.lut
        .iter()
        .map(|&e| {
            let sym = (e & 0xff) as usize;
            let len = (e >> 8) as u8;
            if is_of && sym < seq::OF_REPS as usize {
                Fused { base: sym as u32, eb: 0xff, len }
            } else {
                let (b, eb) = bases[sym];
                if eb > max_eb {
                    // cannot occur in a valid stream; fails the bounds check
                    Fused { base: u32::MAX, eb: 0, len }
                } else {
                    Fused { base: b.saturating_add(add), eb, len }
                }
            }
        })
        .collect()
}

fn read_table(body: &[u8], pos: &mut usize, alpha: usize) -> Result<Option<DecTable>, Error> {
    let mode = *body.get(*pos).ok_or(Error::Corrupt("table mode"))?;
    *pos += 1;
    match mode {
        0 => {
            let lens = huff::read_lengths(body, pos, alpha)?;
            DecTable::new(&lens).map(Some)
        }
        1 => {
            let s = *body.get(*pos).ok_or(Error::Corrupt("table"))? as usize;
            *pos += 1;
            if s >= alpha {
                return Err(Error::Corrupt("table symbol"));
            }
            Ok(Some(DecTable { lut: vec![s as u16], bits: 0 }))
        }
        2 => Ok(Some(DecTable { lut: vec![0], bits: 0 })),
        3 => Ok(None),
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

#[inline(always)]
unsafe fn copy16(dst: *mut u8, src: *const u8) {
    core::ptr::copy_nonoverlapping(src, dst, 16);
}

/// # Safety
/// `out` must have room for `total + SLACK` bytes, with `out[..op0]` written.
unsafe fn decode_block(body: &[u8], out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("bmi1") {
            // SAFETY: the CPU supports the features enabled on this variant
            return unsafe { decode_block_bmi2(body, out, op0, total, window, st) };
        }
    }
    unsafe { decode_block_base(body, out, op0, total, window, st) }
}

/// Same code compiled with BMI1/BMI2, whose shift and bit-extract
/// instructions shorten every bitstream read.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2")]
#[inline(never)]
unsafe fn decode_block_bmi2(body: &[u8], out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    decode_block_impl(body, out, op0, total, window, st)
}

#[inline(never)]
unsafe fn decode_block_base(body: &[u8], out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    decode_block_impl(body, out, op0, total, window, st)
}

#[inline(always)]
unsafe fn decode_block_impl(body: &[u8], out: *mut u8, op0: usize, total: usize, window: usize, st: &mut State) -> Result<usize, Error> {
    let mut pos = 0usize;
    let raw_size = read_varint(body, &mut pos)? as usize;
    if raw_size == 0 || raw_size > BLOCK_MAX || op0 + raw_size > total {
        return Err(Error::Corrupt("block raw size"));
    }
    let block_end = op0 + raw_size;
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
                st.lit_tab = Some(DecTable::new(&lens)?);
            }
            let t = st.lit_tab.as_ref().ok_or(Error::Corrupt("repeated table missing"))?;
            huff::decode_literals_4(s, &mut p, n_lit, &mut lits[..], t)?;
            pos = end;
        }
        _ => return Err(Error::Corrupt("lit mode")),
    }
    let sub = lmode == 3 || lmode == 5;
    let nseq = read_varint(body, &mut pos)? as usize;
    let mut op = op0;
    let mut lp = 0usize;
    if nseq > 0 {
        macro_rules! table {
            ($slot:ident, $alpha:expr, |$t:ident| $build:expr) => {{
                if let Some($t) = read_table(body, &mut pos, $alpha)? {
                    st.$slot = Some($build);
                }
                st.$slot.as_ref().ok_or(Error::Corrupt("repeated table missing"))?
            }};
        }
        let (fcmd, cmd_bits) = table!(c_cmd, seq::CMD_ALPHA, |t| (
            t.lut.iter().map(|&e| (((e & 0xff) >> 4) as u8, (e & 15) as u8, (e >> 8) as u8)).collect::<Vec<_>>(),
            t.bits
        ));
        let fcmdp = fcmd.as_ptr();
        let cmdm = (1u64 << cmd_bits) - 1;
        let (fll, ll_bits) = table!(c_ll, seq::LL_ALPHA, |t| (fuse(&t, &st.ll_base, 0, false, 16), t.bits));
        let (fml, ml_bits) = table!(c_ml, seq::ML_ALPHA, |t| (fuse(&t, &st.ml_base, MIN_MATCH, false, 16), t.bits));
        let (fof, of_bits, pf) = table!(c_of, seq::OF_ALPHA, |t| {
            // prefetch pipeline only pays when many matches reach far back
            let far = t.lut.iter().filter(|&&e| {
                let c = (e & 0xff) as usize;
                c >= seq::OF_REPS as usize && st.of_base[c].0 >= LONG_OFF
            }).count();
            (fuse(&t, &st.of_base, 0, true, 28), t.bits, far * 256 >= t.lut.len() * long_share())
        });
        let pf = *pf;
        // an empty align table means offsets carry their low bits raw
        let tal_empty = body.get(pos) == Some(&2);
        let (tal, al) = table!(c_al, 16, |t| (t, !tal_empty));
        let al = *al;
        let alm = (1u64 << tal.bits) - 1;
        let alp = tal.lut.as_ptr();
        // three independent bitstreams (ll, ml, of), copied with padding so
        // refills never branch on the end
        let la = read_varint(body, &mut pos)? as usize;
        let lb = read_varint(body, &mut pos)? as usize;
        let rest = body.len().checked_sub(pos).ok_or(Error::Corrupt("seq streams"))?;
        if la > rest || lb > rest - la {
            return Err(Error::Corrupt("seq streams"));
        }
        let lc = rest - la - lb;
        const PAD: usize = 64;
        st.sbuf.clear();
        st.sbuf.extend_from_slice(&body[pos..pos + la]);
        st.sbuf.resize(la + PAD, 0);
        st.sbuf.extend_from_slice(&body[pos + la..pos + la + lb]);
        st.sbuf.resize(la + lb + 2 * PAD, 0);
        st.sbuf.extend_from_slice(&body[pos + la + lb..]);
        st.sbuf.resize(la + lb + lc + 3 * PAD, 0);
        let sp = st.sbuf.as_ptr();
        let (ea, eb_, ec) = (la, la + PAD + lb, la + lb + 2 * PAD + lc);
        let (llm, mlm, ofm) = ((1u64 << ll_bits) - 1, (1u64 << ml_bits) - 1, (1u64 << of_bits) - 1);
        let mut reps = st.reps;
        let outp = out;
        let litp = st.lits.as_ptr();
        let (mut aa, mut an, mut ap): (u64, u32, usize) = (0, 0, 0);
        let (mut ba, mut bn, mut bpp): (u64, u32, usize) = (0, 0, la + PAD);
        let (mut ca, mut cn, mut cp): (u64, u32, usize) = (0, 0, la + lb + 2 * PAD);
        macro_rules! refill {
            ($acc:ident, $n:ident, $p:ident) => {{
                let v = unsafe { core::ptr::read_unaligned(sp.add($p) as *const u64) }.to_le();
                $acc |= v << $n;
                $p += ((63 - $n) >> 3) as usize;
                $n |= 56;
            }};
        }
        macro_rules! take {
            ($acc:ident, $n:ident, $k:expr) => {{
                let k = $k as u32;
                let v = $acc & ((1u64 << k) - 1);
                $acc >>= k;
                $n -= k;
                v
            }};
        }
        let fllp = fll.as_ptr();
        let fmlp = fml.as_ptr();
        let fofp = fof.as_ptr();
        let (mut rp0, mut rp1, mut rp2) = (reps[0], reps[1], reps[2]);
        macro_rules! seq_loop {
            ($sub:expr, $pf:expr, $al:expr) => {
        // decode stage runs PF sequences ahead of the copy stage so the far
        // match sources can be prefetched before they are needed
        const PF: usize = 8;
        let mut ring = [(0usize, 0usize, 0usize, 0usize); PF];
        let mut dop = op;
        let mut dlp = lp;
        macro_rules! decode_seq {
            () => {{
            if (ap > ea + 8) | (cp > ec + 8) {
                return Err(Error::Corrupt("sequence stream overrun"));
            }
            refill!(aa, an, ap);
            refill!(ca, cn, cp);
            let (cl, cm, clen) = unsafe { *fcmdp.add((aa & cmdm) as usize) };
            let eo = unsafe { *fofp.add((ca & ofm) as usize) };
            aa >>= clen;
            an -= clen as u32;
            ca >>= eo.len;
            cn -= eo.len as u32;
            let mut ll = cl as usize;
            if cl as u32 == seq::CMD_ESC {
                let el = unsafe { *fllp.add((aa & llm) as usize) };
                aa >>= el.len;
                an -= el.len as u32;
                ll = el.base as usize + take!(aa, an, el.eb) as usize;
            }
            let mut ml = cm as usize + MIN_MATCH as usize;
            if cm as u32 == seq::CMD_ESC {
                if bpp > eb_ + 8 {
                    return Err(Error::Corrupt("sequence stream overrun"));
                }
                refill!(ba, bn, bpp);
                let em = unsafe { *fmlp.add((ba & mlm) as usize) };
                ba >>= em.len;
                bn -= em.len as u32;
                ml = em.base as usize + take!(ba, bn, em.eb) as usize;
            }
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
                let v = if $al && eo.eb as u32 >= seq::ALIGN_BITS {
                    let hi = take!(ca, cn, eo.eb - 4) as usize;
                    let e = unsafe { *alp.add((ca & alm) as usize) };
                    let l = (e >> 8) as u32;
                    ca >>= l;
                    cn -= l;
                    (hi << 4) | (e & 15) as usize
                } else {
                    take!(ca, cn, eo.eb) as usize
                };
                off = eo.base as usize + v + 1;
                rp2 = rp1;
                rp1 = rp0;
                rp0 = off as u32;
            }
            if dlp + ll > n_lit || dop + ll + ml > block_end || off > dop + ll || off > window {
                return Err(Error::Corrupt("sequence out of bounds"));
            }
            #[cfg(target_arch = "x86_64")]
            if $pf { unsafe {
                core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(outp.add(dop + ll - off) as *const i8);
            } }
            dop += ll + ml;
            dlp += ll;
            (ll, ml, off, lrep)
            }};
        }
        macro_rules! exec_seq {
            ($e:expr) => {{
            let (ll, ml, off, lrep) = $e;
            let _ = lrep;
            unsafe {
                let d = outp.add(op);
                let s = litp.add(lp);
                if $sub {
                    sub_lits(outp, op, s, ll, lrep);
                } else {
                    copy16(d, s);
                    if ll > 16 {
                        let mut k = 16;
                        while k < ll {
                            copy16(d.add(k), s.add(k));
                            k += 16;
                        }
                    }
                }
                op += ll;
                lp += ll;
                let d = outp.add(op);
                let src = d.sub(off);
                if off >= 16 {
                    copy16(d, src);
                    let mut k = 16;
                    while k < ml {
                        copy16(d.add(k), src.add(k));
                        k += 16;
                    }
                } else if off >= 8 {
                    let mut k = 0;
                    while k < ml {
                        core::ptr::copy_nonoverlapping(src.add(k), d.add(k), 8);
                        k += 8;
                    }
                } else {
                    // short offset: spread the first 8 bytes so the rest can be
                    // copied 8 at a time (zstd's dec32/dec64 trick)
                    const INC: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
                    const SUB: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
                    *d = *src;
                    *d.add(1) = *src.add(1);
                    *d.add(2) = *src.add(2);
                    *d.add(3) = *src.add(3);
                    let m = src.add(INC[off]);
                    core::ptr::copy_nonoverlapping(m, d.add(4), 4);
                    // from here on the gap between output and source is >= 8
                    let m = m.add(8).sub(SUB[off]);
                    let mut k = 8;
                    while k < ml {
                        core::ptr::copy_nonoverlapping(m.add(k - 8), d.add(k), 8);
                        k += 8;
                    }
                }
                op += ml;
            }
            }};
        }
        if $pf {
        let pre = nseq.min(PF);
        for i in 0..pre {
            ring[i] = decode_seq!();
        }
        for i in pre..nseq {
            let s = decode_seq!();
            let e = ring[i % PF];
            ring[i % PF] = s;
            exec_seq!(e);
        }
        for i in nseq - pre..nseq {
            exec_seq!(ring[i % PF]);
        }
        } else {
            for _ in 0..nseq {
                let s = decode_seq!();
                exec_seq!(s);
            }
        }
            };
        }
        macro_rules! by_al {
            ($s:expr, $p:expr) => {
                if al { seq_loop!($s, $p, true); } else { seq_loop!($s, $p, false); }
            };
        }
        match (sub, pf) {
            (true, true) => { by_al!(true, true); }
            (true, false) => { by_al!(true, false); }
            (false, true) => { by_al!(false, true); }
            (false, false) => { by_al!(false, false); }
        }
        reps = [rp0, rp1, rp2];
        let over = |p: usize, n: u32, start: usize, len: usize| ((p - start) as u64) * 8 - n as u64 > (len as u64) * 8;
        if over(ap, an, 0, la) || over(bpp, bn, la + PAD, lb) || over(cp, cn, la + lb + 2 * PAD, lc) {
            return Err(Error::Corrupt("sequence stream overrun"));
        }
        st.reps = reps;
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
