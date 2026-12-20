//! Fast/Auto `PZS\x07` block codec (`TransformId::LzFast = 1`).
//!
//! Design goals:
//! - 128 KiB block target (keeps literals + tables hot in L2 cache).
//! - Pooled zero-reset `DFast2` match finder with full `rep0/1/2` + NEON/AVX2 `count_simd`.
//! - L1D-resident <=4 KiB tANS/FSE sequence tables (vs LZX v3's 94 KiB `SeqTab`!).
//! - 2 independent backward FSE bitstreams (A: `cmd` + `ll_esc`, B: `of` + `ml_esc`) +
//!   1 forward LSB extra-bit stream (`ext`) for zero-stall ILP.
//! - Fast 4-way canonical Huffman (`huff4_decode`, 5 syms/load) OR 4-way tANS literals,
//!   plus table `REPEAT` and fast incompressible raw-store bail-out.

use super::entropy::{
    byte_hist, decode_tans4_into, encode_tans4_into, estimate_o0_bytes, huff4_decode, huff4_encode,
    huff_build_enc, huff_build_lengths, huff_build_lengths_max, huff_fill_lut, huff_fill_lut10_map,
    huff_read_lens, huff_read_lens_max, huff_write_lens, read_tans_norm, BwdBitReader,
    EntropyScratch, TansDec, HUFF_LUT_LEN,
};
use super::frame::{
    is_uniform, read_varint, write_block, write_raw_block, write_rle_block, write_varint,
    BLOCK_RAW_MAX, FAST_BLOCK_MAX, TransformId, V7Options,
};
use super::match_finder::DFast2Tables;

pub const MIN_MATCH: u32 = 3;
pub const LL_DIRECT: u32 = 16;
pub const ML_DIRECT: u32 = 32;
pub const OF_DIRECT: u32 = 4;
pub const OF_REPS: u32 = 3;
pub const LL_ALPHA: usize = 64;
pub const ML_ALPHA: usize = 72;
pub const OF_ALPHA: usize = 72;
pub const CMD_ALPHA: usize = 256;
pub const CMD_ESC: u32 = 15;

pub const LL_CLASS: [(u32, u8); 15] = [
    (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0),
    (8, 0), (9, 0), (10, 0), (11, 0), (12, 2), (16, 4), (32, 5),
];
pub const ML_CLASS: [(u32, u8); 15] = [
    (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0),
    (11, 0), (12, 0), (13, 0), (14, 0), (15, 1), (17, 2), (21, 3),
];

#[inline(always)]
pub const fn ll_class(ll: u32) -> (u32, u32, u8) {
    if ll < 12 {
        (ll, 0, 0)
    } else if ll < 16 {
        (12, ll - 12, 2)
    } else if ll < 32 {
        (13, ll - 16, 4)
    } else if ll < 64 {
        (14, ll - 32, 5)
    } else {
        (CMD_ESC, 0, 0)
    }
}

#[allow(dead_code)]
#[inline(always)]
pub const fn ml_class(ml: u32) -> (u32, u32, u8) {
    if ml < 15 {
        (ml - 3, 0, 0)
    } else if ml < 17 {
        (12, ml - 15, 1)
    } else if ml < 21 {
        (13, ml - 17, 2)
    } else if ml < 29 {
        (14, ml - 21, 3)
    } else {
        (CMD_ESC, 0, 0)
    }
}

#[inline(always)]
pub fn bucket_code(v: u32, direct: u32) -> (u32, u8, u32) {
    if v < direct {
        (v, 0, 0)
    } else {
        let lg = 31 - v.leading_zeros();
        let base_lg = 31 - direct.leading_zeros();
        let hi = (v >> (lg - 1)) & 1;
        let code = direct + (lg - base_lg) * 2 + hi;
        let eb = (lg - 1) as u8;
        (code, eb, v & ((1 << eb) - 1))
    }
}

pub fn build_base_tab(direct: u32, alpha: usize) -> Vec<(u32, u8)> {
    let base_lg = 31 - direct.leading_zeros();
    (0..alpha as u32)
        .map(|c| {
            if c < direct {
                (c, 0)
            } else {
                let k = c - direct;
                let lg = base_lg + k / 2;
                let hi = k & 1;
                if lg >= 31 {
                    (u32::MAX, 0)
                } else {
                    ((1u32 << lg) | (hi << (lg - 1)), (lg - 1) as u8)
                }
            }
        })
        .collect()
}

// Sequence FSE table serialization modes.
const SEQ_EMPTY: u8 = 0;
const SEQ_CONST: u8 = 1;
const SEQ_TANS: u8 = 2;
const SEQ_REPEAT: u8 = 3;

// Fast canonical Huffman sequence mode (`0x00` sentinel after `nseq`, invalid for legacy `cmd`).
const SEQ_HUFF_SENTINEL: u8 = 0;
const HUFF_SEQ_MAX_BITS: u32 = 10;
const HUFF_SEQ_LUT: usize = 1 << HUFF_SEQ_MAX_BITS;
const HUFF_FLAG_AL: u8 = 0x01;
const HUFF_FLAG_PF: u8 = 0x02;
const ALIGN_BITS: u32 = 4;
const AL_ALPHA: usize = 1 << ALIGN_BITS;

/// Fast LSB-first 64-bit unaligned bit writer with raw cursor for zero `Vec::len` churn.
struct RawBitWriter {
    buf: Vec<u8>,
}

impl RawBitWriter {
    #[inline]
    fn new(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    #[inline]
    fn begin(&mut self, max_bytes: usize) -> RawBitCursor {
        self.buf.clear();
        self.buf.reserve(max_bytes + 16);
        RawBitCursor {
            base: self.buf.as_mut_ptr(),
            ptr: self.buf.as_mut_ptr(),
            acc: 0,
            nb: 0,
        }
    }

    #[inline]
    fn finish(&mut self, mut c: RawBitCursor) {
        while c.nb > 0 {
            // SAFETY: caller reserved `max_bytes + 16` headroom.
            unsafe {
                *c.ptr = c.acc as u8;
                c.ptr = c.ptr.add(1);
            }
            c.acc >>= 8;
            c.nb = c.nb.saturating_sub(8);
        }
        // SAFETY: `c.ptr` stayed within `base..base + capacity`.
        unsafe {
            let len = c.ptr.offset_from(c.base) as usize;
            debug_assert!(len <= self.buf.capacity());
            self.buf.set_len(len);
        }
    }
}

struct RawBitCursor {
    base: *mut u8,
    ptr: *mut u8,
    acc: u64,
    nb: u32,
}

impl RawBitCursor {
    #[inline(always)]
    fn put(&mut self, bits: u64, n: u32) {
        self.acc |= bits << self.nb;
        self.nb += n;
        if self.nb >= 32 {
            // SAFETY: `begin` reserves `max_bytes + 16` bytes headroom.
            unsafe {
                core::ptr::write_unaligned(self.ptr as *mut u64, self.acc.to_le());
                let bytes = (self.nb >> 3) as usize;
                self.ptr = self.ptr.add(bytes);
                self.acc >>= (bytes as u32) * 8;
                self.nb &= 7;
            }
        }
    }

    #[inline(always)]
    fn put_code(&mut self, entry: u32) {
        self.put((entry & 0xFFFF) as u64, entry >> 16);
    }
}

#[derive(Clone)]
struct PrevHuffTab {
    lens: [u8; 256],
    enc: [u32; 256],
    valid: bool,
}

impl PrevHuffTab {
    fn new() -> Self {
        Self { lens: [0; 256], enc: [0; 256], valid: false }
    }
}

fn write_huff_seq_table(
    out: &mut Vec<u8>,
    counts: &[u32],
    alpha: usize,
    prev: &mut PrevHuffTab,
    enc_out: &mut [u32; 256],
) -> u8 {
    let mut freq = [0u32; 256];
    let mut active = 0usize;
    let mut sole = 0u8;
    for s in 0..alpha {
        let c = counts[s];
        freq[s] = c;
        if c > 0 {
            active += 1;
            sole = s as u8;
        }
    }
    if active == 0 {
        prev.valid = false;
        out.push(SEQ_EMPTY);
        enc_out.fill(0);
        return SEQ_EMPTY;
    }
    if active == 1 {
        prev.valid = false;
        out.push(SEQ_CONST);
        out.push(sole);
        enc_out.fill(0);
        return SEQ_CONST;
    }
    let mut lens = [0u8; 256];
    huff_build_lengths_max(&freq, HUFF_SEQ_MAX_BITS, &mut lens);
    let fresh_bits: u64 = (0..alpha).map(|s| freq[s] as u64 * lens[s] as u64).sum();
    if prev.valid {
        let mut ok = true;
        let mut rep_bits = 0u64;
        for s in 0..alpha {
            if freq[s] > 0 {
                if prev.lens[s] == 0 {
                    ok = false;
                    break;
                }
                rep_bits += freq[s] as u64 * prev.lens[s] as u64;
            }
        }
        let hdr_save_bits = (alpha.min(64) as u64 + 8) * 4;
        if ok && rep_bits <= fresh_bits + hdr_save_bits {
            out.push(SEQ_REPEAT);
            enc_out.copy_from_slice(&prev.enc);
            return SEQ_REPEAT;
        }
    }
    let mut enc = [0u32; 256];
    huff_build_enc(&lens, &mut enc);
    prev.lens = lens;
    prev.enc = enc;
    prev.valid = true;
    enc_out.copy_from_slice(&enc);
    out.push(SEQ_TANS);
    huff_write_lens(out, &lens);
    SEQ_TANS
}

#[derive(Clone, Copy)]
struct FastTok {
    cmd: u8,
    ofc: u8,
    llc: u8,
    mlc: u8,
    ll_eb_v: u32,
    ml_eb_v: u32,
    of_eb_v: u32,
}

fn read_huff_seq_table_map<T: Copy>(
    data: &[u8],
    pos: &mut usize,
    alpha: usize,
    lut: &mut [T; HUFF_SEQ_LUT],
    valid: &mut bool,
    map: impl Fn(u8, u8) -> T,
) -> Result<(u8, u8), String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated huff seq mode".to_string())?;
    *pos += 1;
    match mode {
        SEQ_EMPTY => {
            *valid = false;
            Ok((SEQ_EMPTY, 0))
        }
        SEQ_CONST => {
            let s = *data.get(*pos).ok_or_else(|| "truncated huff seq const".to_string())?;
            *pos += 1;
            if s as usize >= alpha {
                return Err("huff seq const out of range".to_string());
            }
            *valid = false;
            lut.fill(map(s, 0));
            Ok((SEQ_CONST, s))
        }
        SEQ_TANS => {
            let mut lens = [0u8; 256];
            let max = huff_read_lens_max(data, pos, HUFF_SEQ_MAX_BITS, &mut lens)?;
            if lens[alpha..].iter().any(|&l| l > 0) {
                return Err("huff seq symbol out of range".to_string());
            }
            huff_fill_lut10_map(&lens, max, lut, map);
            *valid = true;
            Ok((SEQ_TANS, 0))
        }
        SEQ_REPEAT => {
            if !*valid {
                return Err("missing repeated huff seq table".to_string());
            }
            Ok((SEQ_TANS, 0))
        }
        _ => Err(format!("invalid huff seq mode {mode}")),
    }
}

#[inline(always)]
fn pack_hcmd(cmd: u8, clen: u8) -> u32 {
    let lcl = (cmd >> 4) as usize;
    let mcl = (cmd & 15) as usize;
    let (lb, leb) = if lcl == CMD_ESC as usize {
        (0xFFu32, 0u32)
    } else {
        (LL_CLASS[lcl].0, LL_CLASS[lcl].1 as u32)
    };
    let (mb, meb) = if mcl == CMD_ESC as usize {
        (0xFFu32, 0u32)
    } else {
        (ML_CLASS[mcl].0, ML_CLASS[mcl].1 as u32)
    };
    let cl = clen as u32;
    lb | (mb << 8) | (cl << 16) | (leb << 20) | (meb << 23) | ((cl + leb + meb) << 26)
}

#[inline(always)]
fn pack_hesc(sym: u8, len: u8, base_tab: &[(u32, u8)], max_eb: u8) -> u64 {
    match base_tab.get(sym as usize) {
        Some(&(b, eb)) if eb <= max_eb => (b as u64) | ((len as u64) << 32) | ((eb as u64) << 40),
        _ => (0xFEu64) << 40,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OfEnt {
    base: u32,
    eb: u8,
    len: u8,
    _pad: u16,
}

#[inline(always)]
fn pack_hof(ofc: u8, len: u8, of_base: &[(u32, u8)]) -> OfEnt {
    let (base, eb) = if ofc < OF_REPS as u8 {
        (ofc as u32, 0xFFu8)
    } else if let Some(&(bb, be)) = of_base.get(ofc as usize) {
        if be <= 27 && bb < (1u32 << 27) {
            (bb, be)
        } else {
            (u32::MAX, 0xFEu8)
        }
    } else {
        (u32::MAX, 0xFEu8)
    };
    OfEnt { base, eb, len, _pad: 0 }
}

#[inline(always)]
fn gather_lits_sub<const SUB: bool>(
    data: &[u8],
    lits: &mut [u8],
    subs: &mut [u8],
    nl: &mut usize,
    a: usize,
    b: usize,
    r0: usize,
) {
    let len = b - a;
    if len == 0 {
        return;
    }
    let nl0 = *nl;
    lits[nl0..nl0 + len].copy_from_slice(&data[a..b]);
    if SUB {
        if a >= r0 && r0 >= 16 {
            let mut k = 0usize;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            // SAFETY: `a >= r0`, `b = a + len <= data.len()`, `nl0 + len <= subs.len()`, and `k + 16 <= len`.
            unsafe {
                use core::arch::aarch64::{vld1q_u8, vst1q_u8, vsubq_u8};
                let dp = data.as_ptr().add(a);
                let rp = data.as_ptr().add(a - r0);
                let sp = subs.as_mut_ptr().add(nl0);
                while k + 16 <= len {
                    vst1q_u8(sp.add(k), vsubq_u8(vld1q_u8(dp.add(k)), vld1q_u8(rp.add(k))));
                    k += 16;
                }
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            while k + 16 <= len {
                for i in 0..16 {
                    subs[nl0 + k + i] = data[a + k + i].wrapping_sub(data[a - r0 + k + i]);
                }
                k += 16;
            }
            while k < len {
                subs[nl0 + k] = data[a + k].wrapping_sub(data[a - r0 + k]);
                k += 1;
            }
        } else {
            for k in 0..len {
                let q = a + k;
                let m = if q >= r0 { data[q - r0] } else { 0 };
                subs[nl0 + k] = data[q].wrapping_sub(m);
            }
        }
    }
    *nl = nl0 + len;
}

#[inline(always)]
fn huff_o0_est_bits(h: &[u32; 256], n: usize) -> usize {
    if n < 32 {
        return n * 8;
    }
    estimate_o0_bytes(h, n) * 8
}

// Compact 4-byte sequence token: `cmd | (llc << 8) | (mlc << 16) | (ofc << 24)`.
// Extra bits are emitted directly forward into `sext` during the same pass!

fn read_seq_table(
    data: &[u8],
    pos: &mut usize,
    alpha: usize,
    dec: &mut TansDec,
) -> Result<(u8, u8, bool), String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated seq table mode".to_string())?;
    *pos += 1;
    match mode {
        SEQ_EMPTY => Ok((SEQ_EMPTY, 0, false)),
        SEQ_CONST => {
            let s = *data.get(*pos).ok_or_else(|| "truncated seq const".to_string())?;
            *pos += 1;
            if s as usize >= alpha {
                return Err("seq const out of range".to_string());
            }
            dec.log = 0;
            Ok((SEQ_CONST, s, true))
        }
        SEQ_TANS => {
            let mut norm = [0u16; 256];
            let tlog = read_tans_norm(data, pos, alpha, &mut norm)?;
            dec.build(&norm, alpha, tlog)?;
            Ok((SEQ_TANS, 0, true))
        }
        SEQ_REPEAT => {
            if dec.log == 0 {
                return Err("missing repeated seq table".to_string());
            }
            Ok((SEQ_TANS, 0, false))
        }
        _ => Err(format!("invalid seq table mode {mode}")),
    }
}

#[inline(always)]
fn pack_cmd_entry(cmd: u8, nb: u8, next_base: u16) -> u64 {
    let lcl = (cmd >> 4) as usize;
    let mcl = (cmd & 15) as usize;
    let (lb, leb) = if lcl == CMD_ESC as usize { (0xFFu64, 0u64) } else { (LL_CLASS[lcl].0 as u64, LL_CLASS[lcl].1 as u64) };
    let (mb, meb) = if mcl == CMD_ESC as usize { (0xFFu64, 0u64) } else { (ML_CLASS[mcl].0 as u64, ML_CLASS[mcl].1 as u64) };
    lb | (mb << 8) | (leb << 16) | (meb << 20) | ((nb as u64) << 24) | ((next_base as u64) << 32)
}

#[inline(always)]
fn pack_of_entry(ofc: u8, nb: u8, next_base: u16, of_base: &[(u32, u8)]) -> u64 {
    let (b, eb) = if ofc < OF_REPS as u8 {
        (ofc as u64, 0xFFu64)
    } else if let Some(&(bb, be)) = of_base.get(ofc as usize) {
        (bb as u64, be as u64)
    } else {
        (u32::MAX as u64, 0xFEu64)
    };
    b | (eb << 32) | ((nb as u64) << 40) | ((next_base as u64) << 48)
}

pub struct FastEncoder {
    opts: V7Options,
    tables: DFast2Tables,
    reps: [u32; 3],
    lits: Vec<u8>,
    subs: Vec<u8>,
    lit_sec: Vec<u8>,
    toks: Vec<FastTok>,
    entropy: EntropyScratch,
    rwa: RawBitWriter,
    rwb: RawBitWriter,
    rwc: RawBitWriter,
    prev_huff_lens: Option<[u8; 256]>,
    ph_cmd: PrevHuffTab,
    ph_ll: PrevHuffTab,
    ph_ml: PrevHuffTab,
    ph_of: PrevHuffTab,
    ph_al: PrevHuffTab,
}

#[inline(never)]
fn handle_sub_lit(
    data: &[u8],
    lits: &mut [u8],
    subs: &mut [u8],
    nl: usize,
    a: usize,
    b: usize,
    r0: usize,
    sub_mode: &mut u8,
) {
    let mut n2 = nl;
    gather_lits_sub::<true>(data, lits, subs, &mut n2, a, b, r0);
    if *sub_mode == 0 && n2 >= 4096 {
        let (mut hl_s, mut hs_s) = ([0u32; 256], [0u32; 256]);
        byte_hist(&lits[..n2], &mut hl_s);
        byte_hist(&subs[..n2], &mut hs_s);
        let cs_s = huff_o0_est_bits(&hs_s, n2);
        let cl_s = huff_o0_est_bits(&hl_s, n2);
        *sub_mode = if cs_s + cs_s / 40 < cl_s { 1 } else { 2 };
    }
}

#[inline(never)]
fn pack_fast_tok(
    ll_u: u32,
    ml_u: u32,
    d: u32,
    r: &mut [u32; 3],
    hcmd: &mut [u32; CMD_ALPHA],
    hll: &mut [u32; LL_ALPHA],
    hml: &mut [u32; ML_ALPHA],
    hof: &mut [u32; OF_ALPHA],
    hal: &mut [u32; AL_ALPHA],
    al_tot: &mut usize,
    long_hits: &mut usize,
) -> FastTok {
    let (lcl, llv, lleb) = if ll_u < 12 {
        (ll_u, 0u32, 0u32)
    } else if ll_u < 64 {
        const LL_T: [(u8, u8, u8); 52] = {
            let mut t = [(0u8, 0u8, 0u8); 52];
            let mut i = 12usize;
            while i < 64 {
                t[i - 12] = if i < 16 { (12, 12, 2) } else if i < 32 { (13, 16, 4) } else { (14, 32, 5) };
                i += 1;
            }
            t
        };
        let (cl, base, eb) = LL_T[(ll_u - 12) as usize];
        (cl as u32, ll_u - base as u32, eb as u32)
    } else {
        (CMD_ESC, 0, 0)
    };
    let (llc, ll_eb_v) = if lcl == CMD_ESC {
        let (c, eb, v) = bucket_code(ll_u, LL_DIRECT);
        hll[c as usize] += 1;
        (c as u8, ((eb as u32) << 27) | v)
    } else {
        (0xFFu8, (lleb << 27) | llv)
    };
    let (mcl, mlv, mleb) = if ml_u < 15 {
        (ml_u - 3, 0u32, 0u32)
    } else if ml_u < 29 {
        let (cl, base, eb) = if ml_u < 17 { (12u32, 15u32, 1u32) } else if ml_u < 21 { (13, 17, 2) } else { (14, 21, 3) };
        (cl, ml_u - base, eb)
    } else {
        (CMD_ESC, 0, 0)
    };
    let (mlc, ml_eb_v) = if mcl == CMD_ESC {
        let (c, eb, v) = bucket_code(ml_u - MIN_MATCH, ML_DIRECT);
        hml[c as usize] += 1;
        (c as u8, ((eb as u32) << 27) | v)
    } else {
        (0xFFu8, (mleb << 27) | mlv)
    };
    let cmd = ((lcl << 4) | mcl) as u8;
    hcmd[cmd as usize] += 1;

    let (ofc, of_eb_v) = if d == r[0] {
        (0u8, 0u32)
    } else if d == r[1] {
        *r = [r[1], r[0], r[2]];
        (1u8, 0u32)
    } else if d == r[2] {
        *r = [r[2], r[0], r[1]];
        (2u8, 0u32)
    } else {
        *r = [d, r[0], r[1]];
        let (c, eb, v) = bucket_code(d - 1, OF_DIRECT);
        if eb >= ALIGN_BITS as u8 {
            hal[(v & 15) as usize] += 1;
            *al_tot += 1;
        }
        ((c + OF_REPS) as u8, ((eb as u32) << 27) | v)
    };
    if d > 4096 {
        *long_hits += 1;
    }
    hof[ofc as usize] += 1;
    FastTok { cmd, ofc, llc, mlc, ll_eb_v, ml_eb_v, of_eb_v }
}

impl FastEncoder {
    pub fn new(opts: V7Options) -> Self {
        Self {
            opts,
            tables: DFast2Tables::for_level_size(opts.level, 256 << 10, opts.window_log),
            reps: [1, 4, 8],
            lits: Vec::with_capacity(FAST_BLOCK_MAX + 32),
            subs: Vec::with_capacity(FAST_BLOCK_MAX + 32),
            lit_sec: Vec::with_capacity(FAST_BLOCK_MAX + 128),
            toks: Vec::with_capacity(FAST_BLOCK_MAX / 8),
            entropy: EntropyScratch::default(),
            rwa: RawBitWriter::new(FAST_BLOCK_MAX / 2),
            rwb: RawBitWriter::new(FAST_BLOCK_MAX / 4),
            rwc: RawBitWriter::new(FAST_BLOCK_MAX / 2),
            prev_huff_lens: None,
            ph_cmd: PrevHuffTab::new(),
            ph_ll: PrevHuffTab::new(),
            ph_ml: PrevHuffTab::new(),
            ph_of: PrevHuffTab::new(),
            ph_al: PrevHuffTab::new(),
        }
    }

    fn reset_prev_tables(&mut self) {
        self.ph_cmd.valid = false;
        self.ph_ll.valid = false;
        self.ph_ml.valid = false;
        self.ph_of.valid = false;
        self.ph_al.valid = false;
    }

    pub fn encode_all(&mut self, data: &[u8], out: &mut Vec<u8>) {
        if data.is_empty() {
            write_raw_block(out, &[], true);
            return;
        }
        self.tables = DFast2Tables::for_level_size(self.opts.level, data.len(), self.opts.window_log);
        let window = 1usize << self.opts.window_log;
        self.tables.prepare(data.len(), window);
        self.reps = [1, 4, 8];
        self.prev_huff_lens = None;
        self.reset_prev_tables();

        let mut bs = 0usize;
        let mut block_body = Vec::with_capacity(FAST_BLOCK_MAX + 64);
        while bs < data.len() {
            let be = (bs + FAST_BLOCK_MAX).min(data.len());
            let last = be == data.len();
            let raw = &data[bs..be];
            if let Some(b) = is_uniform(raw) {
                write_rle_block(out, raw.len(), b, last);
                bs = be;
                continue;
            }
            block_body.clear();
            let saved_reps = self.reps;
            let saved_huff = self.prev_huff_lens;
            if self.encode_block(data, bs, be, window, true, &mut block_body)
                && block_body.len() < raw.len()
            {
                write_block(out, TransformId::LzFast, last, &block_body);
            } else {
                self.reps = saved_reps;
                self.prev_huff_lens = saved_huff;
                self.reset_prev_tables();
                write_raw_block(out, raw, last);
            }
            bs = be;
        }
    }

    pub fn encode_streaming_chunk(&mut self, chunk: &[u8], last: bool, out: &mut Vec<u8>) {
        // Standalone match window per chunk for bounded encoder memory; preserve `self.reps`
        // so encoder and decoder stay in exact sync across consecutive streaming chunks.
        let window = 1usize << self.opts.window_log;
        self.tables.prepare(chunk.len(), window);
        self.prev_huff_lens = None;
        self.reset_prev_tables();
        let saved_reps = self.reps;
        let mut body = Vec::with_capacity(chunk.len() + 64);
        if self.encode_block(chunk, 0, chunk.len(), window, false, &mut body)
            && body.len() < chunk.len()
        {
            write_block(out, TransformId::LzFast, last, &body);
        } else {
            self.reps = saved_reps;
            self.reset_prev_tables();
            write_raw_block(out, chunk, last);
        }
    }

    fn encode_block(
        &mut self,
        data: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        allow_sub: bool,
        out: &mut Vec<u8>,
    ) -> bool {
        let raw_len = be - bs;
        if self.lits.len() < raw_len + 32 {
            self.lits.resize(raw_len + 32, 0);
        }
        // `sub_mode`: 0 = sampling first 4 KiB of literals inline, 1 = committed sub_lits, 2 = off.
        let mut sub_mode: u8 = if allow_sub && raw_len >= 4096 { 0 } else { 2 };
        if sub_mode == 0 && self.subs.len() < raw_len + 32 {
            self.subs.resize(raw_len + 32, 0);
        }
        let mut hcmd = [0u32; CMD_ALPHA];
        let mut hll = [0u32; LL_ALPHA];
        let mut hml = [0u32; ML_ALPHA];
        let mut hof = [0u32; OF_ALPHA];
        let mut hal = [0u32; AL_ALPHA];
        let mut al_tot = 0usize;
        let mut long_hits = 0usize;
        let mut nl = 0usize;
        let mut last_end = bs;
        let mut r = self.reps;
        let data_len = data.len();
        let data_ptr = data.as_ptr();
        let lits_ptr = self.lits.as_mut_ptr();
        let subs_buf = &mut self.subs;
        self.toks.clear();
        self.toks.reserve(raw_len / 3 + 16);
        let toks_vec = &mut self.toks;

        // Single fused pass with cold outlined `handle_sub_lit` / `pack_fast_tok` so
        // `DFast2Tables::parse_fused` keeps `hl`/`hs`/`base`/`rep0`/`rep1`/`il1` in registers!
        let (matched, _mf_reps) = self.tables.parse_fused(data, bs, be, window, self.reps, |a, ll_u, ml_u, d| {
            let ll = ll_u as usize;
            let b = a + ll;
            if ll > 0 {
                if sub_mode < 2 {
                    handle_sub_lit(data, &mut self.lits, subs_buf, nl, a, b, r[0] as usize, &mut sub_mode);
                } else {
                    // SAFETY: `self.lits.len() >= raw_len + 32`, `nl + ll <= raw_len`, and `a + 16 <= data_len` checked.
                    unsafe {
                        if ll <= 16 && a + 16 <= data_len {
                            core::ptr::copy_nonoverlapping(data_ptr.add(a), lits_ptr.add(nl), 16);
                        } else {
                            core::ptr::copy_nonoverlapping(data_ptr.add(a), lits_ptr.add(nl), ll);
                        }
                    }
                }
                nl += ll;
            }
            last_end = b + ml_u as usize;
            let tok = pack_fast_tok(
                ll_u,
                ml_u,
                d,
                &mut r,
                &mut hcmd,
                &mut hll,
                &mut hml,
                &mut hof,
                &mut hal,
                &mut al_tot,
                &mut long_hits,
            );
            toks_vec.push(tok);
        });

        let mut h_lit = [0u32; 256];
        let mut use_sub = false;
        let end_reps = r;
        if self.toks.len() < 2 || matched * 100 < raw_len * 2 {
            byte_hist(&data[bs..be], &mut h_lit);
            let est = estimate_o0_bytes(&h_lit, raw_len);
            if est + 32 >= raw_len {
                return false;
            }
            self.toks.clear();
            self.lits[..raw_len].copy_from_slice(&data[bs..be]);
            nl = raw_len;
        } else {
            if last_end < be {
                let tail = be - last_end;
                if sub_mode < 2 {
                    let mut n2 = nl;
                    gather_lits_sub::<true>(data, &mut self.lits, &mut self.subs, &mut n2, last_end, be, r[0] as usize);
                } else {
                    self.lits[nl..nl + tail].copy_from_slice(&data[last_end..be]);
                }
                nl += tail;
            }
            byte_hist(&self.lits[..nl], &mut h_lit);
            if sub_mode < 2 && nl >= 64 {
                let mut h_sub = [0u32; 256];
                byte_hist(&self.subs[..nl], &mut h_sub);
                let cs = huff_o0_est_bits(&h_sub, nl);
                let cl = huff_o0_est_bits(&h_lit, nl);
                if cs + cs / 40 < cl {
                    use_sub = true;
                    h_lit = h_sub;
                }
            }
        }
        write_varint(out, raw_len as u64);

        // Encode literals: optional `lmode = 5` (`sub_lits` wrapper) + RAW / RLE / HUFF4 / TANS4.
        write_varint(out, nl as u64);
        if nl > 0 {
            let lit_src = if use_sub { &self.subs[..nl] } else { &self.lits[..nl] };
            if use_sub {
                out.push(5);
            }
            let mut active = 0usize;
            let mut sole = 0u8;
            for (s, &c) in h_lit.iter().enumerate() {
                if c > 0 {
                    active += 1;
                    sole = s as u8;
                }
            }
            if active == 1 {
                out.push(1);
                out.push(sole);
            } else if nl < 32 {
                out.push(0);
                out.extend_from_slice(lit_src);
            } else {
                let mut lens = [0u8; 256];
                huff_build_lengths(&h_lit, &mut lens);
                let h_bits: u64 = (0..256).map(|s| h_lit[s] as u64 * lens[s] as u64).sum();
                let h_est = h_bits as usize / 8 + 16;
                let est_o0 = estimate_o0_bytes(&h_lit, nl);
                if h_est >= nl && est_o0 + 16 >= nl {
                    out.push(0);
                    out.extend_from_slice(lit_src);
                } else if est_o0 + nl / 28 < h_est && nl >= 2048 {
                    self.lit_sec.clear();
                    encode_tans4_into(lit_src, 10, &mut self.entropy, &mut self.lit_sec);
                    if self.lit_sec.len() < nl {
                        out.push(3);
                        write_varint(out, self.lit_sec.len() as u64);
                        out.extend_from_slice(&self.lit_sec);
                    } else {
                        out.push(0);
                        out.extend_from_slice(lit_src);
                    }
                } else {
                    self.lit_sec.clear();
                    let mut use_rep = false;
                    if let Some(prev) = &self.prev_huff_lens {
                        let mut pb = 0u64;
                        let mut ok = true;
                        for s in 0..256 {
                            if h_lit[s] > 0 {
                                if prev[s] == 0 {
                                    ok = false;
                                    break;
                                }
                                pb += h_lit[s] as u64 * prev[s] as u64;
                            }
                        }
                        if ok && pb <= h_bits + 256 * 4 {
                            use_rep = true;
                        }
                    }
                    if use_rep {
                        let prev = self.prev_huff_lens.unwrap();
                        huff4_encode(lit_src, &prev, false, &mut self.entropy.huff_buf, &mut self.lit_sec);
                    } else {
                        huff4_encode(lit_src, &lens, true, &mut self.entropy.huff_buf, &mut self.lit_sec);
                    }
                    if self.lit_sec.len() >= nl {
                        out.push(0);
                        out.extend_from_slice(lit_src);
                    } else {
                        let mode = if use_rep { 4u8 } else { 2u8 };
                        out.push(mode);
                        write_varint(out, self.lit_sec.len() as u64);
                        out.extend_from_slice(&self.lit_sec);
                        if mode == 2 {
                            self.prev_huff_lens = Some(lens);
                        }
                    }
                }
            }
        }

        let nseq = self.toks.len();
        write_varint(out, nseq as u64);
        if nseq == 0 {
            return out.len() < raw_len;
        }
        self.reps = end_reps;

        let mut use_al = false;
        let mut al_lens = [0u8; 256];
        if al_tot >= 64 {
            let mut hal256 = [0u32; 256];
            for s in 0..AL_ALPHA {
                hal256[s] = hal[s];
            }
            huff_build_lengths_max(&hal256, HUFF_SEQ_MAX_BITS, &mut al_lens);
            let bits: u64 = (0..AL_ALPHA).map(|s| hal[s] as u64 * al_lens[s] as u64).sum();
            use_al = bits + 128 < (al_tot as u64) * 4;
        }
        let pf_hint = long_hits * 100 >= nseq * 40;
        let mut flags = 0u8;
        if use_al {
            flags |= HUFF_FLAG_AL;
        }
        if pf_hint {
            flags |= HUFF_FLAG_PF;
        }

        out.push(SEQ_HUFF_SENTINEL);
        out.push(flags);

        let mut ec_cmd = [0u32; 256];
        let mut ec_ll = [0u32; 256];
        let mut ec_ml = [0u32; 256];
        let mut ec_of = [0u32; 256];
        let mut ec_al = [0u32; 256];
        let _ = write_huff_seq_table(out, &hcmd, CMD_ALPHA, &mut self.ph_cmd, &mut ec_cmd);
        let _ = write_huff_seq_table(out, &hll, LL_ALPHA, &mut self.ph_ll, &mut ec_ll);
        let _ = write_huff_seq_table(out, &hml, ML_ALPHA, &mut self.ph_ml, &mut ec_ml);
        let _ = write_huff_seq_table(out, &hof, OF_ALPHA, &mut self.ph_of, &mut ec_of);
        if use_al {
            let _ = write_huff_seq_table(out, &hal, AL_ALPHA, &mut self.ph_al, &mut ec_al);
        }

        // Fast flat emit pass over `self.toks` into 3 forward LSB-first bitstreams.
        let rcap = nseq * 8 + 64;
        let mut ca = self.rwa.begin(rcap);
        let mut cb = self.rwb.begin(rcap);
        let mut cc = self.rwc.begin(rcap);
        if use_al {
            for t in &self.toks {
                // Pack cmd + ll_raw + ml_raw into a single `put`, avoiding per-field flush branches.
                let e = ec_cmd[t.cmd as usize];
                let mut abits = (e & 0xFFFF) as u64;
                let mut an = e >> 16;
                let ll_eb = t.ll_eb_v >> 27;
                let ml_eb = t.ml_eb_v >> 27;
                if t.llc == 0xFF {
                    abits |= ((t.ll_eb_v & 0x07FF_FFFF) as u64) << an;
                    an += ll_eb;
                }
                if t.mlc == 0xFF {
                    abits |= ((t.ml_eb_v & 0x07FF_FFFF) as u64) << an;
                    an += ml_eb;
                }
                ca.put(abits, an);
                if t.llc != 0xFF {
                    let le = ec_ll[t.llc as usize];
                    let ln = le >> 16;
                    ca.put(((le & 0xFFFF) as u64) | (((t.ll_eb_v & 0x07FF_FFFF) as u64) << ln), ln + ll_eb);
                }
                if t.mlc != 0xFF {
                    let me = ec_ml[t.mlc as usize];
                    let mn = me >> 16;
                    cb.put(((me & 0xFFFF) as u64) | (((t.ml_eb_v & 0x07FF_FFFF) as u64) << mn), mn + ml_eb);
                }
                let oe = ec_of[t.ofc as usize];
                let on = oe >> 16;
                if t.ofc >= OF_REPS as u8 {
                    let eb = t.of_eb_v >> 27;
                    let v = t.of_eb_v & 0x07FF_FFFF;
                    if eb >= ALIGN_BITS {
                        let k = eb - ALIGN_BITS;
                        cc.put(((oe & 0xFFFF) as u64) | (((v >> ALIGN_BITS) as u64) << on), on + k);
                        cb.put_code(ec_al[(v & 15) as usize]);
                    } else {
                        cc.put(((oe & 0xFFFF) as u64) | ((v as u64) << on), on + eb);
                    }
                } else {
                    cc.put((oe & 0xFFFF) as u64, on);
                }
            }
        } else {
            for t in &self.toks {
                let e = ec_cmd[t.cmd as usize];
                let mut abits = (e & 0xFFFF) as u64;
                let mut an = e >> 16;
                let ll_eb = t.ll_eb_v >> 27;
                let ml_eb = t.ml_eb_v >> 27;
                if t.llc == 0xFF {
                    abits |= ((t.ll_eb_v & 0x07FF_FFFF) as u64) << an;
                    an += ll_eb;
                }
                if t.mlc == 0xFF {
                    abits |= ((t.ml_eb_v & 0x07FF_FFFF) as u64) << an;
                    an += ml_eb;
                }
                ca.put(abits, an);
                if t.llc != 0xFF {
                    let le = ec_ll[t.llc as usize];
                    let ln = le >> 16;
                    ca.put(((le & 0xFFFF) as u64) | (((t.ll_eb_v & 0x07FF_FFFF) as u64) << ln), ln + ll_eb);
                }
                if t.mlc != 0xFF {
                    let me = ec_ml[t.mlc as usize];
                    let mn = me >> 16;
                    cb.put(((me & 0xFFFF) as u64) | (((t.ml_eb_v & 0x07FF_FFFF) as u64) << mn), mn + ml_eb);
                }
                let oe = ec_of[t.ofc as usize];
                let on = oe >> 16;
                if t.ofc >= OF_REPS as u8 {
                    let eb = t.of_eb_v >> 27;
                    cc.put(((oe & 0xFFFF) as u64) | (((t.of_eb_v & 0x07FF_FFFF) as u64) << on), on + eb);
                } else {
                    cc.put((oe & 0xFFFF) as u64, on);
                }
            }
        }
        self.rwa.finish(ca);
        self.rwb.finish(cb);
        self.rwc.finish(cc);

        write_varint(out, self.rwa.buf.len() as u64);
        write_varint(out, self.rwb.buf.len() as u64);
        out.extend_from_slice(&self.rwa.buf);
        out.extend_from_slice(&self.rwb.buf);
        out.extend_from_slice(&self.rwc.buf);
        out.len() < raw_len
    }
}

pub struct FastDecoder {
    reps: [u32; 3],
    lits: Vec<u8>,
    huff_lut: Box<[u16; HUFF_LUT_LEN]>,
    huff_bits: Option<u32>,
    tans_tmp: TansDec,
    t_cmd: TansDec,
    t_ll: TansDec,
    t_ml: TansDec,
    t_of: TansDec,
    cmd_fused: Box<[u64; 256]>,
    of_fused: Box<[u64; 256]>,
    hcmd_lut: Box<[u32; HUFF_SEQ_LUT]>,
    hll_lut: Box<[u64; HUFF_SEQ_LUT]>,
    hml_lut: Box<[u64; HUFF_SEQ_LUT]>,
    hof_lut: Box<[OfEnt; HUFF_SEQ_LUT]>,
    hal_lut: Box<[u16; HUFF_SEQ_LUT]>,
    h_valid: [bool; 5],
    ll_base: Vec<(u32, u8)>,
    ml_base: Vec<(u32, u8)>,
    of_base: Vec<(u32, u8)>,
}

impl Default for FastDecoder {
    fn default() -> Self {
        let mut of_base = vec![(0u32, 0u8); OF_REPS as usize];
        of_base.extend(build_base_tab(OF_DIRECT, OF_ALPHA - OF_REPS as usize));
        Self {
            reps: [1, 4, 8],
            lits: Vec::new(),
            huff_lut: Box::new([0u16; HUFF_LUT_LEN]),
            huff_bits: None,
            tans_tmp: TansDec::default(),
            t_cmd: TansDec::default(),
            t_ll: TansDec::default(),
            t_ml: TansDec::default(),
            t_of: TansDec::default(),
            cmd_fused: Box::new([0u64; 256]),
            of_fused: Box::new([0u64; 256]),
            hcmd_lut: Box::new([0u32; HUFF_SEQ_LUT]),
            hll_lut: Box::new([0u64; HUFF_SEQ_LUT]),
            hml_lut: Box::new([0u64; HUFF_SEQ_LUT]),
            hof_lut: Box::new([OfEnt { base: 0, eb: 0, len: 0, _pad: 0 }; HUFF_SEQ_LUT]),
            hal_lut: Box::new([0u16; HUFF_SEQ_LUT]),
            h_valid: [false; 5],
            ll_base: build_base_tab(LL_DIRECT, LL_ALPHA),
            ml_base: build_base_tab(ML_DIRECT, ML_ALPHA),
            of_base,
        }
    }
}

impl FastDecoder {
    #[allow(dead_code)]
    pub fn reset_state(&mut self) {
        self.reps = [1, 4, 8];
        self.huff_bits = None;
        self.h_valid = [false; 5];
        self.t_cmd.log = 0;
        self.t_ll.log = 0;
        self.t_ml.log = 0;
        self.t_of.log = 0;
    }

    pub fn decode_block(
        &mut self,
        body: &[u8],
        out: &mut Vec<u8>,
        window: usize,
        budget: usize,
    ) -> Result<(), String> {
        let mut pos = 0usize;
        let raw_len = usize::try_from(read_varint(body, &mut pos)?)
            .map_err(|_| "fast raw_len overflow".to_string())?;
        if raw_len > BLOCK_RAW_MAX || raw_len > budget {
            return Err("fast block exceeds output budget".to_string());
        }
        let nl = usize::try_from(read_varint(body, &mut pos)?)
            .map_err(|_| "fast nlit overflow".to_string())?;
        if nl > raw_len {
            return Err("fast nlit exceeds raw_len".to_string());
        }
        if self.lits.len() < raw_len + 32 {
            self.lits.resize(raw_len + 32, 0);
        }
        let mut use_sub = false;
        if nl > 0 {
            let mut lmode = *body.get(pos).ok_or_else(|| "truncated fast lit mode".to_string())?;
            pos += 1;
            if lmode == 5 {
                use_sub = true;
                lmode = *body.get(pos).ok_or_else(|| "truncated fast sub lit mode".to_string())?;
                pos += 1;
                if lmode == 5 {
                    return Err("nested fast sub lit mode".to_string());
                }
            }
            match lmode {
                0 => {
                    let end = pos.checked_add(nl).ok_or_else(|| "fast raw lit overflow".to_string())?;
                    let s = body.get(pos..end).ok_or_else(|| "truncated fast raw lits".to_string())?;
                    self.lits[..nl].copy_from_slice(s);
                    pos = end;
                }
                1 => {
                    let b = *body.get(pos).ok_or_else(|| "truncated fast rle lit".to_string())?;
                    pos += 1;
                    self.lits[..nl].fill(b);
                }
                2 => {
                    let sec = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "lit sec overflow".to_string())?;
                    let end = pos.checked_add(sec).filter(|&e| e <= body.len()).ok_or_else(|| "truncated lit sec".to_string())?;
                    let slice = &body[pos..end];
                    pos = end;
                    let mut sp = 0;
                    let mut lens = [0u8; 256];
                    let bits = huff_read_lens(slice, &mut sp, &mut lens)?;
                    huff_fill_lut(&lens, bits, &mut self.huff_lut);
                    self.huff_bits = Some(bits);
                    huff4_decode(&slice[sp..], nl, &self.huff_lut, bits, &mut self.lits[..nl])?;
                }
                3 => {
                    let sec = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "lit sec overflow".to_string())?;
                    let end = pos.checked_add(sec).filter(|&e| e <= body.len()).ok_or_else(|| "truncated lit sec".to_string())?;
                    decode_tans4_into(&body[pos..end], nl, &mut self.tans_tmp, &mut self.lits[..nl])?;
                    pos = end;
                }
                4 => {
                    let bits = self.huff_bits.ok_or_else(|| "missing repeated huff table".to_string())?;
                    let sec = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "lit sec overflow".to_string())?;
                    let end = pos.checked_add(sec).filter(|&e| e <= body.len()).ok_or_else(|| "truncated lit sec".to_string())?;
                    huff4_decode(&body[pos..end], nl, &self.huff_lut, bits, &mut self.lits[..nl])?;
                    pos = end;
                }
                _ => return Err(format!("invalid fast lit mode {lmode}")),
            }
        }

        let nseq = usize::try_from(read_varint(body, &mut pos)?)
            .map_err(|_| "fast nseq overflow".to_string())?;
        let base_out = out.len();
        if nseq == 0 {
            if nl != raw_len {
                return Err("fast literal-only length mismatch".to_string());
            }
            if use_sub {
                let r0 = self.reps[0] as usize;
                out.reserve(nl);
                for k in 0..nl {
                    let m = if base_out + k >= r0 { out[base_out + k - r0] } else { 0 };
                    out.push(self.lits[k].wrapping_add(m));
                }
            } else {
                out.extend_from_slice(&self.lits[..nl]);
            }
            return Ok(());
        }

        let tag = *body.get(pos).ok_or_else(|| "truncated fast seq mode".to_string())?;
        if tag == SEQ_HUFF_SENTINEL {
            pos += 1;
            return self.decode_huff_seqs(body, pos, out, base_out, raw_len, nl, nseq, window, use_sub);
        }

        let (mcmd, c_cmd, chg_cmd) = read_seq_table(body, &mut pos, CMD_ALPHA, &mut self.t_cmd)?;
        let (mll, c_ll, _) = read_seq_table(body, &mut pos, LL_ALPHA, &mut self.t_ll)?;
        let (mml, c_ml, _) = read_seq_table(body, &mut pos, ML_ALPHA, &mut self.t_ml)?;
        let (mof, c_of, chg_of) = read_seq_table(body, &mut pos, OF_ALPHA, &mut self.t_of)?;
        if mcmd == SEQ_EMPTY || mof == SEQ_EMPTY {
            return Err("empty cmd/of table with nseq > 0".to_string());
        }
        if mcmd == SEQ_TANS && self.t_cmd.log > 8 {
            return Err("cmd table_log > 8".to_string());
        }
        if mll == SEQ_TANS && self.t_ll.log > 7 {
            return Err("ll table_log > 7".to_string());
        }
        if mml == SEQ_TANS && self.t_ml.log > 7 {
            return Err("ml table_log > 7".to_string());
        }
        if mof == SEQ_TANS && self.t_of.log > 8 {
            return Err("of table_log > 8".to_string());
        }
        if chg_cmd {
            if mcmd == SEQ_TANS {
                let m = 1usize << self.t_cmd.log;
                for i in 0..m {
                    let e = self.t_cmd.tab[i];
                    self.cmd_fused[i] = pack_cmd_entry(e as u8, ((e >> 8) & 0xFF) as u8, (e >> 16) as u16);
                }
            } else {
                self.cmd_fused[0] = pack_cmd_entry(c_cmd, 0, 0);
            }
        }
        if chg_of {
            if mof == SEQ_TANS {
                let m = 1usize << self.t_of.log;
                for i in 0..m {
                    let e = self.t_of.tab[i];
                    self.of_fused[i] = pack_of_entry(e as u8, ((e >> 8) & 0xFF) as u8, (e >> 16) as u16, &self.of_base);
                }
            } else {
                self.of_fused[0] = pack_of_entry(c_of, 0, 0, &self.of_base);
            }
        }

        let la = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "seq la overflow".to_string())?;
        let lb = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "seq lb overflow".to_string())?;
        let rest = body.len().checked_sub(pos).ok_or_else(|| "truncated seq streams".to_string())?;
        if la > rest || lb > rest - la {
            return Err("fast seq stream sizes exceed block".to_string());
        }
        let sa = &body[pos..pos + la];
        let sb = &body[pos + la..pos + la + lb];
        let sext = &body[pos + la + lb..];
        let sext_ptr = sext.as_ptr();
        let sext_len = sext.len();
        let mut eb_pos = 0usize;

        let mut bra = BwdBitReader::init(sa)?;
        let mut brb = BwdBitReader::init(sb)?;

        let mut st_ll = if mll == SEQ_TANS { self.t_ll.init_state(&mut bra) } else { 0 };
        let mut st_cmd = if mcmd == SEQ_TANS { self.t_cmd.init_state(&mut bra) } else { 0 };
        let mut st_ml = if mml == SEQ_TANS { self.t_ml.init_state(&mut brb) } else { 0 };
        let mut st_of = if mof == SEQ_TANS { self.t_of.init_state(&mut brb) } else { 0 };

        // Reserve room + 64B slack for wild copies.
        let need = base_out + raw_len;
        if out.capacity() < need + 64 {
            out.reserve(need + 64 - out.len());
        }
        let out_ptr = out.as_mut_ptr();
        let lit_ptr = self.lits.as_ptr();
        let cmd_p = self.cmd_fused.as_ptr();
        let of_p = self.of_fused.as_ptr();
        let mut op = base_out;
        let end_op = base_out + raw_len;
        let mut lp = 0usize;
        let [mut r0, mut r1, mut r2] = self.reps;

        #[inline(always)]
        fn read_eb(ptr: *const u8, len: usize, bit_pos: &mut usize, k: u32) -> u32 {
            let bp = *bit_pos;
            *bit_pos = bp.saturating_add(k as usize);
            let byte_idx = bp >> 3;
            if byte_idx.checked_add(8).is_some_and(|e| e <= len) {
                // SAFETY: byte_idx + 8 <= len checked immediately above.
                let w = unsafe { core::ptr::read_unaligned(ptr.add(byte_idx) as *const u64) }.to_le();
                ((w >> (bp & 7)) & ((1u64 << k) - 1)) as u32
            } else {
                let mut acc = 0u64;
                let n = len.saturating_sub(byte_idx).min(8);
                for i in 0..n {
                    // SAFETY: byte_idx + i < len.
                    acc |= (unsafe { *ptr.add(byte_idx + i) } as u64) << (i * 8);
                }
                ((acc >> (bp & 7)) & ((1u64 << k) - 1)) as u32
            }
        }

        for _ in 0..nseq {
            bra.refill();
            brb.refill();
            // SAFETY: st_cmd < (1 << t_cmd.log) <= 256 (or 0 for CONST); st_of similarly bounded.
            let ce = unsafe { *cmd_p.add(st_cmd) };
            let oe = unsafe { *of_p.add(st_of) };
            let c_nb = ((ce >> 24) & 0xFF) as u32;
            st_cmd = (ce >> 32) as usize + bra.read_fast(c_nb) as usize;
            let o_nb = ((oe >> 40) & 0xFF) as u32;
            st_of = (oe >> 48) as usize + brb.read_fast(o_nb) as usize;

            let lb = (ce & 0xFF) as u32;
            let mb = ((ce >> 8) & 0xFF) as u32;
            let ll = if lb != 0xFF {
                let leb = ((ce >> 16) & 0xF) as u32;
                lb as usize + read_eb(sext_ptr, sext_len, &mut eb_pos, leb) as usize
            } else {
                let lc = if mll == SEQ_TANS {
                    self.t_ll.decode_sym(&mut st_ll, &mut bra) as usize
                } else {
                    c_ll as usize
                };
                let (b, eb) = self.ll_base.get(lc).copied().ok_or_else(|| "bad ll code".to_string())?;
                b as usize + read_eb(sext_ptr, sext_len, &mut eb_pos, eb as u32) as usize
            };
            let ml = if mb != 0xFF {
                let meb = ((ce >> 20) & 0xF) as u32;
                mb as usize + read_eb(sext_ptr, sext_len, &mut eb_pos, meb) as usize
            } else {
                let mc = if mml == SEQ_TANS {
                    self.t_ml.decode_sym(&mut st_ml, &mut brb) as usize
                } else {
                    c_ml as usize
                };
                let (b, eb) = self.ml_base.get(mc).copied().ok_or_else(|| "bad ml code".to_string())?;
                MIN_MATCH as usize + b as usize + read_eb(sext_ptr, sext_len, &mut eb_pos, eb as u32) as usize
            };
            let o_eb = ((oe >> 32) & 0xFF) as u32;
            let o_base = oe as u32;
            let off: usize;
            if o_eb == 0xFF {
                // Branchless LRU rotate: 0 keeps [r0,r1,r2], 1 -> [r1,r0,r2], 2 -> [r2,r0,r1].
                let v = if o_base == 0 { r0 } else if o_base == 1 { r1 } else { r2 };
                off = v as usize;
                r2 = if o_base == 2 { r1 } else { r2 };
                r1 = if o_base == 0 { r1 } else { r0 };
                r0 = v;
            } else if o_eb >= 0xFE || o_base == u32::MAX {
                return Err("invalid offset code".to_string());
            } else {
                let extra = read_eb(sext_ptr, sext_len, &mut eb_pos, o_eb);
                let d = o_base.saturating_add(extra).saturating_add(1);
                r2 = r1;
                r1 = r0;
                r0 = d;
                off = d as usize;
            }

            if lp + ll > nl || ll + ml > end_op - op || off == 0 || off > op + ll || off > window {
                return Err("fast sequence out of bounds".to_string());
            }
            // SAFETY: out has capacity >= end_op + 64, lits has len >= nl + 32, and bounds verified above.
            unsafe {
                let d = out_ptr.add(op);
                let s = lit_ptr.add(lp);
                core::ptr::copy_nonoverlapping(s, d, 16);
                if ll > 16 {
                    let mut k = 16;
                    while k < ll {
                        core::ptr::copy_nonoverlapping(s.add(k), d.add(k), 16);
                        k += 16;
                    }
                }
                let dm = d.add(ll);
                let src = dm.sub(off);
                if off >= 16 {
                    core::ptr::copy_nonoverlapping(src, dm, 16);
                    if ml > 16 {
                        let mut k = 16;
                        while k < ml {
                            core::ptr::copy_nonoverlapping(src.add(k), dm.add(k), 16);
                            k += 16;
                        }
                    }
                } else if off >= 8 {
                    core::ptr::copy_nonoverlapping(src, dm, 8);
                    if ml > 8 {
                        let mut k = 8;
                        while k < ml {
                            core::ptr::copy_nonoverlapping(src.add(k), dm.add(k), 8);
                            k += 8;
                        }
                    }
                } else {
                    // dec32/dec64 short-offset spread (8 bytes/iter instead of 1 byte/iter!).
                    const INC: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
                    const SUB: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
                    *dm = *src;
                    *dm.add(1) = *src.add(1);
                    *dm.add(2) = *src.add(2);
                    *dm.add(3) = *src.add(3);
                    let m = src.add(INC[off]);
                    core::ptr::copy_nonoverlapping(m, dm.add(4), 4);
                    let m = m.add(8).sub(SUB[off]);
                    core::ptr::copy_nonoverlapping(m, dm.add(8), 8);
                    let mut k = 16;
                    while k < ml {
                        core::ptr::copy_nonoverlapping(m.add(k - 8), dm.add(k), 8);
                        k += 8;
                    }
                }
            }
            op += ll + ml;
            lp += ll;
        }
        if !bra.ok() || !brb.ok() {
            return Err("fast sequence bitstream overrun".to_string());
        }
        let rest_lit = nl - lp;
        if op + rest_lit != end_op {
            return Err("fast block length mismatch".to_string());
        }
        // SAFETY: out has capacity >= end_op, lits[lp..nl] is valid.
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lp), out_ptr.add(op), rest_lit);
            out.set_len(end_op);
        }
        self.reps = [r0, r1, r2];
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_huff_seqs(
        &mut self,
        body: &[u8],
        mut pos: usize,
        out: &mut Vec<u8>,
        base_out: usize,
        raw_len: usize,
        nl: usize,
        nseq: usize,
        window: usize,
        use_sub: bool,
    ) -> Result<(), String> {
        let flags = *body.get(pos).ok_or_else(|| "truncated huff seq flags".to_string())?;
        pos += 1;
        if flags & !(HUFF_FLAG_AL | HUFF_FLAG_PF) != 0 {
            return Err(format!("invalid huff seq flags {flags:#x}"));
        }
        let use_al = flags & HUFF_FLAG_AL != 0;
        let use_pf = flags & HUFF_FLAG_PF != 0;

        let (mcmd, _) = read_huff_seq_table_map(
            body,
            &mut pos,
            CMD_ALPHA,
            &mut self.hcmd_lut,
            &mut self.h_valid[0],
            pack_hcmd,
        )?;
        let ll_base = &self.ll_base;
        let (mll, _) = read_huff_seq_table_map(
            body,
            &mut pos,
            LL_ALPHA,
            &mut self.hll_lut,
            &mut self.h_valid[1],
            |sym, len| pack_hesc(sym, len, ll_base, 24),
        )?;
        let ml_base = &self.ml_base;
        let (mml, _) = read_huff_seq_table_map(
            body,
            &mut pos,
            ML_ALPHA,
            &mut self.hml_lut,
            &mut self.h_valid[2],
            |sym, len| pack_hesc(sym, len, ml_base, 24),
        )?;
        let of_base = &self.of_base;
        let (mof, _) = read_huff_seq_table_map(
            body,
            &mut pos,
            OF_ALPHA,
            &mut self.hof_lut,
            &mut self.h_valid[3],
            |sym, len| pack_hof(sym, len, of_base),
        )?;
        let (mal, _) = if use_al {
            read_huff_seq_table_map(
                body,
                &mut pos,
                AL_ALPHA,
                &mut self.hal_lut,
                &mut self.h_valid[4],
                |sym, len| (len as u16) | ((sym as u16) << 8),
            )?
        } else {
            (SEQ_EMPTY, 0)
        };
        if mcmd == SEQ_EMPTY || mof == SEQ_EMPTY || (use_al && mal == SEQ_EMPTY) {
            return Err("empty required huff seq table".to_string());
        }
        if mll == SEQ_EMPTY {
            self.hll_lut.fill(0xFEu64 << 40);
        }
        if mml == SEQ_EMPTY {
            self.hml_lut.fill(0xFEu64 << 40);
        }

        let la = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "huff la overflow".to_string())?;
        let lb = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "huff lb overflow".to_string())?;
        let rest = body.len().checked_sub(pos).ok_or_else(|| "truncated huff seq streams".to_string())?;
        if la > rest || lb > rest - la {
            return Err("huff seq stream sizes exceed block".to_string());
        }
        let sa = &body[pos..pos + la];
        let sb = &body[pos + la..pos + la + lb];
        let sc = &body[pos + la + lb..];

        let need = base_out + raw_len;
        if out.capacity() < need + 64 {
            out.reserve(need + 64 - out.len());
        }

        let mut st = HuffSeqState {
            cmd_p: self.hcmd_lut.as_ptr(),
            ll_p: self.hll_lut.as_ptr(),
            ml_p: self.hml_lut.as_ptr(),
            of_p: self.hof_lut.as_ptr(),
            al_p: self.hal_lut.as_ptr(),
            out_ptr: out.as_mut_ptr(),
            lit_ptr: self.lits.as_ptr(),
            end_op: base_out + raw_len,
            window,
            sa,
            sb,
            sc,
            nseq,
            op: base_out,
            lp: 0,
            reps: self.reps,
        };
        // SAFETY: LUTs validated (`<= 10`-bit canonical Huffman, `of_eb <= 27`, `esc_eb <= 24`),
        // `out` has capacity `>= end_op + 64`, `self.lits` has length `>= raw_len + 32` (`lp <=
        // op_now - base_out <= raw_len` inductively, verified `lp <= nl` right after), and every
        // stream read is bounds-gated by `(ab <= a_lim)` on the fast path or `peek_tail` at EOF.
        let use_pf_arch = cfg!(target_arch = "x86_64") && use_pf;
        unsafe {
            match (use_sub, use_pf_arch, use_al) {
                (false, false, false) => huff_seqs_loop::<false, false, false>(&mut st)?,
                (false, false, true) => huff_seqs_loop::<false, false, true>(&mut st)?,
                (false, true, false) => huff_seqs_loop::<false, true, false>(&mut st)?,
                (false, true, true) => huff_seqs_loop::<false, true, true>(&mut st)?,
                (true, false, false) => huff_seqs_loop::<true, false, false>(&mut st)?,
                (true, false, true) => huff_seqs_loop::<true, false, true>(&mut st)?,
                (true, true, false) => huff_seqs_loop::<true, true, false>(&mut st)?,
                (true, true, true) => huff_seqs_loop::<true, true, true>(&mut st)?,
            }
        }
        let rest_lit = nl.checked_sub(st.lp).ok_or_else(|| "fast huff nlit overrun".to_string())?;
        if st.op + rest_lit != st.end_op {
            return Err("fast huff block length mismatch".to_string());
        }
        // SAFETY: `out` has capacity >= `end_op`, `lits[lp..nl]` is valid, and `st.op + rest_lit == end_op`.
        unsafe {
            if use_sub {
                let r0 = st.reps[0] as usize;
                for k in 0..rest_lit {
                    let abs = st.op + k;
                    let m = if abs >= r0 { *st.out_ptr.add(abs - r0) } else { 0 };
                    *st.out_ptr.add(abs) = (*st.lit_ptr.add(st.lp + k)).wrapping_add(m);
                }
            } else {
                core::ptr::copy_nonoverlapping(st.lit_ptr.add(st.lp), st.out_ptr.add(st.op), rest_lit);
            }
            out.set_len(st.end_op);
        }
        self.reps = st.reps;
        Ok(())
    }
}

struct HuffSeqState<'a> {
    cmd_p: *const u32,
    ll_p: *const u64,
    ml_p: *const u64,
    of_p: *const OfEnt,
    al_p: *const u16,
    out_ptr: *mut u8,
    lit_ptr: *const u8,
    end_op: usize,
    window: usize,
    sa: &'a [u8],
    sb: &'a [u8],
    sc: &'a [u8],
    nseq: usize,
    op: usize,
    lp: usize,
    reps: [u32; 3],
}

#[inline(always)]
fn peek_tail(s: &[u8], bp: u64) -> u64 {
    let byte_idx = (bp >> 3) as usize;
    if byte_idx >= s.len() {
        return 0;
    }
    let mut acc = 0u64;
    let n = (s.len() - byte_idx).min(8);
    for i in 0..n {
        acc |= (s[byte_idx + i] as u64) << (i * 8);
    }
    acc >> (bp & 7)
}

#[inline(always)]
unsafe fn copy16(dst: *mut u8, src: *const u8) {
    core::ptr::copy_nonoverlapping(src, dst, 16);
}

#[inline(always)]
unsafe fn prefetch_l1(_ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(_ptr as *const i8);
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) _ptr, options(readonly, nostack, preserves_flags));
}

#[inline(never)]
unsafe fn huff_seqs_loop<const SUB: bool, const PF: bool, const AL: bool>(
    st: &mut HuffSeqState<'_>,
) -> Result<(), String> {
    const TM: u64 = (HUFF_SEQ_LUT - 1) as u64;
    let (cmd_p, ll_p, ml_p, of_p, al_p) = (st.cmd_p, st.ll_p, st.ml_p, st.of_p, st.al_p);
    let out_ptr = st.out_ptr;
    let end_op = st.end_op;
    let window = st.window;
    let (sa, sb, sc) = (st.sa, st.sb, st.sc);
    let (pa, pb, pc) = (sa.as_ptr(), sb.as_ptr(), sc.as_ptr());
    let mut ab = 0u64;
    let mut bb = 0u64;
    let mut cb = 0u64;
    let (a_end, b_end, c_end) = (
        (sa.len() as u64) << 3,
        (sb.len() as u64) << 3,
        (sc.len() as u64) << 3,
    );
    let has_pad = sa.len() >= 8 && sb.len() >= 8 && sc.len() >= 8;
    let (a_lim, b_lim, c_lim) = if has_pad {
        (((sa.len() - 8) as u64) << 3, ((sb.len() - 8) as u64) << 3, ((sc.len() - 8) as u64) << 3)
    } else {
        (0, 0, 0)
    };
    let [mut rp0, mut rp1, mut rp2] = st.reps;
    let mut d = out_ptr.add(st.op);
    let mut lit = st.lit_ptr.add(st.lp);
    let mut lp = st.lp;
    let nseq = st.nseq;

    macro_rules! peek_fast {
        ($base:ident, $b:expr) => {{
            let bb_ = $b;
            core::ptr::read_unaligned($base.add((bb_ >> 3) as usize) as *const u64).to_le() >> (bb_ & 7)
        }};
    }

    macro_rules! decode_one {
        ($dd:expr, $fast:expr) => {{
            let (xa, xc) = if $fast {
                (peek_fast!(pa, ab), peek_fast!(pc, cb))
            } else {
                (peek_tail(sa, ab), peek_tail(sc, cb))
            };
            let ce = *cmd_p.add((xa & TM) as usize);
            let oe = *of_p.add((xc & TM) as usize);
            let clen = ((ce >> 16) & 15) as u64;
            let leb = ((ce >> 20) & 7) as u64;
            let meb = ((ce >> 23) & 7) as u64;
            let cl = ce & 0xFF;
            let cm = (ce >> 8) & 0xFF;
            let xl = xa >> clen;
            let mut ll = cl as usize + (xl & ((1u64 << leb) - 1)) as usize;
            let mut ml = cm as usize + ((xl >> leb) & ((1u64 << meb) - 1)) as usize;
            ab += (ce >> 26) as u64;
            if cl == 0xFF {
                let xa2 = if $fast {
                    if ab <= a_lim { peek_fast!(pa, ab) } else { peek_tail(sa, ab) }
                } else {
                    peek_tail(sa, ab)
                };
                let le = *ll_p.add((xa2 & TM) as usize);
                let eb = (le >> 40) & 0xFF;
                if eb > 24 {
                    return Err("invalid fast huff ll escape".to_string());
                }
                let elen = (le >> 32) & 0xFF;
                let v = (xa2 >> elen) & ((1u64 << eb) - 1);
                ll = (le as u32 as usize).saturating_add(v as usize);
                ab += elen + eb;
            }
            let xb = if AL {
                if $fast { peek_fast!(pb, bb) } else { peek_tail(sb, bb) }
            } else {
                0
            };
            let mut ub = 0u64;
            if cm == 0xFF {
                let xb_ml = if AL {
                    xb
                } else if $fast {
                    peek_fast!(pb, bb)
                } else {
                    peek_tail(sb, bb)
                };
                let me = *ml_p.add((xb_ml & TM) as usize);
                let eb = (me >> 40) & 0xFF;
                if eb > 24 {
                    return Err("invalid fast huff ml escape".to_string());
                }
                let elen = (me >> 32) & 0xFF;
                let v = (xb_ml >> elen) & ((1u64 << eb) - 1);
                ml = (MIN_MATCH as usize).saturating_add(me as u32 as usize).saturating_add(v as usize);
                ub = elen + eb;
            }
            let olen = oe.len as u64;
            let oeb = oe.eb;
            let xc = xc >> olen;
            cb += olen;
            let lrep = rp0 as usize;
            let off: usize;
            if oeb < 0xFE {
                let v = if AL && oeb >= ALIGN_BITS as u8 {
                    let k = (oeb - ALIGN_BITS as u8) as u64;
                    let hi = (xc & ((1u64 << k) - 1)) as usize;
                    cb += k;
                    let xb2 = if ub == 0 {
                        xb
                    } else if $fast && bb + ub <= b_lim {
                        peek_fast!(pb, bb + ub)
                    } else {
                        peek_tail(sb, bb + ub)
                    };
                    let ae = *al_p.add((xb2 & TM) as usize);
                    ub += (ae & 0xFF) as u64;
                    (hi << ALIGN_BITS) | ((ae >> 8) & 15) as usize
                } else {
                    let k = oeb as u64;
                    cb += k;
                    (xc & ((1u64 << k) - 1)) as usize
                };
                // `oe.base < (1<<27)` and `v < (1<<27)` guarantee `d >= 1` and fits in `u32`.
                let d32 = oe.base + v as u32 + 1;
                off = d32 as usize;
                rp2 = rp1;
                rp1 = rp0;
                rp0 = d32;
            } else if oeb == 0xFF {
                let i = oe.base;
                let v = if i == 0 { rp0 } else if i == 1 { rp1 } else { rp2 };
                off = v as usize;
                rp2 = if i == 2 { rp1 } else { rp2 };
                rp1 = if i == 0 { rp1 } else { rp0 };
                rp0 = v;
            } else {
                return Err("invalid fast huff offset code".to_string());
            }
            bb += ub;
            let op_now = $dd.offset_from(out_ptr) as usize;
            let rem = end_op - op_now;
            if ll > rem || ml > rem - ll || off == 0 || off > op_now + ll || off > window {
                return Err("fast huff sequence out of bounds".to_string());
            }
            lp += ll;
            (ll, ml, off, lrep)
        }};
    }

    macro_rules! exec_one {
        ($s:expr) => {{
            let (ll, ml, off, lrep) = $s;
            if SUB {
                let op_abs = d.offset_from(out_ptr) as usize;
                let mut k = 0usize;
                if op_abs >= lrep && lrep >= 16 {
                    let src = d.sub(lrep);
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    {
                        use core::arch::aarch64::{vaddq_u8, vld1q_u8, vst1q_u8};
                        while k < ll {
                            vst1q_u8(d.add(k), vaddq_u8(vld1q_u8(lit.add(k)), vld1q_u8(src.add(k))));
                            k += 16;
                        }
                    }
                    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                    while k < ll {
                        let a = core::ptr::read_unaligned(lit.add(k) as *const [u8; 16]);
                        let b = core::ptr::read_unaligned(src.add(k) as *const [u8; 16]);
                        let mut c = [0u8; 16];
                        for j in 0..16 {
                            c[j] = a[j].wrapping_add(b[j]);
                        }
                        core::ptr::write_unaligned(d.add(k) as *mut [u8; 16], c);
                        k += 16;
                    }
                } else {
                    while k < ll {
                        let m = if op_abs + k >= lrep { *out_ptr.add(op_abs + k - lrep) } else { 0 };
                        *d.add(k) = (*lit.add(k)).wrapping_add(m);
                        k += 1;
                    }
                }
            } else {
                copy16(d, lit);
                if ll > 16 {
                    let mut k = 16;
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
                copy16(d, src);
                if ml > 16 {
                    let mut k = 16;
                    while k < ml {
                        copy16(d.add(k), src.add(k));
                        k += 16;
                    }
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
                const INC: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
                const SUB_: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
                *d = *src;
                *d.add(1) = *src.add(1);
                *d.add(2) = *src.add(2);
                *d.add(3) = *src.add(3);
                let m = src.add(INC[off]);
                core::ptr::copy_nonoverlapping(m, d.add(4), 4);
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

    let mut idx = 0usize;
    if has_pad && PF && nseq > 32 {
        const PF_N: usize = 16;
        let mut ring = [(0usize, 0usize, 0usize, 0usize); PF_N];
        let mut dd = d;
        let mut filled = 0usize;
        while filled < PF_N && idx < nseq {
            if (ab > a_lim) | (bb > b_lim) | (cb > c_lim) {
                break;
            }
            let s = decode_one!(dd, true);
            prefetch_l1(dd.add(s.0).sub(s.2));
            dd = dd.add(s.0 + s.1);
            ring[filled] = s;
            filled += 1;
            idx += 1;
        }
        let mut slot = 0usize;
        if filled == PF_N {
            while idx < nseq {
                if (ab > a_lim) | (bb > b_lim) | (cb > c_lim) {
                    break;
                }
                let s = decode_one!(dd, true);
                prefetch_l1(dd.add(s.0).sub(s.2));
                dd = dd.add(s.0 + s.1);
                let prev = ring[slot];
                ring[slot] = s;
                slot = (slot + 1) & (PF_N - 1);
                exec_one!(prev);
                idx += 1;
            }
        }
        for k in 0..filled {
            exec_one!(ring[(slot + k) & (PF_N - 1)]);
        }
    } else if has_pad {
        while idx < nseq {
            if (ab > a_lim) | (bb > b_lim) | (cb > c_lim) {
                break;
            }
            let s = decode_one!(d, true);
            exec_one!(s);
            idx += 1;
        }
    }
    while idx < nseq {
        let s = decode_one!(d, false);
        exec_one!(s);
        idx += 1;
    }
    if ab > a_end || bb > b_end || cb > c_end {
        return Err("fast huff bitstream overrun".to_string());
    }
    st.op = d.offset_from(out_ptr) as usize;
    st.lp = lp;
    st.reps = [rp0, rp1, rp2];
    Ok(())
}
