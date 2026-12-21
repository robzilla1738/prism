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
use super::match_finder::{DFast2Tables, RawSeq};
use std::cell::RefCell;

thread_local! {
    static DFAST2_POOL: RefCell<Option<DFast2Tables>> = const { RefCell::new(None) };
    static FAST_SCRATCH_POOL: RefCell<Option<Box<FastScratch>>> = const { RefCell::new(None) };
}

struct FastScratch {
    lits: Vec<u8>,
    subs: Vec<u8>,
    lit_sec: Vec<u8>,
    block_body: Vec<u8>,
    toks0: Vec<u64>,
    toks1: Vec<u64>,
    a0_esc: Vec<u64>,
    a1_esc: Vec<u64>,
    ml_esc: Vec<u64>,
    entropy: EntropyScratch,
    rwa0: RawBitWriter,
    rwa1: RawBitWriter,
    rwb: RawBitWriter,
    rwc0: RawBitWriter,
    rwc1: RawBitWriter,
}

impl Default for FastScratch {
    fn default() -> Self {
        Self {
            lits: Vec::new(),
            subs: Vec::new(),
            lit_sec: Vec::new(),
            block_body: Vec::new(),
            toks0: Vec::new(),
            toks1: Vec::new(),
            a0_esc: Vec::new(),
            a1_esc: Vec::new(),
            ml_esc: Vec::new(),
            entropy: EntropyScratch::default(),
            rwa0: RawBitWriter::new(0),
            rwa1: RawBitWriter::new(0),
            rwb: RawBitWriter::new(0),
            rwc0: RawBitWriter::new(0),
            rwc1: RawBitWriter::new(0),
        }
    }
}

fn take_fast_scratch() -> Box<FastScratch> {
    FAST_SCRATCH_POOL
        .try_with(|c| c.borrow_mut().take())
        .ok()
        .flatten()
        .unwrap_or_else(|| Box::new(FastScratch::default()))
}

fn put_fast_scratch(s: Box<FastScratch>) {
    let _ = FAST_SCRATCH_POOL.try_with(|c| {
        let mut slot = c.borrow_mut();
        if slot.is_none() {
            *slot = Some(s);
        }
    });
}

fn take_dfast2(opts: V7Options, input_len: usize) -> DFast2Tables {
    let pooled = DFAST2_POOL.try_with(|c| c.borrow_mut().take()).ok().flatten();
    if let Some(mut t) = pooled {
        t.ensure_for_level_size(opts.level, input_len, opts.window_log);
        return t;
    }
    DFast2Tables::for_level_size(opts.level, input_len, opts.window_log)
}

fn put_dfast2(t: DFast2Tables) {
    let _ = DFAST2_POOL.try_with(|c| {
        let mut slot = c.borrow_mut();
        if slot.is_none() || (t.is_poolable() && !slot.as_ref().unwrap().is_poolable()) {
            *slot = Some(t);
        }
    });
}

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
const SEQ_CMD_SPLIT: u8 = 4;
const SEQ_CMD_SPLIT3: u8 = 5;

// Fast canonical Huffman sequence mode (`0x00` sentinel after `nseq`, invalid for legacy `cmd`).
const SEQ_HUFF_SENTINEL: u8 = 0;
const HUFF_SEQ_MAX_BITS: u32 = 10;
const HUFF_SEQ_LUT: usize = 1 << HUFF_SEQ_MAX_BITS;
const HUFF_FLAG_AL: u8 = 0x01;
const HUFF_FLAG_PF: u8 = 0x02;
const HUFF_FLAG_ILP2: u8 = 0x04;
const HUFF_FLAG_SEP_AL: u8 = 0x08;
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
        // Branchless flush: `begin` reserves `max_bytes + 16` headroom; `nb` stays < 64.
        // SAFETY: `ptr` advances by `nb >> 3`, strictly inside reserved buffer capacity.
        unsafe {
            core::ptr::write_unaligned(self.ptr as *mut u64, self.acc.to_le());
            let bytes = (self.nb >> 3) as usize;
            self.ptr = self.ptr.add(bytes);
            self.acc >>= (bytes as u32) * 8;
            self.nb &= 7;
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

/// Builds canonical LSB-first codes of length `<= 5` (`6` = sole active symbol, 0 bits).
fn build_split_nibble_codes(freq16: &[u32; 16]) -> ([u8; 16], [u16; 16]) {
    let mut active = 0usize;
    let mut sole = 0usize;
    let mut f256 = [0u32; 256];
    for i in 0..16 {
        f256[i] = freq16[i];
        if freq16[i] > 0 {
            active += 1;
            sole = i;
        }
    }
    let mut raw_lens = [0u8; 16];
    let mut codes = [0u16; 16];
    if active == 1 {
        raw_lens[sole] = 6;
        return (raw_lens, codes);
    }
    let mut l256 = [0u8; 256];
    huff_build_lengths_max(&f256, 5, &mut l256);
    let mut bl_count = [0u32; 8];
    for i in 0..16 {
        let l = l256[i];
        raw_lens[i] = l;
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next = [0u32; 8];
    let mut code = 0u32;
    for bits in 1..=5 {
        code = (code + bl_count[bits - 1]) << 1;
        next[bits] = code;
    }
    for i in 0..16 {
        let l = raw_lens[i];
        if l > 0 {
            let c = next[l as usize];
            next[l as usize] += 1;
            codes[i] = (c as u16).reverse_bits() >> (16 - l as u32);
        }
    }
    (raw_lens, codes)
}

fn validate_split_nibble_codes(raw_lens: &[u8; 16]) -> Result<([u8; 16], [u16; 16]), String> {
    let mut active = 0usize;
    let mut has_sole = false;
    let mut bl_count = [0u32; 8];
    for &l in raw_lens {
        if l == 6 {
            has_sole = true;
            active += 1;
        } else if (1..=5).contains(&l) {
            bl_count[l as usize] += 1;
            active += 1;
        } else if l != 0 {
            return Err(format!("invalid split cmd length {l}"));
        }
    }
    if active == 0 {
        return Err("empty split cmd table".to_string());
    }
    if has_sole {
        if active != 1 {
            return Err("invalid sole marker in split cmd table".to_string());
        }
        return Ok((*raw_lens, [0u16; 16]));
    }
    let mut kraft = 0u32;
    for bits in 1..=5 {
        kraft += bl_count[bits] << (5 - bits);
    }
    if kraft != 32 {
        return Err("incomplete split cmd Huffman code".to_string());
    }
    let mut next = [0u32; 8];
    let mut code = 0u32;
    for bits in 1..=5 {
        code = (code + bl_count[bits - 1]) << 1;
        next[bits] = code;
    }
    let mut codes = [0u16; 16];
    for i in 0..16 {
        let l = raw_lens[i];
        if (1..=5).contains(&l) {
            let c = next[l as usize];
            next[l as usize] += 1;
            codes[i] = (c as u16).reverse_bits() >> (16 - l as u32);
        }
    }
    Ok((*raw_lens, codes))
}

#[inline]
fn huff1_encode(lits: &[u8], lens: &[u8; 256], out: &mut Vec<u8>) {
    let mut enc = [0u32; 256];
    huff_build_enc(lens, &mut enc);
    out.clear();
    huff_write_lens(out, lens);
    let mut acc = 0u64;
    let mut nb = 0u32;
    for &b in lits {
        let e = enc[b as usize];
        let n = e >> 16;
        acc |= ((e & 0xFFFF) as u64) << nb;
        nb += n;
        while nb >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            nb -= 8;
        }
    }
    if nb > 0 {
        out.push(acc as u8);
    }
}

#[inline]
fn huff1_decode(data: &[u8], n: usize, lut: &[u16; HUFF_LUT_LEN], bits: u32, out: &mut [u8]) -> Result<(), String> {
    if out.len() < n {
        return Err("huff1 output buffer too small".to_string());
    }
    if bits == 0 {
        out[..n].fill((lut[0] >> 8) as u8);
        return Ok(());
    }
    let end_bits = (data.len() as u64) << 3;
    let mut bp = 0u64;
    let dp = data.as_ptr();
    let lim = if data.len() >= 8 { ((data.len() - 8) as u64) << 3 } else { 0 };
    let has_pad = data.len() >= 8;
    let mut i = 0usize;
    if has_pad {
        while i < n && bp <= lim {
            // SAFETY: `bp <= (data.len() - 8) * 8`, so reading 8 bytes at `bp >> 3` stays in `data`.
            let x = unsafe { core::ptr::read_unaligned(dp.add((bp >> 3) as usize) as *const u64) }.to_le() >> (bp & 7);
            let e = lut[(x & 0x7FF) as usize];
            let l = (e & 0xFF) as u64;
            if l == 0 {
                return Err("invalid huff1 code".to_string());
            }
            out[i] = (e >> 8) as u8;
            bp += l;
            i += 1;
        }
    }
    while i < n {
        let x = peek_tail(data, bp);
        let e = lut[(x & 0x7FF) as usize];
        let l = (e & 0xFF) as u64;
        if l == 0 || bp + l > end_bits {
            return Err("truncated huff1 bitstream".to_string());
        }
        out[i] = (e >> 8) as u8;
        bp += l;
        i += 1;
    }
    if bp > end_bits {
        return Err("huff1 bitstream overrun".to_string());
    }
    Ok(())
}

/// Encodes `cmd` table using the minimum total byte cost of `SEQ_REPEAT`, `SEQ_CMD_SPLIT3`
/// (17 B factored `ll_class` × `ml_class` product code), and joint `SEQ_TANS` (`huff_write_lens`).
fn write_huff_cmd_table(
    out: &mut Vec<u8>,
    counts: &[u32],
    prev: &mut PrevHuffTab,
    enc_out: &mut [u32; 256],
) -> u8 {
    let mut freq = [0u32; 256];
    let mut active = 0usize;
    let mut sole = 0u8;
    let mut hlcl = [0u32; 16];
    let mut hmcl = [0u32; 16];
    for s in 0..CMD_ALPHA {
        let c = counts[s];
        freq[s] = c;
        if c > 0 {
            active += 1;
            sole = s as u8;
            hlcl[s >> 4] += c;
            hmcl[s & 15] += c;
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
    let mut hdr_buf = Vec::with_capacity(140);
    huff_write_lens(&mut hdr_buf, &lens);
    let fresh_data_bits: u64 = (0..CMD_ALPHA).map(|s| freq[s] as u64 * lens[s] as u64).sum();
    let fresh_tot = (1 + hdr_buf.len() as u64) * 8 + fresh_data_bits;

    let rep_tot = if prev.valid {
        let mut ok = true;
        let mut rb = 0u64;
        for s in 0..CMD_ALPHA {
            if freq[s] > 0 {
                if prev.lens[s] == 0 {
                    ok = false;
                    break;
                }
                rb += freq[s] as u64 * prev.lens[s] as u64;
            }
        }
        if ok { 8 + rb } else { u64::MAX }
    } else {
        u64::MAX
    };

    let (ll_raw, ll_codes) = build_split_nibble_codes(&hlcl);
    let (ml_raw, ml_codes) = build_split_nibble_codes(&hmcl);
    let split_data_bits: u64 = (0..16)
        .map(|i| {
            let ll = if ll_raw[i] == 6 { 0 } else { ll_raw[i] as u64 };
            let ml = if ml_raw[i] == 6 { 0 } else { ml_raw[i] as u64 };
            hlcl[i] as u64 * ll + hmcl[i] as u64 * ml
        })
        .sum();
    let split_tot = 13 * 8 + split_data_bits;

    if rep_tot <= fresh_tot && rep_tot <= split_tot {
        out.push(SEQ_REPEAT);
        enc_out.copy_from_slice(&prev.enc);
        return SEQ_REPEAT;
    }
    if split_tot < fresh_tot {
        let mut slens = [0u8; 256];
        let mut senc = [0u32; 256];
        for lcl in 0..16 {
            let lr = ll_raw[lcl];
            if lr == 0 { continue; }
            let l_len = if lr == 6 { 0 } else { lr };
            let l_code = ll_codes[lcl] as u32;
            for mcl in 0..16 {
                let mr = ml_raw[mcl];
                if mr == 0 { continue; }
                let m_len = if mr == 6 { 0 } else { mr };
                let m_code = ml_codes[mcl] as u32;
                let s = (lcl << 4) | mcl;
                let len = l_len + m_len;
                slens[s] = len;
                senc[s] = (l_code | (m_code << l_len)) | ((len as u32) << 16);
            }
        }
        prev.lens = slens;
        prev.enc = senc;
        prev.valid = true;
        enc_out.copy_from_slice(&senc);
        out.push(SEQ_CMD_SPLIT3);
        let mut pack3 = |vals: &[u8; 16]| {
            for grp in 0..2 {
                let mut w = 0u32;
                for k in 0..8 {
                    w |= (vals[grp * 8 + k] as u32 & 7) << (k * 3);
                }
                let b = w.to_le_bytes();
                out.extend_from_slice(&b[..3]);
            }
        };
        pack3(&ll_raw);
        pack3(&ml_raw);
        return SEQ_CMD_SPLIT3;
    }
    let mut enc = [0u32; 256];
    huff_build_enc(&lens, &mut enc);
    prev.lens = lens;
    prev.enc = enc;
    prev.valid = true;
    enc_out.copy_from_slice(&enc);
    out.push(SEQ_TANS);
    out.extend_from_slice(&hdr_buf);
    SEQ_TANS
}

fn read_huff_cmd_table(
    data: &[u8],
    pos: &mut usize,
    lut: &mut [u32; HUFF_SEQ_LUT],
    valid: &mut bool,
) -> Result<(u8, u8), String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated huff cmd mode".to_string())?;
    if mode != SEQ_CMD_SPLIT && mode != SEQ_CMD_SPLIT3 {
        return read_huff_seq_table_map(data, pos, CMD_ALPHA, lut, valid, pack_hcmd);
    }
    *pos += 1;
    let mut ll_nib = [0u8; 16];
    let mut ml_nib = [0u8; 16];
    if mode == SEQ_CMD_SPLIT {
        let end = pos.checked_add(16).filter(|&e| e <= data.len()).ok_or_else(|| "truncated split cmd table".to_string())?;
        let raw = &data[*pos..end];
        *pos = end;
        for pair in 0..8 {
            ll_nib[pair * 2] = raw[pair] & 0x0F;
            ll_nib[pair * 2 + 1] = raw[pair] >> 4;
            ml_nib[pair * 2] = raw[8 + pair] & 0x0F;
            ml_nib[pair * 2 + 1] = raw[8 + pair] >> 4;
        }
    } else {
        let end = pos.checked_add(12).filter(|&e| e <= data.len()).ok_or_else(|| "truncated split3 cmd table".to_string())?;
        let raw = &data[*pos..end];
        *pos = end;
        let unpack3 = |src: &[u8], dst: &mut [u8; 16]| {
            for grp in 0..2 {
                let s = &src[grp * 3..grp * 3 + 3];
                let w = u32::from_le_bytes([s[0], s[1], s[2], 0]);
                for k in 0..8 {
                    dst[grp * 8 + k] = ((w >> (k * 3)) & 7) as u8;
                }
            }
        };
        unpack3(&raw[..6], &mut ll_nib);
        unpack3(&raw[6..12], &mut ml_nib);
    }
    let (ll_raw, ll_codes) = validate_split_nibble_codes(&ll_nib)?;
    let (ml_raw, ml_codes) = validate_split_nibble_codes(&ml_nib)?;
    if ll_raw.contains(&6) && ml_raw.contains(&6) {
        return Err("degenerate sole-sole split cmd table".to_string());
    }
    for lcl in 0..16 {
        let lr = ll_raw[lcl];
        if lr == 0 { continue; }
        let l_len = if lr == 6 { 0usize } else { lr as usize };
        let l_code = ll_codes[lcl] as usize;
        for mcl in 0..16 {
            let mr = ml_raw[mcl];
            if mr == 0 { continue; }
            let m_len = if mr == 6 { 0usize } else { mr as usize };
            let m_code = ml_codes[mcl] as usize;
            let len = l_len + m_len;
            debug_assert!(len <= HUFF_SEQ_MAX_BITS as usize);
            let pat = l_code | (m_code << l_len);
            let val = pack_hcmd(((lcl << 4) | mcl) as u8, len as u8);
            let step = 1usize << len;
            let mut j = pat;
            while j < HUFF_SEQ_LUT {
                lut[j] = val;
                j += step;
            }
        }
    }
    *valid = true;
    Ok((SEQ_TANS, 0))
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
    let esc = ((lcl == CMD_ESC as usize || mcl == CMD_ESC as usize) as u32) << 31;
    lb | (mb << 8) | (cl << 16) | (leb << 20) | (meb << 23) | ((cl + leb + meb) << 26) | esc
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
            (bb + 1, be)
        } else {
            (u32::MAX, 0xFEu8)
        }
    } else {
        (u32::MAX, 0xFEu8)
    };
    OfEnt { base, eb, len, _pad: 0 }
}

#[inline(always)]
fn sub_lits_slice(data: &[u8], subs: &mut [u8], nl: &mut usize, a: usize, b: usize, r0: usize) {
    let len = b - a;
    if len == 0 {
        return;
    }
    let nl0 = *nl;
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
    *nl = nl0 + len;
}

#[inline(always)]
fn huff_o0_est_bits(h: &[u32; 256], n: usize) -> usize {
    if n < 32 {
        return n * 8;
    }
    estimate_o0_bytes(h, n) * 8
}

/// Returns `(best_stride, e0, best_e)` over a 2 KiB sample when a stride (`1`, `2`, `4`) beats raw O0 by >= 5%.
fn probe_delta_stride_stats(raw: &[u8]) -> (u8, usize, usize) {
    let n = raw.len();
    if n < 4096 {
        return (0, 0, 0);
    }
    let w = 1024usize;
    let s1 = &raw[..w];
    let s2 = &raw[n / 2..n / 2 + w];
    let mut h0 = [0u32; 256];
    for seg in [s1, s2] {
        for &b in seg {
            h0[b as usize] += 1;
        }
    }
    let e0 = estimate_o0_bytes(&h0, w * 2);
    if e0 < w {
        return (0, e0, e0);
    }
    let mut best_s = 0u8;
    let mut best_e = e0;
    for st in [1usize, 2, 4] {
        let mut hs = [0u32; 256];
        for seg in [s1, s2] {
            for i in st..seg.len() {
                hs[seg[i].wrapping_sub(seg[i - st]) as usize] += 1;
            }
        }
        let e = estimate_o0_bytes(&hs, (w - st) * 2);
        if e + (w * 2) / 20 < e0 && e < best_e {
            best_e = e;
            best_s = st as u8;
        }
    }
    (best_s, e0, best_e)
}

#[inline]
fn probe_delta_stride(raw: &[u8]) -> u8 {
    probe_delta_stride_stats(raw).0
}

#[inline]
fn encode_delta_stride(raw: &[u8], stride: usize, dst: &mut [u8]) {
    let n = raw.len();
    let s = stride.min(n);
    dst[..s].copy_from_slice(&raw[..s]);
    if s < n {
        // Auto-vectorizable branchless `raw[i] - raw[i - s]`.
        for i in s..n {
            dst[i] = raw[i].wrapping_sub(raw[i - s]);
        }
    }
}

#[inline]
fn decode_delta_stride_into(src: &[u8], stride: u8, out: &mut Vec<u8>) {
    let n = src.len();
    out.reserve(n);
    let base = out.len();
    // SAFETY: `out.reserve(n)` guarantees `n` writable bytes at `dst`; loop writes every byte `0..n`.
    unsafe {
        let dst = out.as_mut_ptr().add(base);
        match stride {
            1 => {
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                {
                    use core::arch::aarch64::{vaddq_u8, vdupq_n_u8, vextq_u8, vgetq_lane_u8, vld1q_u8, vst1q_u8};
                    let z = vdupq_n_u8(0);
                    let mut carry = vdupq_n_u8(0);
                    let sp = src.as_ptr();
                    let mut i = 0usize;
                    while i + 16 <= n {
                        let mut x = vld1q_u8(sp.add(i));
                        x = vaddq_u8(x, vextq_u8::<15>(z, x));
                        x = vaddq_u8(x, vextq_u8::<14>(z, x));
                        x = vaddq_u8(x, vextq_u8::<12>(z, x));
                        x = vaddq_u8(x, vextq_u8::<8>(z, x));
                        x = vaddq_u8(x, carry);
                        vst1q_u8(dst.add(i), x);
                        carry = vdupq_n_u8(vgetq_lane_u8::<15>(x));
                        i += 16;
                    }
                    let mut a = vgetq_lane_u8::<0>(carry);
                    while i < n {
                        a = a.wrapping_add(*sp.add(i));
                        *dst.add(i) = a;
                        i += 1;
                    }
                }
                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                {
                    let mut a = 0u8;
                    for (i, &b) in src.iter().enumerate() {
                        a = a.wrapping_add(b);
                        *dst.add(i) = a;
                    }
                }
            }
            2 => {
                let (mut a0, mut a1) = (0u8, 0u8);
                let mut i = 0usize;
                while i + 2 <= n {
                    a0 = a0.wrapping_add(*src.get_unchecked(i));
                    a1 = a1.wrapping_add(*src.get_unchecked(i + 1));
                    *dst.add(i) = a0;
                    *dst.add(i + 1) = a1;
                    i += 2;
                }
                if i < n {
                    *dst.add(i) = a0.wrapping_add(*src.get_unchecked(i));
                }
            }
            _ => {
                let (mut a0, mut a1, mut a2, mut a3) = (0u8, 0u8, 0u8, 0u8);
                let mut i = 0usize;
                while i + 4 <= n {
                    a0 = a0.wrapping_add(*src.get_unchecked(i));
                    a1 = a1.wrapping_add(*src.get_unchecked(i + 1));
                    a2 = a2.wrapping_add(*src.get_unchecked(i + 2));
                    a3 = a3.wrapping_add(*src.get_unchecked(i + 3));
                    *dst.add(i) = a0;
                    *dst.add(i + 1) = a1;
                    *dst.add(i + 2) = a2;
                    *dst.add(i + 3) = a3;
                    i += 4;
                }
                if i < n { a0 = a0.wrapping_add(*src.get_unchecked(i)); *dst.add(i) = a0; i += 1; }
                if i < n { a1 = a1.wrapping_add(*src.get_unchecked(i)); *dst.add(i) = a1; i += 1; }
                if i < n { *dst.add(i) = a2.wrapping_add(*src.get_unchecked(i)); }
            }
        }
        out.set_len(base + n);
    }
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

// Compact 8-byte `FastTok8` (`u64`) bit layout (covers `window <= 32 MiB`, zero heap spills):
//   0..8   cmd (8b)
//   8..13  llv (5b, 0 when escaped)
//  13..16  mlv (3b, 0 when escaped)
//  16..23  ofc (7b, 0..71)
//  23..28  of_eb (5b, 0..25)
//  28..53  of_v (25b)
//  53      ll_esc flag (1b -> pops from `a0_esc` / `a1_esc`)
//  54      ml_esc flag (1b -> pops `Ml` entry from `ml_esc`)
//  55..58  lleb (3b, 0..5)
//  58..60  mleb (2b, 0..3)
const TOK_LL_ESC: u64 = 1u64 << 53;
const TOK_ML_ESC: u64 = 1u64 << 54;

// Pre-shifted `FastTok8` literal-length and match-length bitfields.
const LL_TOK: [u64; 64] = {
    let mut t = [0u64; 64];
    let mut i = 0usize;
    while i < 64 {
        let (cl, v, eb) = if i < 12 {
            (i as u64, 0u64, 0u64)
        } else if i < 16 {
            (12, (i - 12) as u64, 2)
        } else if i < 32 {
            (13, (i - 16) as u64, 4)
        } else {
            (14, (i - 32) as u64, 5)
        };
        t[i] = (cl << 4) | (v << 8) | (eb << 55);
        i += 1;
    }
    t
};

const ML_TOK: [u64; 29] = {
    let mut t = [0u64; 29];
    let mut i = 3usize;
    while i < 29 {
        let (cl, v, eb) = if i < 15 {
            ((i - 3) as u64, 0u64, 0u64)
        } else if i < 17 {
            (12, (i - 15) as u64, 1)
        } else if i < 21 {
            (13, (i - 17) as u64, 2)
        } else {
            (14, (i - 21) as u64, 3)
        };
        t[i] = cl | (v << 13) | (eb << 58);
        i += 1;
    }
    t
};

struct FastPacker<'a> {
    data: &'a [u8],
    subs: &'a mut Vec<u8>,
    sub_mode: u8, // 0 = probing first 1 KiB, 1 = committed, 2 = off
    pos: usize,
    sn: usize,
    toks0: &'a mut Vec<u64>,
    toks1: &'a mut Vec<u64>,
    a0_esc: &'a mut Vec<u64>,
    a1_esc: &'a mut Vec<u64>,
    ml_esc: &'a mut Vec<u64>,
    hcmd: [u32; CMD_ALPHA],
    hll: [u32; LL_ALPHA],
    hml: [u32; ML_ALPHA],
    hof: [u32; OF_ALPHA],
    hal: [u32; AL_ALPHA],
    al_tot: usize,
    long_hits: usize,
    r0: u32,
    r1: u32,
    r2: u32,
    nseq: usize,
}

impl<'a> FastPacker<'a> {
    #[inline]
    fn flush_batch<const MAY_SUB: bool>(&mut self, batch: &[RawSeq], lits_so_far: &[u8]) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        let half = n / 2 + 2;
        if self.toks0.capacity() - self.toks0.len() < half { self.toks0.reserve(half); }
        if self.toks1.capacity() - self.toks1.len() < half { self.toks1.reserve(half); }
        if self.a0_esc.capacity() - self.a0_esc.len() < half { self.a0_esc.reserve(half); }
        if self.a1_esc.capacity() - self.a1_esc.len() < half { self.a1_esc.reserve(half); }
        if self.ml_esc.capacity() - self.ml_esc.len() < n + 2 { self.ml_esc.reserve(n + 2); }
        let (mut r0, mut r1, mut r2) = (self.r0, self.r1, self.r2);
        let mut pos = self.pos;
        let mut sn = self.sn;
        let mut sub_mode = self.sub_mode;
        let mut al_tot = self.al_tot;
        let mut long_hits = self.long_hits;
        let mut nseq = self.nseq;

        // SAFETY: `reserve(n / 2 + 2)` on `toks0/toks1/a0_esc/a1_esc` covers at most `ceil(n / 2)`
        // writes per lane; `reserve(n + 2)` on `ml_esc` covers at most 1 `Ml` escape per seq.
        // `LL_TOK`/`ML_TOK` bounds are checked (`< 64` / `< 29`), `tok & 0xFF < 256 == hcmd.len()`,
        // `ofc <= 54 < 72 == hof.len()` (encoder clamps `window <= 32 MiB`), and `a < 16 == hal.len()`.
        unsafe {
            let t0_base = self.toks0.as_mut_ptr();
            let t1_base = self.toks1.as_mut_ptr();
            let e0_base = self.a0_esc.as_mut_ptr();
            let e1_base = self.a1_esc.as_mut_ptr();
            let ml_base = self.ml_esc.as_mut_ptr();
            let mut p0 = t0_base.add(self.toks0.len());
            let mut p1 = t1_base.add(self.toks1.len());
            let mut e0 = e0_base.add(self.a0_esc.len());
            let mut e1 = e1_base.add(self.a1_esc.len());
            let mut pm = ml_base.add(self.ml_esc.len());
            let mut i = 0usize;

            macro_rules! pack_lane {
                ($idx:expr, $tp:ident, $ep:ident) => {{
                    let sq = *batch.get_unchecked($idx);
                    let ll_u = sq.ll as u32;
                    let ml_u = sq.ml as u32;
                    let d = sq.dist;
                    if MAY_SUB && sub_mode < 2 && ll_u > 0 {
                        sub_lits_slice(self.data, self.subs, &mut sn, pos, pos + ll_u as usize, r0 as usize);
                        if sub_mode == 0 && sn >= 1024 && lits_so_far.len() >= sn {
                            let (mut hl_p, mut hs_p) = ([0u32; 256], [0u32; 256]);
                            byte_hist(&lits_so_far[..sn], &mut hl_p);
                            byte_hist(&self.subs[..sn], &mut hs_p);
                            let cs_p = huff_o0_est_bits(&hs_p, sn);
                            let cl_p = huff_o0_est_bits(&hl_p, sn);
                            sub_mode = if cs_p + cs_p / 40 < cl_p { 1 } else { 2 };
                        }
                    }
                    pos += (ll_u + ml_u) as usize;
                    let mut tok = if ll_u < 64 {
                        *LL_TOK.get_unchecked(ll_u as usize)
                    } else {
                        let (c, eb, v) = bucket_code(ll_u, LL_DIRECT);
                        self.hll[c as usize] += 1;
                        *$ep = (c as u64) | ((((eb as u64) << 27) | v as u64) << 8);
                        $ep = $ep.add(1);
                        ((CMD_ESC as u64) << 4) | TOK_LL_ESC
                    };
                    tok |= if ml_u < 29 {
                        debug_assert!(ml_u >= MIN_MATCH);
                        *ML_TOK.get_unchecked(ml_u as usize)
                    } else {
                        let (c, eb, v) = bucket_code(ml_u - MIN_MATCH, ML_DIRECT);
                        self.hml[c as usize] += 1;
                        *pm = (c as u64) | ((((eb as u64) << 27) | v as u64) << 8);
                        pm = pm.add(1);
                        (CMD_ESC as u64) | TOK_ML_ESC
                    };
                    *self.hcmd.get_unchecked_mut((tok & 0xFF) as usize) += 1;
                    let (ofc, of_eb, of_v) = if d == r0 {
                        (0usize, 0u64, 0u64)
                    } else if d == r1 {
                        core::mem::swap(&mut r0, &mut r1);
                        (1usize, 0u64, 0u64)
                    } else if d == r2 {
                        let t = r2;
                        r2 = r1;
                        r1 = r0;
                        r0 = t;
                        (2usize, 0u64, 0u64)
                    } else {
                        r2 = r1;
                        r1 = r0;
                        r0 = d;
                        let v0 = d - 1;
                        let (c, eb, v) = if v0 < 4 {
                            (v0, 0u32, 0u32)
                        } else {
                            let lg = 31 - v0.leading_zeros();
                            let hi = (v0 >> (lg - 1)) & 1;
                            let eb = lg - 1;
                            (4 + (lg - 2) * 2 + hi, eb, v0 & ((1 << eb) - 1))
                        };
                        let is_al = usize::from(eb >= ALIGN_BITS);
                        *self.hal.get_unchecked_mut((v & 15) as usize) += is_al as u32;
                        al_tot += is_al;
                        ((c + OF_REPS) as usize, eb as u64, v as u64)
                    };
                    long_hits += usize::from(d > 4096);
                    *self.hof.get_unchecked_mut(ofc) += 1;
                    *$tp = tok | ((ofc as u64) << 16) | (of_eb << 23) | (of_v << 28);
                    $tp = $tp.add(1);
                }};
            }

            if (nseq & 1) != 0 {
                pack_lane!(i, p1, e1);
                i += 1;
            }
            while i + 1 < n {
                pack_lane!(i, p0, e0);
                pack_lane!(i + 1, p1, e1);
                i += 2;
            }
            if i < n {
                pack_lane!(i, p0, e0);
            }
            nseq += n;
            self.toks0.set_len(p0.offset_from(t0_base) as usize);
            self.toks1.set_len(p1.offset_from(t1_base) as usize);
            self.a0_esc.set_len(e0.offset_from(e0_base) as usize);
            self.a1_esc.set_len(e1.offset_from(e1_base) as usize);
            self.ml_esc.set_len(pm.offset_from(ml_base) as usize);
        }
        self.r0 = r0;
        self.r1 = r1;
        self.r2 = r2;
        self.pos = pos;
        self.sn = sn;
        self.sub_mode = sub_mode;
        self.al_tot = al_tot;
        self.long_hits = long_hits;
        self.nseq = nseq;
    }

    fn push_ovf(&mut self, lits_so_far: &[u8], ll_u: u32, ml_u: u32, d: u32) {
        if self.sub_mode < 2 && ll_u > 0 {
            let mut sn = self.sn;
            sub_lits_slice(self.data, self.subs, &mut sn, self.pos, self.pos + ll_u as usize, self.r0 as usize);
            self.sn = sn;
            if self.sub_mode == 0 && sn >= 1024 && lits_so_far.len() >= sn {
                let (mut hl_p, mut hs_p) = ([0u32; 256], [0u32; 256]);
                byte_hist(&lits_so_far[..sn], &mut hl_p);
                byte_hist(&self.subs[..sn], &mut hs_p);
                let cs_p = huff_o0_est_bits(&hs_p, sn);
                let cl_p = huff_o0_est_bits(&hl_p, sn);
                self.sub_mode = if cs_p + cs_p / 40 < cl_p { 1 } else { 2 };
            }
        }
        self.pos += (ll_u + ml_u) as usize;
        let is_odd = (self.nseq & 1) != 0;
        self.nseq += 1;

        let mut tok = if ll_u < 64 {
            LL_TOK[ll_u as usize]
        } else {
            let (c, eb, v) = bucket_code(ll_u, LL_DIRECT);
            self.hll[c as usize] += 1;
            let entry = (c as u64) | ((((eb as u64) << 27) | v as u64) << 8);
            if is_odd { self.a1_esc.push(entry); } else { self.a0_esc.push(entry); }
            ((CMD_ESC as u64) << 4) | TOK_LL_ESC
        };
        tok |= if ml_u < 29 {
            ML_TOK[ml_u as usize]
        } else {
            let (c, eb, v) = bucket_code(ml_u - MIN_MATCH, ML_DIRECT);
            self.hml[c as usize] += 1;
            self.ml_esc.push((c as u64) | ((((eb as u64) << 27) | v as u64) << 8));
            (CMD_ESC as u64) | TOK_ML_ESC
        };
        self.hcmd[(tok & 0xFF) as usize] += 1;

        let (ofc, of_eb, of_v) = if d == self.r0 {
            (0usize, 0u64, 0u64)
        } else if d == self.r1 {
            core::mem::swap(&mut self.r0, &mut self.r1);
            (1usize, 0u64, 0u64)
        } else if d == self.r2 {
            let t = self.r2;
            self.r2 = self.r1;
            self.r1 = self.r0;
            self.r0 = t;
            (2usize, 0u64, 0u64)
        } else {
            self.r2 = self.r1;
            self.r1 = self.r0;
            self.r0 = d;
            let v0 = d - 1;
            let (c, eb, v) = if v0 < 4 {
                (v0, 0u32, 0u32)
            } else {
                let lg = 31 - v0.leading_zeros();
                let hi = (v0 >> (lg - 1)) & 1;
                let eb = lg - 1;
                (4 + (lg - 2) * 2 + hi, eb, v0 & ((1 << eb) - 1))
            };
            if eb >= ALIGN_BITS {
                let a = (v & 15) as usize;
                self.hal[a] += 1;
                self.al_tot += 1;
            }
            ((c + OF_REPS) as usize, eb as u64, v as u64)
        };
        if d > 4096 {
            self.long_hits += 1;
        }
        self.hof[ofc] += 1;
        let full = tok | ((ofc as u64) << 16) | (of_eb << 23) | (of_v << 28);
        if is_odd { self.toks1.push(full); } else { self.toks0.push(full); }
    }

    #[inline(never)]
    fn flush_event(&mut self, batch: &[RawSeq], lits_so_far: &[u8], ovf: Option<(u32, u32, u32)>) {
        if let Some((ll, ml, d)) = ovf {
            self.push_ovf(lits_so_far, ll, ml, d);
        } else if self.sub_mode < 2 {
            self.flush_batch::<true>(batch, lits_so_far);
        } else {
            self.flush_batch::<false>(batch, lits_so_far);
        }
    }
}

pub struct FastEncoder {
    opts: V7Options,
    tables: Option<DFast2Tables>,
    win_buf: Vec<u8>,
    stream_init: bool,
    emitted_lz: bool,
    after_barrier: bool,
    reps: [u32; 3],
    lits: Vec<u8>,
    subs: Vec<u8>,
    lit_sec: Vec<u8>,
    toks0: Vec<u64>,
    toks1: Vec<u64>,
    a0_esc: Vec<u64>,
    a1_esc: Vec<u64>,
    ml_esc: Vec<u64>,
    entropy: EntropyScratch,
    rwa0: RawBitWriter,
    rwa1: RawBitWriter,
    rwb: RawBitWriter,
    rwc0: RawBitWriter,
    rwc1: RawBitWriter,
    prev_huff_lens: Option<[u8; 256]>,
    ph_cmd: PrevHuffTab,
    ph_ll: PrevHuffTab,
    ph_ml: PrevHuffTab,
    ph_of: PrevHuffTab,
    ph_al: PrevHuffTab,
    block_body: Vec<u8>,
}

impl Drop for FastEncoder {
    fn drop(&mut self) {
        if !self.stream_init {
            if let Some(t) = self.tables.take() {
                put_dfast2(t);
            }
        }
        put_fast_scratch(Box::new(FastScratch {
            lits: core::mem::take(&mut self.lits),
            subs: core::mem::take(&mut self.subs),
            lit_sec: core::mem::take(&mut self.lit_sec),
            block_body: core::mem::take(&mut self.block_body),
            toks0: core::mem::take(&mut self.toks0),
            toks1: core::mem::take(&mut self.toks1),
            a0_esc: core::mem::take(&mut self.a0_esc),
            a1_esc: core::mem::take(&mut self.a1_esc),
            ml_esc: core::mem::take(&mut self.ml_esc),
            entropy: core::mem::take(&mut self.entropy),
            rwa0: RawBitWriter { buf: core::mem::take(&mut self.rwa0.buf) },
            rwa1: RawBitWriter { buf: core::mem::take(&mut self.rwa1.buf) },
            rwb: RawBitWriter { buf: core::mem::take(&mut self.rwb.buf) },
            rwc0: RawBitWriter { buf: core::mem::take(&mut self.rwc0.buf) },
            rwc1: RawBitWriter { buf: core::mem::take(&mut self.rwc1.buf) },
        }));
    }
}

impl FastEncoder {
    pub fn new(opts: V7Options) -> Self {
        let s = take_fast_scratch();
        Self {
            opts,
            tables: None,
            win_buf: Vec::new(),
            stream_init: false,
            emitted_lz: false,
            after_barrier: false,
            reps: [1, 4, 8],
            lits: s.lits,
            subs: s.subs,
            lit_sec: s.lit_sec,
            toks0: s.toks0,
            toks1: s.toks1,
            a0_esc: s.a0_esc,
            a1_esc: s.a1_esc,
            ml_esc: s.ml_esc,
            entropy: s.entropy,
            rwa0: s.rwa0,
            rwa1: s.rwa1,
            rwb: s.rwb,
            rwc0: s.rwc0,
            rwc1: s.rwc1,
            prev_huff_lens: None,
            ph_cmd: PrevHuffTab::new(),
            ph_ll: PrevHuffTab::new(),
            ph_ml: PrevHuffTab::new(),
            ph_of: PrevHuffTab::new(),
            ph_al: PrevHuffTab::new(),
            block_body: s.block_body,
        }
    }

    fn ensure_tables(&mut self, input_len: usize) -> &mut DFast2Tables {
        if self.tables.is_none() {
            self.tables = Some(take_dfast2(self.opts, input_len));
        } else {
            self.tables
                .as_mut()
                .unwrap()
                .ensure_for_level_size(self.opts.level, input_len, self.opts.window_log);
        }
        self.tables.as_mut().unwrap()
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
        let window = 1usize << self.opts.window_log;
        let _ = self.ensure_tables(data.len());
        self.tables.as_mut().unwrap().prepare(data.len(), window);
        self.reps = [1, 4, 8];
        self.prev_huff_lens = None;
        self.reset_prev_tables();

        let mut bs = 0usize;
        let mut block_body = core::mem::take(&mut self.block_body);
        if block_body.capacity() < data.len().min(FAST_BLOCK_MAX) + 64 {
            block_body.reserve(data.len().min(FAST_BLOCK_MAX) + 64 - block_body.capacity());
        }
        while bs < data.len() {
            let be = (bs + FAST_BLOCK_MAX).min(data.len());
            let last = be == data.len();
            let raw = &data[bs..be];
            if let Some(b) = is_uniform(raw) {
                write_rle_block(out, raw.len(), b, last);
                bs = be;
                continue;
            }
            if raw.len() >= 128 * 1024 {
                let mut h = [0u32; 256];
                let s = &raw[..4096];
                byte_hist(s, &mut h);
                if estimate_o0_bytes(&h, s.len()) * 100 >= s.len() * 99
                    && super::match_finder::quick_match_permille(&raw[..16 * 1024]) < 10
                    && probe_delta_stride(raw) == 0
                {
                    let mid = raw.len() / 2;
                    let sm = &raw[mid..mid + 4096];
                    let se = &raw[raw.len() - 4096..];
                    byte_hist(sm, &mut h);
                    let m_hi = estimate_o0_bytes(&h, sm.len()) * 100 >= sm.len() * 99
                        && super::match_finder::quick_match_permille(&raw[mid..mid + 16 * 1024]) < 10;
                    if m_hi {
                        byte_hist(se, &mut h);
                        if estimate_o0_bytes(&h, se.len()) * 100 >= se.len() * 99
                            && super::match_finder::quick_match_permille(&raw[raw.len() - 16 * 1024..]) < 10
                        {
                            let base = self.tables.as_mut().unwrap().prepare_block(bs, be, window);
                            if !self
                                .tables
                                .as_mut()
                                .unwrap()
                                .probe_and_index_incompressible(data, bs, be, window, base)
                            {
                                self.reset_prev_tables();
                                write_raw_block(out, raw, last);
                                bs = be;
                                continue;
                            }
                        }
                    }
                }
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
        self.block_body = block_body;
    }

    pub fn reset_stream_history(&mut self) {
        let window = 1usize << self.opts.window_log;
        self.win_buf.clear();
        self.emitted_lz = false;
        self.after_barrier = true;
        self.prev_huff_lens = None;
        self.reset_prev_tables();
        if let Some(t) = self.tables.as_mut() {
            t.reset_stream(window);
        }
        self.stream_init = true;
    }

    pub fn encode_streaming_chunk(&mut self, chunk: &[u8], last: bool, out: &mut Vec<u8>) {
        // Bounded rolling sliding window up to `window` (max 2 MiB for FastAuto) with O(1) origin advance.
        let window = (1usize << self.opts.window_log).min(2 * 1024 * 1024);
        let _ = self.ensure_tables(window.max(chunk.len()));
        if !self.stream_init {
            self.tables.as_mut().unwrap().reset_stream(window);
            self.stream_init = true;
        }
        if self.win_buf.len() > window.saturating_mul(2) {
            let drop = self.win_buf.len() - window;
            self.win_buf.drain(..drop);
            self.tables.as_mut().unwrap().advance_origin(drop);
        }
        let bs = self.win_buf.len();
        self.win_buf.extend_from_slice(chunk);
        let be = self.win_buf.len();
        self.tables.as_mut().unwrap().ensure_stream(be, window);
        let win_data = core::mem::take(&mut self.win_buf);
        let saved_reps = self.reps;
        let saved_huff = self.prev_huff_lens;
        // After a non-LZ barrier block, `V7Decoder` keeps prior bytes in `self.history` while our
        // `win_buf` starts empty; disable `lmode = 5` (`sub_lits`) until `bs >= window` so `abs - r0`
        // can never straddle the barrier boundary.
        let allow_sub = !self.after_barrier || bs >= window;
        let mut body = Vec::with_capacity(chunk.len() + 64);
        let ok = self.encode_block_stream(&win_data, bs, be, window, allow_sub, &mut body)
            && body.len() < chunk.len();
        self.win_buf = win_data;
        if ok {
            self.emitted_lz = true;
            if bs >= window {
                self.after_barrier = false;
            }
            write_block(out, TransformId::LzFast, last, &body);
        } else {
            self.reps = saved_reps;
            self.prev_huff_lens = saved_huff;
            self.reset_prev_tables();
            if !self.emitted_lz {
                let keep_after_barrier = self.after_barrier;
                self.reset_stream_history();
                self.after_barrier = keep_after_barrier || bs == 0;
            }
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
        let base = self.tables.as_mut().unwrap().prepare_block(bs, be, window);
        self.encode_block_inner(data, bs, be, window, base, allow_sub, out)
    }

    fn encode_block_stream(
        &mut self,
        data: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        allow_sub: bool,
        out: &mut Vec<u8>,
    ) -> bool {
        let base = self.tables.as_ref().unwrap().stream_base();
        self.encode_block_inner(data, bs, be, window, base, allow_sub, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_block_inner(
        &mut self,
        data: &[u8],
        bs: usize,
        be: usize,
        window: usize,
        base: u32,
        allow_sub: bool,
        out: &mut Vec<u8>,
    ) -> bool {
        let raw_len = be - bs;
        let saved_reps = self.reps;
        // Fast pre-check: on byte-correlated blocks (raw 8/16/32-bit pixels/signals where delta
        // slashes O0 entropy by >= 20%), skip DFast2 match finding and emit `lmode = 6` directly.
        if raw_len >= 64 * 1024 {
            let (ds, e0, best_e) = probe_delta_stride_stats(&data[bs..be]);
            if ds != 0
                && e0 >= 1024
                && best_e * 100 < e0 * 80
                && super::match_finder::quick_match_permille(&data[bs..bs + 16 * 1024]) < 60
            {
                if self.subs.len() < raw_len + 32 {
                    self.subs.resize(raw_len + 32, 0);
                }
                encode_delta_stride(&data[bs..be], ds as usize, &mut self.subs[..raw_len]);
                let mut h_d = [0u32; 256];
                byte_hist(&self.subs[..raw_len], &mut h_d);
                let d_est = estimate_o0_bytes(&h_d, raw_len);
                if d_est + raw_len / 12 < raw_len {
                    let out_start = out.len();
                    write_varint(out, raw_len as u64);
                    write_varint(out, raw_len as u64);
                    out.push(6);
                    out.push(ds);
                    let mut dlens = [0u8; 256];
                    huff_build_lengths(&h_d, &mut dlens);
                    let h_bits: u64 = (0..256).map(|s| h_d[s] as u64 * dlens[s] as u64).sum();
                    let h_est = h_bits as usize / 8 + 16;
                    self.lit_sec.clear();
                    if d_est + raw_len / 28 < h_est {
                        encode_tans4_into(&self.subs[..raw_len], 10, &mut self.entropy, &mut self.lit_sec);
                        out.push(3);
                    } else {
                        huff4_encode(&self.subs[..raw_len], &dlens, true, &mut self.entropy.huff_buf, &mut self.lit_sec);
                        out.push(2);
                    }
                    write_varint(out, self.lit_sec.len() as u64);
                    out.extend_from_slice(&self.lit_sec);
                    write_varint(out, 0);
                    self.reset_prev_tables();
                    self.prev_huff_lens = None;
                    return out.len() - out_start < raw_len;
                }
            }
        }
        // Clamp encoder window <= 32 MiB so `of_v` always fits in 25 bits of `FastTok8` (`u64`).
        let window = window.min(1 << 25);
        if self.lits.len() < raw_len + 32 {
            self.lits.resize(raw_len + 32, 0);
        }
        let mut sub_mode: u8 = if allow_sub && raw_len >= 4096 {
            let ascii_cnt = data[bs..bs + 64]
                .iter()
                .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
                .count();
            if ascii_cnt < 48 { 0 } else { 2 }
        } else {
            2
        };
        if sub_mode == 0 && self.subs.len() < raw_len + 32 {
            self.subs.resize(raw_len + 32, 0);
        }
        self.toks0.clear();
        self.toks1.clear();
        self.a0_esc.clear();
        self.a1_esc.clear();
        self.ml_esc.clear();
        let est_half = raw_len / 6 + 16;
        self.toks0.reserve(est_half);
        self.toks1.reserve(est_half);
        self.ml_esc.reserve(raw_len / 32 + 16);

        let mut packer = FastPacker {
            data,
            subs: &mut self.subs,
            sub_mode,
            pos: bs,
            sn: 0,
            toks0: &mut self.toks0,
            toks1: &mut self.toks1,
            a0_esc: &mut self.a0_esc,
            a1_esc: &mut self.a1_esc,
            ml_esc: &mut self.ml_esc,
            hcmd: [0u32; CMD_ALPHA],
            hll: [0u32; LL_ALPHA],
            hml: [0u32; ML_ALPHA],
            hof: [0u32; OF_ALPHA],
            hal: [0u32; AL_ALPHA],
            al_tot: 0,
            long_hits: 0,
            r0: self.reps[0],
            r1: self.reps[1],
            r2: self.reps[2],
            nseq: 0,
        };

        // Pass 1: zero-`Vec<RawSeq>` `DFast2::parse_raw_batched` flushing 64-entry L1D batches into `FastTok8`.
        let (matched, mut nl, _mf_reps, last_end) = self.tables.as_mut().unwrap().parse_raw_batched(
            data,
            bs,
            be,
            window,
            base,
            self.reps,
            &mut self.lits,
            |batch, lits_so_far, ovf| packer.flush_event(batch, lits_so_far, ovf),
        );
        sub_mode = packer.sub_mode;
        let (mut sn, spos, sr0) = (packer.sn, packer.pos, packer.r0);
        let hcmd = packer.hcmd;
        let hll = packer.hll;
        let hml = packer.hml;
        let hof = packer.hof;
        let hal = packer.hal;
        let al_tot = packer.al_tot;
        let long_hits = packer.long_hits;
        let end_reps = [packer.r0, packer.r1, packer.r2];
        let nseq = packer.nseq;
        drop(packer);

        let mut h_lit = [0u32; 256];
        let mut use_sub = false;
        let mut delta_stride: u8 = 0;
        let mut final_nseq = nseq;
        let low_match = nseq == 0 || matched * 100 < raw_len * 2;
        if low_match {
            byte_hist(&data[bs..be], &mut h_lit);
            let est = estimate_o0_bytes(&h_lit, raw_len);
            let ds = if est * 100 >= raw_len * 50 { probe_delta_stride(&data[bs..be]) } else { 0 };
            if ds != 0 {
                if self.subs.len() < raw_len + 32 {
                    self.subs.resize(raw_len + 32, 0);
                }
                encode_delta_stride(&data[bs..be], ds as usize, &mut self.subs[..raw_len]);
                let mut h_d = [0u32; 256];
                byte_hist(&self.subs[..raw_len], &mut h_d);
                if estimate_o0_bytes(&h_d, raw_len) + 32 < est.min(raw_len) {
                    delta_stride = ds;
                    h_lit = h_d;
                    nl = raw_len;
                    final_nseq = 0;
                }
            }
            if delta_stride == 0 {
                // Require >= 0.78% savings (raw_len / 128) on literal-only Fast blocks so
                // high-entropy gzip/zip/media blocks stay Raw (15x faster decode, ~0.03% size).
                let min_gain = (raw_len >> 7).max(32);
                if est + min_gain >= raw_len {
                    return false;
                }
                self.lits[..raw_len].copy_from_slice(&data[bs..be]);
                nl = raw_len;
                final_nseq = 0;
            }
            self.toks0.clear();
            self.toks1.clear();
            self.a0_esc.clear();
            self.a1_esc.clear();
            self.ml_esc.clear();
        } else {
            if last_end < be {
                let tail = be - last_end;
                if sub_mode < 2 && spos == last_end {
                    sub_lits_slice(data, &mut self.subs, &mut sn, last_end, be, sr0 as usize);
                }
                self.lits[nl..nl + tail].copy_from_slice(&data[last_end..be]);
                nl += tail;
            }
            byte_hist(&self.lits[..nl], &mut h_lit);
            if sub_mode == 1 && sn == nl && nl >= 64 {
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
        let out_start = out.len();
        write_varint(out, raw_len as u64);

        // Encode literals: optional `lmode = 5` (`sub_lits`) or `lmode = 6` (`delta_s`) + RAW/RLE/HUFF4/TANS4.
        write_varint(out, nl as u64);
        if nl > 0 {
            let lit_src = if delta_stride != 0 || use_sub { &self.subs[..nl] } else { &self.lits[..nl] };
            if delta_stride != 0 {
                out.push(6);
                out.push(delta_stride);
            } else if use_sub {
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
                    let use_h1 = !use_rep && nl <= 2048;
                    if use_rep {
                        let prev = self.prev_huff_lens.unwrap();
                        huff4_encode(lit_src, &prev, false, &mut self.entropy.huff_buf, &mut self.lit_sec);
                    } else if use_h1 {
                        huff1_encode(lit_src, &lens, &mut self.lit_sec);
                    } else {
                        huff4_encode(lit_src, &lens, true, &mut self.entropy.huff_buf, &mut self.lit_sec);
                    }
                    if self.lit_sec.len() >= nl {
                        out.push(0);
                        out.extend_from_slice(lit_src);
                    } else {
                        let mode = if use_rep { 4u8 } else if use_h1 { 7u8 } else { 2u8 };
                        out.push(mode);
                        write_varint(out, self.lit_sec.len() as u64);
                        out.extend_from_slice(&self.lit_sec);
                        if mode == 2 || mode == 7 {
                            self.prev_huff_lens = Some(lens);
                        }
                    }
                }
            }
        }

        let nseq = final_nseq;
        write_varint(out, nseq as u64);
        if nseq == 0 {
            let min_lit_gain = if delta_stride == 0 { (raw_len >> 7).max(1) } else { 1 };
            return out.len() - out_start + min_lit_gain <= raw_len;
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
        let use_ilp2 = nseq >= 256;
        let mut flags = 0u8;
        if use_al {
            flags |= HUFF_FLAG_AL;
            if use_ilp2 {
                flags |= HUFF_FLAG_SEP_AL;
            }
        }
        if pf_hint {
            flags |= HUFF_FLAG_PF;
        }
        if use_ilp2 {
            flags |= HUFF_FLAG_ILP2;
        }

        out.push(SEQ_HUFF_SENTINEL);
        out.push(flags);

        let mut ec_cmd = [0u32; 256];
        let mut ec_ll = [0u32; 256];
        let mut ec_ml = [0u32; 256];
        let mut ec_of = [0u32; 256];
        let mut ec_al = [0u32; 256];
        let _ = write_huff_cmd_table(out, &hcmd, &mut self.ph_cmd, &mut ec_cmd);
        let _ = write_huff_seq_table(out, &hll, LL_ALPHA, &mut self.ph_ll, &mut ec_ll);
        let _ = write_huff_seq_table(out, &hml, ML_ALPHA, &mut self.ph_ml, &mut ec_ml);
        let _ = write_huff_seq_table(out, &hof, OF_ALPHA, &mut self.ph_of, &mut ec_of);
        if use_al {
            let _ = write_huff_seq_table(out, &hal, AL_ALPHA, &mut self.ph_al, &mut ec_al);
        }

        // Pass 2: branchless flat emit over 8-byte `FastTok8` (`u64`) + sparse `a*_esc`/`ml_esc`.
        // With `HUFF_FLAG_SEP_AL` on ILP2 blocks, 4-bit alignment codes live directly inside
        // parallel `sc0`/`sc1` so `sb` holds rare `ml_esc` only (zero `CB_IS_AL` buffer traffic).
        let half_cap = nseq * 4 + 64;
        let rcap = nseq * 8 + 64;
        if use_ilp2 {
            macro_rules! emit_lane8 {
                ($toks:expr, $aesc:expr, $rwa:ident, $rwc:ident, $al:expr) => {{
                    let mut ca = self.$rwa.begin(half_cap);
                    let mut cc = self.$rwc.begin(half_cap);
                    let mut ei = 0usize;
                    let toks = $toks;
                    let mut ti = 0usize;
                    macro_rules! emit_c {
                        ($t:expr) => {{
                            let t = $t;
                            let ofc = ((t >> 16) & 127) as usize;
                            let oe = ec_of[ofc];
                            let on = oe >> 16;
                            let eb = ((t >> 23) & 31) as u32;
                            let v = (t >> 28) & 0x01FF_FFFF;
                            if $al {
                                let sh = if eb >= ALIGN_BITS { ALIGN_BITS } else { 0 };
                                let mut cbits = ((oe & 0xFFFF) as u64) | ((v >> sh) << on);
                                let mut cn = on + (eb - sh);
                                if eb >= ALIGN_BITS {
                                    let ae = ec_al[(v & 15) as usize];
                                    cbits |= ((ae & 0xFFFF) as u64) << cn;
                                    cn += ae >> 16;
                                }
                                cc.put(cbits, cn);
                            } else {
                                cc.put(((oe & 0xFFFF) as u64) | (v << on), on + eb);
                            }
                        }};
                    }
                    macro_rules! emit_a {
                        ($t:expr) => {{
                            let t = $t;
                            let e = ec_cmd[(t & 0xFF) as usize];
                            let mut abits = (e & 0xFFFF) as u64;
                            let mut an = e >> 16;
                            abits |= ((t >> 8) & 31) << an;
                            an += ((t >> 55) & 7) as u32;
                            abits |= ((t >> 13) & 7) << an;
                            an += ((t >> 58) & 3) as u32;
                            ca.put(abits, an);
                            if (t & TOK_LL_ESC) != 0 {
                                let ent = $aesc[ei];
                                ei += 1;
                                let le = ec_ll[(ent & 0xFF) as usize];
                                let ln = le >> 16;
                                let ev = ent >> 8;
                                ca.put(((le & 0xFFFF) as u64) | ((ev & 0x07FF_FFFF) << ln), ln + (ev >> 27) as u32);
                            }
                        }};
                    }
                    while ti + 1 < toks.len() {
                        let t0 = toks[ti];
                        let t1 = toks[ti + 1];
                        if ((t0 | t1) & TOK_LL_ESC) == 0 {
                            // Pair two escape-free commands into one `ca.put` (<= 36 bits + 7 < 64).
                            let e0 = ec_cmd[(t0 & 0xFF) as usize];
                            let mut abits = (e0 & 0xFFFF) as u64;
                            let mut an = e0 >> 16;
                            abits |= ((t0 >> 8) & 31) << an;
                            an += ((t0 >> 55) & 7) as u32;
                            abits |= ((t0 >> 13) & 7) << an;
                            an += ((t0 >> 58) & 3) as u32;
                            let e1 = ec_cmd[(t1 & 0xFF) as usize];
                            abits |= ((e1 & 0xFFFF) as u64) << an;
                            an += e1 >> 16;
                            abits |= ((t1 >> 8) & 31) << an;
                            an += ((t1 >> 55) & 7) as u32;
                            abits |= ((t1 >> 13) & 7) << an;
                            an += ((t1 >> 58) & 3) as u32;
                            ca.put(abits, an);
                        } else {
                            emit_a!(t0);
                            emit_a!(t1);
                        }
                        if !$al {
                            let eb0 = ((t0 >> 23) & 31) as u32;
                            let eb1 = ((t1 >> 23) & 31) as u32;
                            if eb0 + eb1 <= 36 {
                                let oe0 = ec_of[((t0 >> 16) & 127) as usize];
                                let on0 = oe0 >> 16;
                                let v0 = (t0 >> 28) & 0x01FF_FFFF;
                                let mut cbits = ((oe0 & 0xFFFF) as u64) | (v0 << on0);
                                let mut cn = on0 + eb0;
                                let oe1 = ec_of[((t1 >> 16) & 127) as usize];
                                let on1 = oe1 >> 16;
                                let v1 = (t1 >> 28) & 0x01FF_FFFF;
                                cbits |= (((oe1 & 0xFFFF) as u64) | (v1 << on1)) << cn;
                                cn += on1 + eb1;
                                cc.put(cbits, cn);
                            } else {
                                emit_c!(t0);
                                emit_c!(t1);
                            }
                        } else {
                            let eb0 = ((t0 >> 23) & 31) as u32;
                            let eb1 = ((t1 >> 23) & 31) as u32;
                            if eb0 + eb1 <= 24 {
                                let oe0 = ec_of[((t0 >> 16) & 127) as usize];
                                let on0 = oe0 >> 16;
                                let v0 = (t0 >> 28) & 0x01FF_FFFF;
                                let sh0 = if eb0 >= ALIGN_BITS { ALIGN_BITS } else { 0 };
                                let mut cbits = ((oe0 & 0xFFFF) as u64) | ((v0 >> sh0) << on0);
                                let mut cn = on0 + (eb0 - sh0);
                                if eb0 >= ALIGN_BITS {
                                    let ae0 = ec_al[(v0 & 15) as usize];
                                    cbits |= ((ae0 & 0xFFFF) as u64) << cn;
                                    cn += ae0 >> 16;
                                }
                                let oe1 = ec_of[((t1 >> 16) & 127) as usize];
                                let on1 = oe1 >> 16;
                                let v1 = (t1 >> 28) & 0x01FF_FFFF;
                                let sh1 = if eb1 >= ALIGN_BITS { ALIGN_BITS } else { 0 };
                                cbits |= (((oe1 & 0xFFFF) as u64) | ((v1 >> sh1) << on1)) << cn;
                                cn += on1 + (eb1 - sh1);
                                if eb1 >= ALIGN_BITS {
                                    let ae1 = ec_al[(v1 & 15) as usize];
                                    cbits |= ((ae1 & 0xFFFF) as u64) << cn;
                                    cn += ae1 >> 16;
                                }
                                cc.put(cbits, cn);
                            } else {
                                emit_c!(t0);
                                emit_c!(t1);
                            }
                        }
                        ti += 2;
                    }
                    if ti < toks.len() {
                        let t = toks[ti];
                        emit_a!(t);
                        emit_c!(t);
                    }
                    let _ = ei;
                    self.$rwa.finish(ca);
                    self.$rwc.finish(cc);
                }};
            }
            if use_al {
                emit_lane8!(&self.toks0, &self.a0_esc, rwa0, rwc0, true);
                emit_lane8!(&self.toks1, &self.a1_esc, rwa1, rwc1, true);
            } else {
                emit_lane8!(&self.toks0, &self.a0_esc, rwa0, rwc0, false);
                emit_lane8!(&self.toks1, &self.a1_esc, rwa1, rwc1, false);
            }
            let b_cap = self.ml_esc.len() * 6 + 64;
            let mut cb = self.rwb.begin(b_cap);
            for &item in &self.ml_esc {
                let me = ec_ml[(item & 0xFF) as usize];
                let mn = me >> 16;
                let ev = item >> 8;
                cb.put(((me & 0xFFFF) as u64) | ((ev & 0x07FF_FFFF) << mn), mn + (ev >> 27) as u32);
            }
            self.rwb.finish(cb);
            write_varint(out, self.rwa0.buf.len() as u64);
            write_varint(out, self.rwa1.buf.len() as u64);
            write_varint(out, self.rwb.buf.len() as u64);
            write_varint(out, self.rwc0.buf.len() as u64);
            out.extend_from_slice(&self.rwa0.buf);
            out.extend_from_slice(&self.rwa1.buf);
            out.extend_from_slice(&self.rwb.buf);
            out.extend_from_slice(&self.rwc0.buf);
            out.extend_from_slice(&self.rwc1.buf);
        } else {
            let mut ca = self.rwa0.begin(rcap);
            let mut cb = self.rwb.begin(rcap);
            let mut cc = self.rwc0.begin(rcap);
            let (mut e0, mut e1, mut mi) = (0usize, 0usize, 0usize);
            for i in 0..nseq {
                let odd = (i & 1) != 0;
                let t = if odd { self.toks1[i >> 1] } else { self.toks0[i >> 1] };
                let e = ec_cmd[(t & 0xFF) as usize];
                let mut abits = (e & 0xFFFF) as u64;
                let mut an = e >> 16;
                abits |= ((t >> 8) & 31) << an;
                an += ((t >> 55) & 7) as u32;
                abits |= ((t >> 13) & 7) << an;
                an += ((t >> 58) & 3) as u32;
                ca.put(abits, an);
                if (t & TOK_LL_ESC) != 0 {
                    let ent = if odd { let v = self.a1_esc[e1]; e1 += 1; v } else { let v = self.a0_esc[e0]; e0 += 1; v };
                    let le = ec_ll[(ent & 0xFF) as usize];
                    let ln = le >> 16;
                    let ev = ent >> 8;
                    ca.put(((le & 0xFFFF) as u64) | ((ev & 0x07FF_FFFF) << ln), ln + (ev >> 27) as u32);
                }
                if (t & TOK_ML_ESC) != 0 {
                    let item = self.ml_esc[mi];
                    mi += 1;
                    let me = ec_ml[(item & 0xFF) as usize];
                    let mn = me >> 16;
                    let ev = item >> 8;
                    cb.put(((me & 0xFFFF) as u64) | ((ev & 0x07FF_FFFF) << mn), mn + (ev >> 27) as u32);
                }
                let ofc = ((t >> 16) & 127) as usize;
                let oe = ec_of[ofc];
                let on = oe >> 16;
                if ofc >= OF_REPS as usize {
                    let eb = ((t >> 23) & 31) as u32;
                    let v = (t >> 28) & 0x01FF_FFFF;
                    if use_al && eb >= ALIGN_BITS {
                        cc.put(((oe & 0xFFFF) as u64) | ((v >> ALIGN_BITS) << on), on + (eb - ALIGN_BITS));
                        cb.put_code(ec_al[(v & 15) as usize]);
                    } else {
                        cc.put(((oe & 0xFFFF) as u64) | (v << on), on + eb);
                    }
                } else {
                    cc.put((oe & 0xFFFF) as u64, on);
                }
            }
            self.rwa0.finish(ca);
            self.rwb.finish(cb);
            self.rwc0.finish(cc);
            write_varint(out, self.rwa0.buf.len() as u64);
            write_varint(out, self.rwb.buf.len() as u64);
            out.extend_from_slice(&self.rwa0.buf);
            out.extend_from_slice(&self.rwb.buf);
            out.extend_from_slice(&self.rwc0.buf);
        }
        let lz_len = out.len() - out_start;
        // On high-ratio blocks (e.g. raw pixels/signals with noisy short matches), probe byte-delta.
        if !low_match && lz_len * 100 > raw_len * 55 && raw_len >= 4096 {
            let ds = probe_delta_stride(&data[bs..be]);
            if ds != 0 {
                if self.subs.len() < raw_len + 32 {
                    self.subs.resize(raw_len + 32, 0);
                }
                encode_delta_stride(&data[bs..be], ds as usize, &mut self.subs[..raw_len]);
                let mut h_d = [0u32; 256];
                byte_hist(&self.subs[..raw_len], &mut h_d);
                let d_est = estimate_o0_bytes(&h_d, raw_len);
                if d_est + 128 < lz_len {
                    let mut alt = Vec::with_capacity(d_est + 128);
                    write_varint(&mut alt, raw_len as u64);
                    write_varint(&mut alt, raw_len as u64);
                    alt.push(6);
                    alt.push(ds);
                    let mut dlens = [0u8; 256];
                    huff_build_lengths(&h_d, &mut dlens);
                    let h_bits: u64 = (0..256).map(|s| h_d[s] as u64 * dlens[s] as u64).sum();
                    let h_est = h_bits as usize / 8 + 16;
                    self.lit_sec.clear();
                    if d_est + raw_len / 28 < h_est {
                        encode_tans4_into(&self.subs[..raw_len], 10, &mut self.entropy, &mut self.lit_sec);
                        alt.push(3);
                    } else {
                        huff4_encode(&self.subs[..raw_len], &dlens, true, &mut self.entropy.huff_buf, &mut self.lit_sec);
                        alt.push(2);
                    }
                    write_varint(&mut alt, self.lit_sec.len() as u64);
                    alt.extend_from_slice(&self.lit_sec);
                    write_varint(&mut alt, 0);
                    if alt.len() + 64 < lz_len && alt.len() < raw_len {
                        out.truncate(out_start);
                        out.extend_from_slice(&alt);
                        self.reps = saved_reps;
                        self.reset_prev_tables();
                        self.prev_huff_lens = None;
                        return alt.len() < raw_len;
                    }
                }
            }
        }
        lz_len < raw_len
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
        let mut delta_stride: u8 = 0;
        if nl > 0 {
            let mut lmode = *body.get(pos).ok_or_else(|| "truncated fast lit mode".to_string())?;
            pos += 1;
            if lmode == 5 {
                use_sub = true;
                lmode = *body.get(pos).ok_or_else(|| "truncated fast sub lit mode".to_string())?;
                pos += 1;
                if lmode == 5 || lmode == 6 {
                    return Err("nested fast sub lit mode".to_string());
                }
            } else if lmode == 6 {
                let ds = *body.get(pos).ok_or_else(|| "truncated fast delta stride".to_string())?;
                pos += 1;
                if !matches!(ds, 1 | 2 | 4) {
                    return Err(format!("invalid fast delta stride {ds}"));
                }
                delta_stride = ds;
                lmode = *body.get(pos).ok_or_else(|| "truncated fast delta lit mode".to_string())?;
                pos += 1;
                if lmode == 5 || lmode == 6 {
                    return Err("nested fast delta lit mode".to_string());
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
                7 => {
                    let sec = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "lit sec overflow".to_string())?;
                    let end = pos.checked_add(sec).filter(|&e| e <= body.len()).ok_or_else(|| "truncated lit sec".to_string())?;
                    let slice = &body[pos..end];
                    pos = end;
                    let mut sp = 0;
                    let mut lens = [0u8; 256];
                    let bits = huff_read_lens(slice, &mut sp, &mut lens)?;
                    huff_fill_lut(&lens, bits, &mut self.huff_lut);
                    self.huff_bits = Some(bits);
                    huff1_decode(&slice[sp..], nl, &self.huff_lut, bits, &mut self.lits[..nl])?;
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
            if delta_stride != 0 {
                decode_delta_stride_into(&self.lits[..nl], delta_stride, out);
            } else if use_sub {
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
        if delta_stride != 0 {
            return Err("fast delta lit mode requires nseq == 0".to_string());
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
        if flags & !(HUFF_FLAG_AL | HUFF_FLAG_PF | HUFF_FLAG_ILP2 | HUFF_FLAG_SEP_AL) != 0 {
            return Err(format!("invalid huff seq flags {flags:#x}"));
        }
        let use_al = flags & HUFF_FLAG_AL != 0;
        let use_pf = flags & HUFF_FLAG_PF != 0;
        let use_ilp2 = flags & HUFF_FLAG_ILP2 != 0;
        let use_sep_al = flags & HUFF_FLAG_SEP_AL != 0;
        if use_sep_al && (!use_al || !use_ilp2) {
            return Err(format!("invalid huff sep_al flags {flags:#x}"));
        }

        let (mcmd, _) = read_huff_cmd_table(
            body,
            &mut pos,
            &mut self.hcmd_lut,
            &mut self.h_valid[0],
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

        let rest = body.len().checked_sub(pos).ok_or_else(|| "truncated huff seq streams".to_string())?;
        if use_ilp2 {
            let la0 = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "huff la0 overflow".to_string())?;
            let la1 = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "huff la1 overflow".to_string())?;
            let lb = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "huff lb overflow".to_string())?;
            let lc0 = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "huff lc0 overflow".to_string())?;
            let rest2 = body.len().checked_sub(pos).ok_or_else(|| "truncated huff ilp2 streams".to_string())?;
            let sum4 = la0
                .checked_add(la1)
                .and_then(|v| v.checked_add(lb))
                .and_then(|v| v.checked_add(lc0))
                .ok_or_else(|| "huff ilp2 size overflow".to_string())?;
            if sum4 > rest2 {
                return Err("huff ilp2 stream sizes exceed block".to_string());
            }
            let sa0 = &body[pos..pos + la0];
            let sa1 = &body[pos + la0..pos + la0 + la1];
            let sb = &body[pos + la0 + la1..pos + la0 + la1 + lb];
            let sc0 = &body[pos + la0 + la1 + lb..pos + sum4];
            let sc1 = &body[pos + sum4..];

            let need = base_out + raw_len;
            if out.capacity() < need + 64 {
                out.reserve(need + 64 - out.len());
            }
            let mut st = HuffIlp2State {
                cmd_p: self.hcmd_lut.as_ptr(),
                ll_p: self.hll_lut.as_ptr(),
                ml_p: self.hml_lut.as_ptr(),
                of_p: self.hof_lut.as_ptr(),
                al_p: self.hal_lut.as_ptr(),
                out_ptr: out.as_mut_ptr(),
                lit_ptr: self.lits.as_ptr(),
                end_op: base_out + raw_len,
                window,
                sa0,
                sa1,
                sb,
                sc0,
                sc1,
                nseq,
                op: base_out,
                lp: 0,
                reps: self.reps,
            };
            // SAFETY: same LUT/buffer/cursor-limit invariants as `huff_seqs_loop`.
            unsafe {
                match (use_sub, use_al, use_sep_al) {
                    (false, false, false) => huff_seqs_loop_ilp2::<false, false, false>(&mut st)?,
                    (false, true, false) => huff_seqs_loop_ilp2::<false, true, false>(&mut st)?,
                    (false, true, true) => huff_seqs_loop_ilp2::<false, true, true>(&mut st)?,
                    (true, false, false) => huff_seqs_loop_ilp2::<true, false, false>(&mut st)?,
                    (true, true, false) => huff_seqs_loop_ilp2::<true, true, false>(&mut st)?,
                    (true, true, true) => huff_seqs_loop_ilp2::<true, true, true>(&mut st)?,
                    _ => unreachable!(),
                }
            }
            let rest_lit = nl.checked_sub(st.lp).ok_or_else(|| "fast huff nlit overrun".to_string())?;
            if st.op + rest_lit != st.end_op {
                return Err("fast huff block length mismatch".to_string());
            }
            // SAFETY: `out` has capacity >= `end_op`, `lits[lp..nl]` is valid.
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
            return Ok(());
        }
        let _ = rest;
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

    let mut op_now = st.op;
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
            ab += ((ce >> 26) & 31) as u64;
            let xb = if AL {
                if $fast { peek_fast!(pb, bb) } else { peek_tail(sb, bb) }
            } else {
                0
            };
            let mut ub = 0u64;
            // Single sign-bit check skips BOTH `ll` and `ml` escape paths on >95% of sequences.
            if (ce as i32) < 0 {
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
                // `pack_hof` already folded `+ 1` into `oe.base` (`>= 1`, fits in `u32`).
                let d32 = oe.base + v as u32;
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
            let rem = end_op - op_now;
            if ((ce as i32) < 0 || op_now + 91 > end_op) && (ll > rem || ml > rem - ll) {
                return Err("fast huff sequence out of bounds".to_string());
            }
            if off > op_now + ll || off > window {
                return Err("fast huff sequence out of bounds".to_string());
            }
            op_now += ll + ml;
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

struct HuffIlp2State<'a> {
    cmd_p: *const u32,
    ll_p: *const u64,
    ml_p: *const u64,
    of_p: *const OfEnt,
    al_p: *const u16,
    out_ptr: *mut u8,
    lit_ptr: *const u8,
    end_op: usize,
    window: usize,
    sa0: &'a [u8],
    sa1: &'a [u8],
    sb: &'a [u8],
    sc0: &'a [u8],
    sc1: &'a [u8],
    nseq: usize,
    op: usize,
    lp: usize,
    reps: [u32; 3],
}

/// 4-way ILP sequence decoder: overlaps even `(sa0, sc0)` and odd `(sa1, sc1)` Huffman/LUT
/// dependency chains in parallel (cutting the 16-cycle load-to-use chain in half), then executes
/// `s0` then `s1` strictly in order for exact LZ overlap semantics.
#[inline(never)]
unsafe fn huff_seqs_loop_ilp2<const SUB: bool, const AL: bool, const SEP_AL: bool>(
    st: &mut HuffIlp2State<'_>,
) -> Result<(), String> {
    const TM: u64 = (HUFF_SEQ_LUT - 1) as u64;
    let (cmd_p, ll_p, ml_p, of_p, al_p) = (st.cmd_p, st.ll_p, st.ml_p, st.of_p, st.al_p);
    let out_ptr = st.out_ptr;
    let end_op = st.end_op;
    let window = st.window;
    let (sa0, sa1, sb, sc0, sc1) = (st.sa0, st.sa1, st.sb, st.sc0, st.sc1);
    let (pa0, pa1, pb, pc0, pc1) = (sa0.as_ptr(), sa1.as_ptr(), sb.as_ptr(), sc0.as_ptr(), sc1.as_ptr());
    let (mut ab0, mut ab1, mut bb, mut cb0, mut cb1) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (a0_end, a1_end, b_end, c0_end, c1_end) = (
        (sa0.len() as u64) << 3,
        (sa1.len() as u64) << 3,
        (sb.len() as u64) << 3,
        (sc0.len() as u64) << 3,
        (sc1.len() as u64) << 3,
    );
    let b_pad = sb.len() >= 8;
    let b_lim = if b_pad { ((sb.len() - 8) as u64) << 3 } else { 0 };
    let has_pad = sa0.len() >= 8
        && sa1.len() >= 8
        && sc0.len() >= 8
        && sc1.len() >= 8
        && (SEP_AL || b_pad);
    let (a0_lim, a1_lim, c0_lim, c1_lim) = if has_pad {
        (
            ((sa0.len() - 8) as u64) << 3,
            ((sa1.len() - 8) as u64) << 3,
            ((sc0.len() - 8) as u64) << 3,
            ((sc1.len() - 8) as u64) << 3,
        )
    } else {
        (0, 0, 0, 0)
    };
    let [mut rp0, mut rp1, mut rp2] = st.reps;
    let mut d = out_ptr.add(st.op);
    let mut lit = st.lit_ptr.add(st.lp);
    let mut op_now = st.op;
    let mut lp = st.lp;
    let nseq = st.nseq;

    macro_rules! peek_fast {
        ($base:ident, $b:expr) => {{
            let bb_ = $b;
            core::ptr::read_unaligned($base.add((bb_ >> 3) as usize) as *const u64).to_le() >> (bb_ & 7)
        }};
    }

    macro_rules! finish_one {
        ($xa:expr, $xc:expr, $ce:expr, $oe:expr, $sa:expr, $pa:ident, $ab:ident, $a_lim:ident, $sc:expr, $cb:ident, $fast:expr) => {{
            let ce = $ce;
            let oe = $oe;
            let clen = ((ce >> 16) & 15) as u64;
            let leb = ((ce >> 20) & 7) as u64;
            let meb = ((ce >> 23) & 7) as u64;
            let cl = ce & 0xFF;
            let cm = (ce >> 8) & 0xFF;
            let xl = $xa >> clen;
            let mut ll = cl as usize + (xl & ((1u64 << leb) - 1)) as usize;
            let mut ml = cm as usize + ((xl >> leb) & ((1u64 << meb) - 1)) as usize;
            $ab += ((ce >> 26) & 31) as u64;
            let xb = if AL && !SEP_AL {
                if $fast && bb <= b_lim { peek_fast!(pb, bb) } else { peek_tail(sb, bb) }
            } else {
                0
            };
            let mut ub = 0u64;
            if (ce as i32) < 0 {
                if cl == 0xFF {
                    let xa2 = if $fast && $ab <= $a_lim { peek_fast!($pa, $ab) } else { peek_tail($sa, $ab) };
                    let le = *ll_p.add((xa2 & TM) as usize);
                    let eb = (le >> 40) & 0xFF;
                    if eb > 24 {
                        return Err("invalid fast huff ll escape".to_string());
                    }
                    let elen = (le >> 32) & 0xFF;
                    let v = (xa2 >> elen) & ((1u64 << eb) - 1);
                    ll = (le as u32 as usize).saturating_add(v as usize);
                    $ab += elen + eb;
                }
                if cm == 0xFF {
                    let xb_ml = if AL && !SEP_AL {
                        xb
                    } else if $fast && b_pad && bb <= b_lim {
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
            }
            let olen = oe.len as u64;
            let oeb = oe.eb;
            let xc = $xc >> olen;
            $cb += olen;
            let lrep = rp0 as usize;
            let off: usize;
            if oeb < 0xFE {
                let v = if AL && oeb >= ALIGN_BITS as u8 {
                    let k = (oeb - ALIGN_BITS as u8) as u64;
                    let hi = (xc & ((1u64 << k) - 1)) as usize;
                    $cb += k;
                    if SEP_AL {
                        let ae = *al_p.add(((xc >> k) & TM) as usize);
                        $cb += (ae & 0xFF) as u64;
                        (hi << ALIGN_BITS) | ((ae >> 8) & 15) as usize
                    } else {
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
                    }
                } else {
                    let k = oeb as u64;
                    $cb += k;
                    (xc & ((1u64 << k) - 1)) as usize
                };
                let d32 = oe.base + v as u32;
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
            let rem = end_op - op_now;
            if ((ce as i32) < 0 || op_now + 91 > end_op) && (ll > rem || ml > rem - ll) {
                return Err("fast huff sequence out of bounds".to_string());
            }
            if off > op_now + ll || off > window {
                return Err("fast huff sequence out of bounds".to_string());
            }
            op_now += ll + ml;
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
    if has_pad {
        while idx + 2 <= nseq {
            if (ab0 > a0_lim) | (ab1 > a1_lim) | (!SEP_AL && bb > b_lim) | (cb0 > c0_lim) | (cb1 > c1_lim) {
                break;
            }
            // Issue ALL 4 independent bitstream loads + ALL 4 LUT loads upfront!
            let xa0 = peek_fast!(pa0, ab0);
            let xc0 = peek_fast!(pc0, cb0);
            let xa1 = peek_fast!(pa1, ab1);
            let xc1 = peek_fast!(pc1, cb1);
            let ce0 = *cmd_p.add((xa0 & TM) as usize);
            let oe0 = *of_p.add((xc0 & TM) as usize);
            let ce1 = *cmd_p.add((xa1 & TM) as usize);
            let oe1 = *of_p.add((xc1 & TM) as usize);

            let s0 = finish_one!(xa0, xc0, ce0, oe0, sa0, pa0, ab0, a0_lim, sc0, cb0, true);
            let s1 = finish_one!(xa1, xc1, ce1, oe1, sa1, pa1, ab1, a1_lim, sc1, cb1, true);
            exec_one!(s0);
            exec_one!(s1);
            idx += 2;
        }
    }
    while idx < nseq {
        let s = if (idx & 1) == 0 {
            let xa = peek_tail(sa0, ab0);
            let xc = peek_tail(sc0, cb0);
            let ce = *cmd_p.add((xa & TM) as usize);
            let oe = *of_p.add((xc & TM) as usize);
            finish_one!(xa, xc, ce, oe, sa0, pa0, ab0, a0_lim, sc0, cb0, false)
        } else {
            let xa = peek_tail(sa1, ab1);
            let xc = peek_tail(sc1, cb1);
            let ce = *cmd_p.add((xa & TM) as usize);
            let oe = *of_p.add((xc & TM) as usize);
            finish_one!(xa, xc, ce, oe, sa1, pa1, ab1, a1_lim, sc1, cb1, false)
        };
        exec_one!(s);
        idx += 1;
    }
    if ab0 > a0_end || ab1 > a1_end || bb > b_end || cb0 > c0_end || cb1 > c1_end {
        return Err("fast huff ilp2 bitstream overrun".to_string());
    }
    st.op = d.offset_from(out_ptr) as usize;
    st.lp = lp;
    st.reps = [rp0, rp1, rp2];
    Ok(())
}
