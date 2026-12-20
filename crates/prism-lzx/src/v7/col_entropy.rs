#![forbid(unsafe_code)]
//! Self-contained pure-Rust columnar entropy coder for `PZS\x07` structured transforms.
//! Features:
//! - Reusable `Scratch` (zero per-column heap allocs for hash tables, tokens, and tANS buffers)
//! - Adaptive `TABLE_LOG` (`9` = 2 KiB for <4 KiB, `10` = 4 KiB for <24 KiB, `11` = 8 KiB for >=24 KiB)
//! - `TAG_QUAD2_TANS` (4 symbols/byte when max<=3) & `TAG_PAIR4_TANS` (2 symbols/byte when max<=15)
//!   capturing Markov/joint correlations at 2-4x the speed of byte-level tANS with zero hash table
//! - RLE-sym, RLE-zero + tANS4, 1/2/4-bit bitpack, size-scaled hash-4 LZ (`rep0` + 8B compare),
//!   and level-gated 8-bucket Order-1 context tANS (`level >= 5`).

const MIN_TABLE_LOG: u32 = 8;
const MAX_TABLE_LOG: u32 = 11;
const MAX_TABLE_SIZE: usize = 1 << MAX_TABLE_LOG;

const TAG_RAW: u8 = 0;
const TAG_CONST: u8 = 1;
const TAG_RLE_SYM: u8 = 2;
const TAG_TANS4: u8 = 3;
const TAG_RLE_ZERO_TANS4: u8 = 4;
const TAG_BITPACK: u8 = 5;
const TAG_MINI_LZ: u8 = 6;
const TAG_ORD1_TANS: u8 = 7;
const TAG_PACK_K_TANS: u8 = 8;

const MAX_DECODE_GUARD: usize = 512 * 1024 * 1024;
const LZ_WINDOW: usize = 256 * 1024;

#[inline]
fn spread_step(table_size: usize) -> usize {
    (table_size >> 1) + (table_size >> 3) + 3
}

#[inline]
fn choose_table_log(len: usize) -> u32 {
    if len < 2048 {
        8
    } else if len < 8192 {
        9
    } else if len < 24576 {
        10
    } else {
        11
    }
}

/// Reusable encoder workspace to avoid allocating/zeroing hash and tANS tables per column.
pub struct Scratch {
    lz_tab: Vec<u32>,
    tokens: Vec<u8>,
    extras: Vec<u8>,
    residuals: Vec<i64>,
    state_tab: [u16; MAX_TABLE_SIZE],
    enc_sym: [TansEncSym; 256],
    bits_out: Vec<u8>,
    packed_small: Vec<u8>,
    pack_bkts: [Vec<u8>; 6],
    block_tmp: Vec<u8>,
    vb: Vec<u8>,
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            lz_tab: Vec::new(),
            tokens: Vec::new(),
            extras: Vec::new(),
            residuals: Vec::new(),
            state_tab: [0u16; MAX_TABLE_SIZE],
            enc_sym: [TansEncSym {
                cum: 0,
                max_bits: 0,
                threshold: 0,
            }; 256],
            bits_out: Vec::new(),
            packed_small: Vec::new(),
            pack_bkts: std::array::from_fn(|_| Vec::new()),
            block_tmp: Vec::new(),
            vb: Vec::new(),
        }
    }
}

#[inline]
pub fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
pub fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    if let Some(&b) = data.get(*pos) {
        if b < 0x80 {
            *pos += 1;
            return Ok(b as u64);
        }
    }
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *data.get(*pos).ok_or_else(|| "truncated varint".to_string())?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && b > 1) || (b == 0 && shift > 0) {
            return Err("invalid varint".to_string());
        }
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

#[inline]
pub fn zig(n: i64) -> u64 {
    ((n << 1) ^ (n >> 63)) as u64
}

#[inline]
pub fn unzig(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

#[inline]
pub fn int_token(z: u64) -> (u8, u8, u64) {
    if z < 64 {
        (z as u8, 0, 0)
    } else {
        let k = 63 - z.leading_zeros();
        let top = (z >> (k - 1)) & 1;
        let tok = 64 + (((k - 6) << 1) | (top as u32)) as u8;
        let extra_bits = (k - 1) as u8;
        let extra = z & ((1u64 << extra_bits) - 1);
        (tok, extra_bits, extra)
    }
}

#[inline]
pub fn int_token_base(tok: u8) -> Result<(u64, u8), String> {
    if tok < 64 {
        Ok((tok as u64, 0))
    } else if tok < 180 {
        let rel = (tok - 64) as u32;
        let k = 6 + (rel >> 1);
        let top = (rel & 1) as u64;
        let base = (2u64 + top) << (k - 1);
        Ok((base, (k - 1) as u8))
    } else {
        Err("invalid integer token".to_string())
    }
}

#[derive(Clone, Copy)]
struct BitWriterLsb {
    acc: u64,
    bits: u32,
}

impl BitWriterLsb {
    #[inline]
    fn new() -> Self {
        Self { acc: 0, bits: 0 }
    }

    #[inline(always)]
    fn write(&mut self, val: u64, nbits: u32, out: &mut Vec<u8>) {
        if nbits == 0 {
            return;
        }
        let mask = if nbits == 64 { u64::MAX } else { (1u64 << nbits) - 1 };
        let v = val & mask;
        if self.bits + nbits <= 64 {
            self.acc |= v << self.bits;
            self.bits += nbits;
            if self.bits >= 32 {
                out.extend_from_slice(&(self.acc as u32).to_le_bytes());
                self.acc >>= 32;
                self.bits -= 32;
            }
        } else {
            let take = 64 - self.bits;
            self.acc |= v << self.bits;
            out.extend_from_slice(&self.acc.to_le_bytes());
            self.acc = v >> take;
            self.bits = nbits - take;
            if self.bits >= 32 {
                out.extend_from_slice(&(self.acc as u32).to_le_bytes());
                self.acc >>= 32;
                self.bits -= 32;
            }
        }
    }

    #[inline(always)]
    fn write_tans(&mut self, val: u32, nbits: u32, out: &mut Vec<u8>) {
        // Caller guarantees `self.bits < 32` and `nbits <= 11`, so `self.bits + nbits <= 42 < 64`.
        self.acc |= (val as u64) << self.bits;
        self.bits += nbits;
        if self.bits >= 32 {
            out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn finish_with_sentinel(mut self, out: &mut Vec<u8>) {
        self.acc |= 1u64 << self.bits;
        self.bits += 1;
        while self.bits > 0 {
            out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
    }

    #[inline]
    fn finish_zero_padded(mut self, out: &mut Vec<u8>) {
        while self.bits > 0 {
            out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits = self.bits.saturating_sub(8);
        }
    }
}

struct BitReaderRev<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReaderRev<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        let Some(&last) = data.last() else {
            return Err("empty tANS bitstream".to_string());
        };
        if last == 0 {
            return Err("missing tANS sentinel bit".to_string());
        }
        let sentinel_bit = 7 - last.leading_zeros();
        let mut br = Self {
            data,
            pos: data.len() - 1,
            acc: (last & ((1u8 << sentinel_bit) - 1)) as u64,
            bits: sentinel_bit,
        };
        br.refill();
        Ok(br)
    }

    #[inline]
    fn refill(&mut self) {
        if self.bits <= 31 && self.pos >= 4 {
            self.pos -= 4;
            let w = u32::from_be_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]);
            // Bytes are read in reverse order so byte[pos+3] is loaded first (most significant).
            self.acc = (self.acc << 32) | (w.swap_bytes() as u64);
            self.bits += 32;
        }
        if self.bits <= 47 && self.pos >= 2 {
            self.pos -= 2;
            let w = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
            self.acc = (self.acc << 16) | (w.swap_bytes() as u64);
            self.bits += 16;
        }
        if self.bits <= 55 && self.pos >= 1 {
            self.pos -= 1;
            self.acc = (self.acc << 8) | (self.data[self.pos] as u64);
            self.bits += 8;
        }
    }

    /// Branchless fast read. Caller MUST ensure `self.bits >= nbits` and `self.bits <= 63`.
    #[inline(always)]
    fn read_fast(&mut self, nbits: u32) -> u32 {
        self.bits -= nbits;
        let v = (self.acc >> self.bits) as u32;
        self.acc &= (1u64 << self.bits) - 1;
        v
    }

    #[inline]
    fn read(&mut self, nbits: u32) -> Result<u32, String> {
        if nbits == 0 {
            return Ok(0);
        }
        if self.bits < nbits {
            self.refill();
            if self.bits < nbits {
                return Err("truncated tANS bitstream".to_string());
            }
        }
        self.bits -= nbits;
        let v = (self.acc >> self.bits) as u32;
        self.acc &= (1u64 << self.bits) - 1;
        Ok(v)
    }
}

struct BitReaderLsb<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReaderLsb<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.acc |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read(&mut self, nbits: u32) -> Result<u64, String> {
        if nbits == 0 {
            return Ok(0);
        }
        if self.bits < nbits {
            self.refill();
            if self.bits < nbits {
                let have = self.bits;
                let mut val = self.acc;
                let mut rem = nbits - have;
                let mut shift = have;
                self.acc = 0;
                self.bits = 0;
                while rem > 0 {
                    let b = *self.data.get(self.pos).ok_or_else(|| "truncated extra bits".to_string())?;
                    self.pos += 1;
                    if rem >= 8 {
                        val |= (b as u64) << shift;
                        shift += 8;
                        rem -= 8;
                    } else {
                        val |= ((b & ((1u8 << rem) - 1)) as u64) << shift;
                        self.acc = (b >> rem) as u64;
                        self.bits = 8 - rem;
                        rem = 0;
                    }
                }
                return Ok(val);
            }
        }
        let mask = if nbits == 64 { u64::MAX } else { (1u64 << nbits) - 1 };
        let v = self.acc & mask;
        self.acc >>= nbits;
        self.bits -= nbits;
        Ok(v)
    }
}

#[derive(Clone, Copy)]
struct TansDecEntry {
    next_base: u16,
    sym: u8,
    nbits: u8,
}

#[derive(Clone, Copy)]
struct TansEncSym {
    cum: u16,
    max_bits: u8,
    threshold: u16,
}

fn normalize_counts(freq: &[u64; 256], total: u64, table_size: usize, norm: &mut [u16; 256]) -> usize {
    let mut active = 0usize;
    let mut used = 0i64;
    let mut max_sym = 0usize;
    let mut max_f = 0u64;
    let ts = table_size as u128;
    let half = (total as u128) >> 1;
    let tot = total as u128;
    for s in 0..256 {
        let f = freq[s];
        if f == 0 {
            norm[s] = 0;
            continue;
        }
        active += 1;
        if f > max_f {
            max_f = f;
            max_sym = s;
        }
        let scaled = (((f as u128) * ts + half) / tot).max(1) as i64;
        let clamped = scaled.min((table_size - 1) as i64);
        norm[s] = clamped as u16;
        used += clamped;
    }
    if active <= 1 {
        return active;
    }
    let mut diff = used - table_size as i64;
    if diff > 0 {
        let take = diff.min((norm[max_sym] as i64) - 1);
        norm[max_sym] -= take as u16;
        diff -= take;
        if diff > 0 {
            let mut order: Vec<usize> = (0..256).filter(|&s| norm[s] > 1).collect();
            order.sort_unstable_by(|&a, &b| norm[b].cmp(&norm[a]));
            while diff > 0 {
                let mut moved = false;
                for &s in &order {
                    if norm[s] > 1 {
                        let d = diff.min((norm[s] as i64) - 1);
                        norm[s] -= d as u16;
                        diff -= d;
                        moved = true;
                        if diff == 0 {
                            break;
                        }
                    }
                }
                if !moved {
                    break;
                }
            }
        }
    } else if diff < 0 {
        norm[max_sym] = (norm[max_sym] as i64 - diff) as u16;
    }
    active
}

fn build_tans_enc_into(
    norm: &[u16; 256],
    table_log: u32,
    enc_sym: &mut [TansEncSym; 256],
    state_tab: &mut [u16],
) -> Result<(), String> {
    let table_size = 1usize << table_log;
    let mask = table_size - 1;
    let step = spread_step(table_size);
    let mut sum = 0usize;
    let mut active = 0usize;
    let mut cum_start = [0u16; 256];
    for s in 0..256 {
        let f = norm[s] as usize;
        if f > 0 {
            if f >= table_size {
                return Err("tANS frequency >= table_size".to_string());
            }
            cum_start[s] = sum as u16;
            let h = 31 - (f as u32).leading_zeros();
            let max_bits = table_log - h;
            enc_sym[s] = TansEncSym {
                cum: sum as u16,
                max_bits: max_bits as u8,
                threshold: (f << max_bits) as u16,
            };
            sum += f;
            active += 1;
        }
    }
    if sum != table_size || active < 2 {
        return Err("invalid tANS normalized sum".to_string());
    }
    let mut pos = 0usize;
    for s in 0..256 {
        let f = norm[s] as usize;
        let base = cum_start[s] as usize;
        for j in 0..f {
            state_tab[base + j] = pos as u16;
            pos = (pos + step) & mask;
        }
    }
    Ok(())
}

fn build_tans_dec_table(
    norm: &[u16; 256],
    table_log: u32,
    dec_tab: &mut [TansDecEntry],
) -> Result<(), String> {
    let table_size = 1usize << table_log;
    let mask = table_size - 1;
    let step = spread_step(table_size);
    let mut sum = 0usize;
    let mut active = 0usize;
    for &fv in norm {
        let f = fv as usize;
        if f > 0 {
            if f >= table_size {
                return Err("tANS frequency >= table_size".to_string());
            }
            sum += f;
            active += 1;
        }
    }
    if sum != table_size || active < 2 {
        return Err("invalid tANS normalized sum".to_string());
    }
    let mut pos = 0usize;
    for s in 0..256 {
        let f = norm[s] as usize;
        for j in 0..f {
            let sub_state = (f + j) as u32;
            let k = 31 - sub_state.leading_zeros();
            let nbits = table_log - k;
            let next_base = ((sub_state << nbits) as usize) - table_size;
            dec_tab[pos] = TansDecEntry {
                next_base: next_base as u16,
                sym: s as u8,
                nbits: nbits as u8,
            };
            pos = (pos + step) & mask;
        }
    }
    Ok(())
}

fn write_norm_table(norm: &[u16; 256], out: &mut Vec<u8>) {
    let active_count = norm.iter().filter(|&&v| v > 0).count();
    if active_count <= 48 {
        out.push(0);
        out.push(active_count as u8);
        for (s, &v) in norm.iter().enumerate() {
            if v > 0 {
                out.push(s as u8);
                write_varint(out, v as u64);
            }
        }
    } else {
        out.push(1);
        let first = norm.iter().position(|&v| v > 0).unwrap();
        let last = norm.iter().rposition(|&v| v > 0).unwrap();
        out.push(first as u8);
        out.push(last as u8);
        for &v in &norm[first..=last] {
            write_varint(out, v as u64);
        }
    }
}

fn read_norm_table(data: &[u8], pos: &mut usize, table_size: usize) -> Result<[u16; 256], String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated tANS table".to_string())?;
    *pos += 1;
    let mut norm = [0u16; 256];
    match mode {
        0 => {
            let count = *data.get(*pos).ok_or_else(|| "truncated tANS count".to_string())? as usize;
            *pos += 1;
            if count < 2 {
                return Err("invalid sparse tANS count".to_string());
            }
            for _ in 0..count {
                let s = *data.get(*pos).ok_or_else(|| "truncated tANS sym".to_string())? as usize;
                *pos += 1;
                let v = read_varint(data, pos)?;
                if v == 0 || v >= table_size as u64 || norm[s] != 0 {
                    return Err("invalid sparse tANS freq".to_string());
                }
                norm[s] = v as u16;
            }
        }
        1 => {
            let end = pos.checked_add(2).ok_or_else(|| "tANS range overflow".to_string())?;
            let pair = data.get(*pos..end).ok_or_else(|| "truncated tANS range".to_string())?;
            let (first, last) = (pair[0] as usize, pair[1] as usize);
            *pos = end;
            if first > last {
                return Err("invalid dense tANS range".to_string());
            }
            for slot in &mut norm[first..=last] {
                let v = read_varint(data, pos)?;
                if v >= table_size as u64 {
                    return Err("invalid dense tANS freq".to_string());
                }
                *slot = v as u16;
            }
        }
        _ => return Err("unknown tANS table mode".to_string()),
    }
    Ok(norm)
}

fn encode_tans4_body(
    input: &[u8],
    freq: &[u64; 256],
    table_log: u32,
    sc: &mut Scratch,
    out: &mut Vec<u8>,
) -> bool {
    let table_size = 1usize << table_log;
    let mut norm = [0u16; 256];
    if normalize_counts(freq, input.len() as u64, table_size, &mut norm) < 2 {
        return false;
    }
    if build_tans_enc_into(&norm, table_log, &mut sc.enc_sym, &mut sc.state_tab[..table_size]).is_err() {
        return false;
    }
    out.push(table_log as u8);
    write_norm_table(&norm, out);
    let mut bw = BitWriterLsb::new();
    sc.bits_out.clear();
    if sc.bits_out.capacity() < input.len() / 2 + 16 {
        sc.bits_out.reserve(input.len() / 2 + 16);
    }
    let ts_u32 = table_size as u32;
    let rem = input.len() & 3;
    let mut st = [0u16; 4];
    for i in (input.len() - rem..input.len()).rev() {
        let lane = i & 3;
        let sym = input[i] as usize;
        let info = sc.enc_sym[sym];
        let x = st[lane] as u32 + ts_u32;
        let nb = if x >= info.threshold as u32 {
            info.max_bits as u32
        } else {
            (info.max_bits - 1) as u32
        };
        if nb > 0 {
            bw.write((x & ((1u32 << nb) - 1)) as u64, nb, &mut sc.bits_out);
        }
        st[lane] = sc.state_tab[info.cum as usize + (x >> nb) as usize - norm[sym] as usize];
    }
    let (mut st0, mut st1, mut st2, mut st3) = (st[0], st[1], st[2], st[3]);
    let state_tab = &sc.state_tab[..table_size];
    let enc_sym = &sc.enc_sym;
    let bits_out = &mut sc.bits_out;
    for chunk in input[..input.len() - rem].chunks_exact(4).rev() {
        macro_rules! enc_lane {
            ($st:ident, $b:expr) => {{
                let sym = $b as usize;
                let info = enc_sym[sym];
                let x = $st as u32 + ts_u32;
                let nb = info.max_bits as u32 - u32::from(x < info.threshold as u32);
                bw.write_tans(x & ((1u32 << nb) - 1), nb, bits_out);
                $st = state_tab[info.cum as usize + (x >> nb) as usize - norm[sym] as usize];
            }};
        }
        enc_lane!(st3, chunk[3]);
        enc_lane!(st2, chunk[2]);
        enc_lane!(st1, chunk[1]);
        enc_lane!(st0, chunk[0]);
    }
    for s in [st0, st1, st2, st3] {
        out.extend_from_slice(&s.to_le_bytes());
    }
    bw.finish_with_sentinel(&mut sc.bits_out);
    write_varint(out, sc.bits_out.len() as u64);
    out.extend_from_slice(&sc.bits_out);
    true
}

fn decode_tans4_body_into(
    data: &[u8],
    pos: &mut usize,
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let table_log = *data.get(*pos).ok_or_else(|| "truncated tANS log".to_string())? as u32;
    *pos += 1;
    if !(MIN_TABLE_LOG..=MAX_TABLE_LOG).contains(&table_log) {
        return Err("invalid tANS table_log".to_string());
    }
    let table_size = 1usize << table_log;
    let norm = read_norm_table(data, pos, table_size)?;
    let mut dec_buf = [TansDecEntry {
        next_base: 0,
        sym: 0,
        nbits: 0,
    }; MAX_TABLE_SIZE];
    let dec_tab = &mut dec_buf[..table_size];
    build_tans_dec_table(&norm, table_log, dec_tab)?;
    if data.len().saturating_sub(*pos) < 8 {
        return Err("truncated tANS states".to_string());
    }
    let mut st = [0usize; 4];
    for lane in 0..4 {
        st[lane] = u16::from_le_bytes([data[*pos + lane * 2], data[*pos + lane * 2 + 1]]) as usize;
        if st[lane] >= table_size {
            return Err("invalid tANS initial state".to_string());
        }
    }
    *pos += 8;
    let blen = usize::try_from(read_varint(data, pos)?).map_err(|_| "tANS len overflow".to_string())?;
    let end = pos.checked_add(blen).ok_or_else(|| "tANS len overflow".to_string())?;
    let bits = data.get(*pos..end).ok_or_else(|| "truncated tANS payload".to_string())?;
    *pos = end;

    let mut br = BitReaderRev::new(bits)?;
    let start = out.len();
    let new_len = start.checked_add(expected_len).ok_or_else(|| "tANS out overflow".to_string())?;
    out.resize(new_len, 0);
    let dst = &mut out[start..new_len];
    let chunks = expected_len / 4;
    let (mut st0, mut st1, mut st2, mut st3) = (st[0], st[1], st[2], st[3]);
    for out4 in dst[..chunks * 4].chunks_exact_mut(4) {
        if br.bits < 44 {
            br.refill();
        }
        let e0 = dec_tab[st0];
        let e1 = dec_tab[st1];
        let e2 = dec_tab[st2];
        let e3 = dec_tab[st3];
        out4[0] = e0.sym;
        out4[1] = e1.sym;
        out4[2] = e2.sym;
        out4[3] = e3.sym;
        if br.bits >= 44 {
            // `br.bits` is guaranteed in `44..=63` and sum of 4 `nbits` <= 44 (`table_log <= 11`).
            st0 = e0.next_base as usize + br.read_fast(e0.nbits as u32) as usize;
            st1 = e1.next_base as usize + br.read_fast(e1.nbits as u32) as usize;
            st2 = e2.next_base as usize + br.read_fast(e2.nbits as u32) as usize;
            st3 = e3.next_base as usize + br.read_fast(e3.nbits as u32) as usize;
        } else {
            st0 = e0.next_base as usize + br.read(e0.nbits as u32)? as usize;
            st1 = e1.next_base as usize + br.read(e1.nbits as u32)? as usize;
            st2 = e2.next_base as usize + br.read(e2.nbits as u32)? as usize;
            st3 = e3.next_base as usize + br.read(e3.nbits as u32)? as usize;
        }
    }
    st = [st0, st1, st2, st3];
    for i in (chunks * 4)..expected_len {
        let lane = i & 3;
        let e = dec_tab[st[lane]];
        dst[i] = e.sym;
        st[lane] = e.next_base as usize + br.read(e.nbits as u32)? as usize;
    }
    Ok(())
}

fn decode_tans4_body(data: &[u8], pos: &mut usize, expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("tANS output too large".to_string());
    }
    let mut out = Vec::with_capacity(expected_len);
    decode_tans4_body_into(data, pos, expected_len, &mut out)?;
    Ok(out)
}

fn rle_sym_encode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 8);
    let mut i = 0usize;
    while i < input.len() {
        let b = input[i];
        let mut j = i + 1;
        while j < input.len() && input[j] == b {
            j += 1;
        }
        out.push(b);
        write_varint(&mut out, (j - i - 1) as u64);
        i = j;
    }
    out
}

fn rle_sym_decode(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("RLE output too large".to_string());
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    while pos < data.len() {
        let b = data[pos];
        pos += 1;
        let run = usize::try_from(read_varint(data, &mut pos)?)
            .ok()
            .and_then(|r| r.checked_add(1))
            .ok_or_else(|| "RLE run overflow".to_string())?;
        if run > expected_len.saturating_sub(out.len()) {
            return Err("RLE output overrun".to_string());
        }
        out.resize(out.len() + run, b);
    }
    if out.len() != expected_len {
        return Err("RLE length mismatch".to_string());
    }
    Ok(out)
}

fn rle_zero_encode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 8);
    let mut i = 0usize;
    while i < input.len() {
        if input[i] == 0 {
            let mut j = i + 1;
            while j < input.len() && input[j] == 0 {
                j += 1;
            }
            out.push(0);
            write_varint(&mut out, (j - i - 1) as u64);
            i = j;
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    out
}

fn rle_zero_decode(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("RLE-zero output too large".to_string());
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    while pos < data.len() {
        let b = data[pos];
        pos += 1;
        if b == 0 {
            let run = usize::try_from(read_varint(data, &mut pos)?)
                .ok()
                .and_then(|r| r.checked_add(1))
                .ok_or_else(|| "RLE-zero run overflow".to_string())?;
            if run > expected_len.saturating_sub(out.len()) {
                return Err("RLE-zero output overrun".to_string());
            }
            out.resize(out.len() + run, 0);
        } else {
            if out.len() >= expected_len {
                return Err("RLE-zero literal overrun".to_string());
            }
            out.push(b);
        }
    }
    if out.len() != expected_len {
        return Err("RLE-zero length mismatch".to_string());
    }
    Ok(out)
}

fn try_bitpack(input: &[u8], max_val: u8) -> Option<Vec<u8>> {
    let bits = if max_val <= 1 {
        1u8
    } else if max_val <= 3 {
        2u8
    } else if max_val <= 15 {
        4u8
    } else {
        return None;
    };
    let per_byte = (8 / bits) as usize;
    let packed_len = input.len().div_ceil(per_byte);
    let mut out = vec![0u8; 1 + packed_len];
    out[0] = bits;
    let mask = (1u8 << bits) - 1;
    let dst = &mut out[1..];
    for (i, &v) in input.iter().enumerate() {
        dst[i / per_byte] |= (v & mask) << ((i % per_byte) * bits as usize);
    }
    Some(out)
}

fn decode_bitpack(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let bits = *data.first().ok_or_else(|| "truncated bitpack".to_string())?;
    if !matches!(bits, 1 | 2 | 4) {
        return Err("invalid bitpack width".to_string());
    }
    let per_byte = (8 / bits) as usize;
    let need = expected_len.div_ceil(per_byte);
    let src = data.get(1..).ok_or_else(|| "truncated bitpack body".to_string())?;
    if src.len() != need {
        return Err("bitpack length mismatch".to_string());
    }
    let mask = (1u8 << bits) - 1;
    let mut out = Vec::with_capacity(expected_len);
    for i in 0..expected_len {
        out.push((src[i / per_byte] >> ((i % per_byte) * bits as usize)) & mask);
    }
    Ok(out)
}

/// Packs `k` symbols of alphabet `0..radix` (`radix^k <= 256`) per byte (big-endian digits so
/// `packed % radix` is the last symbol of the group for exact order-1 context conditioning).
#[inline]
fn pack_k_params(max_val: u8) -> Option<(u8, u8)> {
    match max_val {
        0..=1 => Some((2, 8)),
        2 => Some((3, 5)),
        3 => Some((4, 4)),
        4 => Some((5, 3)),
        5 => Some((6, 3)),
        6..=15 => Some((16, 2)),
        _ => None,
    }
}

#[inline]
fn valid_pack_k(radix: u8, k: u8) -> bool {
    matches!(
        (radix, k),
        (2, 8) | (3, 5) | (4, 3) | (4, 4) | (5, 3) | (6, 3) | (16, 2)
    )
}

static UNPACK_3_5: [[u8; 5]; 243] = {
    let mut t = [[0u8; 5]; 243];
    let mut i = 0;
    while i < 243 {
        let mut q = i;
        let mut j = 5;
        while j > 0 {
            j -= 1;
            t[i][j] = (q % 3) as u8;
            q /= 3;
        }
        i += 1;
    }
    t
};

static UNPACK_4_3: [[u8; 3]; 64] = {
    let mut t = [[0u8; 3]; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = [((i >> 4) & 3) as u8, ((i >> 2) & 3) as u8, (i & 3) as u8];
        i += 1;
    }
    t
};

static UNPACK_5_3: [[u8; 3]; 125] = {
    let mut t = [[0u8; 3]; 125];
    let mut i = 0;
    while i < 125 {
        let mut q = i;
        let mut j = 3;
        while j > 0 {
            j -= 1;
            t[i][j] = (q % 5) as u8;
            q /= 5;
        }
        i += 1;
    }
    t
};

static UNPACK_6_3: [[u8; 3]; 216] = {
    let mut t = [[0u8; 3]; 216];
    let mut i = 0;
    while i < 216 {
        let mut q = i;
        let mut j = 3;
        while j > 0 {
            j -= 1;
            t[i][j] = (q % 6) as u8;
            q /= 6;
        }
        i += 1;
    }
    t
};

fn encode_pack_k(input: &[u8], radix: u8, k: u8, ctx_mode: u8, sc: &mut Scratch, out: &mut Vec<u8>) -> bool {
    let ks = k as usize;
    let n_groups = input.len() / ks;
    if n_groups < 16 {
        return false;
    }
    let mut packed = std::mem::take(&mut sc.packed_small);
    packed.clear();
    packed.reserve(n_groups);
    let mut pfreq = [0u64; 256];
    let rem = &input[n_groups * ks..];
    match (radix, k) {
        (2, 8) => {
            for c in input.chunks_exact(8) {
                let v = (c[0] << 7) | (c[1] << 6) | (c[2] << 5) | (c[3] << 4)
                    | (c[4] << 3) | (c[5] << 2) | (c[6] << 1) | c[7];
                pfreq[v as usize] += 1;
                packed.push(v);
            }
        }
        (4, 4) => {
            for c in input.chunks_exact(4) {
                let v = (c[0] << 6) | (c[1] << 4) | (c[2] << 2) | c[3];
                pfreq[v as usize] += 1;
                packed.push(v);
            }
        }
        (16, 2) => {
            for c in input.chunks_exact(2) {
                let v = (c[0] << 4) | c[1];
                pfreq[v as usize] += 1;
                packed.push(v);
            }
        }
        _ => {
            let r = radix;
            for c in input.chunks_exact(ks) {
                let mut v = 0u8;
                for &b in c {
                    v = v * r + b;
                }
                pfreq[v as usize] += 1;
                packed.push(v);
            }
        }
    }
    out.push(radix);
    out.push(k);
    out.push(ctx_mode);
    let ok = if ctx_mode == 0 {
        let tlog = choose_table_log(packed.len());
        encode_tans4_body(&packed, &pfreq, tlog, sc, out)
    } else {
        // Order-1 conditioning on previous group's last symbol (`prev % radix`), reusing `sc.pack_bkts`.
        let r = radix as usize;
        let mut buckets = std::mem::take(&mut sc.pack_bkts);
        for b in &mut buckets[..r] {
            b.clear();
        }
        let mut prev_sym = 0usize;
        for &g in &packed {
            buckets[prev_sym].push(g);
            prev_sym = (g as usize) % r;
        }
        let mut active = true;
        for b in &buckets[..r] {
            write_varint(out, b.len() as u64);
            if b.is_empty() {
                continue;
            }
            let first = b[0];
            if b.iter().all(|&x| x == first) {
                out.push(TAG_CONST);
                out.push(first);
                continue;
            }
            let mut bfreq = [0u64; 256];
            for &x in b {
                bfreq[x as usize] += 1;
            }
            let tlog = choose_table_log(b.len());
            let mut btmp = std::mem::take(&mut sc.block_tmp);
            btmp.clear();
            let encoded = b.len() >= 16 && encode_tans4_body(b, &bfreq, tlog, sc, &mut btmp);
            if encoded {
                out.push(TAG_TANS4);
                out.extend_from_slice(&btmp);
            } else {
                out.push(TAG_RAW);
                out.extend_from_slice(b);
            }
            sc.block_tmp = btmp;
            if out.len() >= input.len() {
                active = false;
                break;
            }
        }
        sc.pack_bkts = buckets;
        active
    };
    sc.packed_small = packed;
    if ok {
        out.extend_from_slice(rem);
    }
    ok
}

fn decode_pack_k_into(data: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Result<(), String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("pack_k output too large".to_string());
    }
    if data.len() < 3 {
        return Err("truncated pack_k header".to_string());
    }
    let (radix, k, ctx_mode) = (data[0], data[1], data[2]);
    if !valid_pack_k(radix, k) || ctx_mode > 1 || (ctx_mode == 1 && radix > 6) {
        return Err("invalid pack_k header".to_string());
    }
    let ks = k as usize;
    let n_groups = expected_len / ks;
    let rem_len = expected_len % ks;
    let mut pos = 3usize;
    let packed = if ctx_mode == 0 {
        decode_tans4_body(data, &mut pos, n_groups)?
    } else {
        let r = radix as usize;
        let mut buckets: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::new());
        let mut total = 0usize;
        for bkt in &mut buckets[..r] {
            let blen = usize::try_from(read_varint(data, &mut pos)?)
                .map_err(|_| "pack_k bkt overflow".to_string())?;
            if blen > n_groups.saturating_sub(total) {
                return Err("pack_k bkt overrun".to_string());
            }
            total += blen;
            if blen == 0 {
                continue;
            }
            let tag = *data.get(pos).ok_or_else(|| "truncated pack_k bkt tag".to_string())?;
            pos += 1;
            match tag {
                TAG_CONST => {
                    let v = *data.get(pos).ok_or_else(|| "truncated pack_k const".to_string())?;
                    pos += 1;
                    bkt.resize(blen, v);
                }
                TAG_TANS4 => decode_tans4_body_into(data, &mut pos, blen, bkt)?,
                TAG_RAW => {
                    let end = pos.checked_add(blen).ok_or_else(|| "pack_k raw overflow".to_string())?;
                    let sl = data.get(pos..end).ok_or_else(|| "truncated pack_k raw".to_string())?;
                    bkt.extend_from_slice(sl);
                    pos = end;
                }
                _ => return Err("invalid pack_k bkt tag".to_string()),
            }
        }
        if total != n_groups {
            return Err("pack_k group total mismatch".to_string());
        }
        let mut cursors = [0usize; 6];
        let mut merged = Vec::with_capacity(n_groups);
        let mut prev_sym = 0usize;
        for _ in 0..n_groups {
            let bkt = &buckets[prev_sym];
            let ci = cursors[prev_sym];
            let g = *bkt.get(ci).ok_or_else(|| "pack_k ctx underrun".to_string())?;
            cursors[prev_sym] = ci + 1;
            merged.push(g);
            prev_sym = (g as usize) % r;
        }
        merged
    };
    let rem_end = pos.checked_add(rem_len).ok_or_else(|| "pack_k rem overflow".to_string())?;
    let rem = data.get(pos..rem_end).ok_or_else(|| "truncated pack_k tail".to_string())?;
    if rem_end != data.len() {
        return Err("trailing bytes in pack_k stream".to_string());
    }
    let start = out.len();
    out.reserve(expected_len);
    match (radix, k) {
        (2, 8) => {
            for v in packed {
                out.extend_from_slice(&[
                    (v >> 7) & 1, (v >> 6) & 1, (v >> 5) & 1, (v >> 4) & 1,
                    (v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1,
                ]);
            }
        }
        (4, 4) => {
            for v in packed {
                out.extend_from_slice(&[v >> 6, (v >> 4) & 3, (v >> 2) & 3, v & 3]);
            }
        }
        (16, 2) => {
            for v in packed {
                out.push(v >> 4);
                out.push(v & 0x0F);
            }
        }
        (3, 5) => {
            for v in packed {
                if (v as usize) >= 243 {
                    return Err("pack_k symbol out of range".to_string());
                }
                out.extend_from_slice(&UNPACK_3_5[v as usize]);
            }
        }
        (4, 3) => {
            for v in packed {
                if (v as usize) >= 64 {
                    return Err("pack_k symbol out of range".to_string());
                }
                out.extend_from_slice(&UNPACK_4_3[v as usize]);
            }
        }
        (5, 3) => {
            for v in packed {
                if (v as usize) >= 125 {
                    return Err("pack_k symbol out of range".to_string());
                }
                out.extend_from_slice(&UNPACK_5_3[v as usize]);
            }
        }
        (6, 3) => {
            for v in packed {
                if (v as usize) >= 216 {
                    return Err("pack_k symbol out of range".to_string());
                }
                out.extend_from_slice(&UNPACK_6_3[v as usize]);
            }
        }
        _ => return Err("invalid pack_k radix".to_string()),
    }
    out.extend_from_slice(rem);
    debug_assert_eq!(out.len() - start, expected_len);
    Ok(())
}

pub fn encode_bytes_scratch(input: &[u8], allow_lz: bool, allow_ord1: bool, sc: &mut Scratch, out: &mut Vec<u8>) {
    encode_bytes_inner(input, allow_lz, allow_ord1, sc, out);
}

fn encode_bytes_inner(input: &[u8], allow_lz: bool, allow_ord1: bool, sc: &mut Scratch, out: &mut Vec<u8>) {
    if input.is_empty() {
        out.push(TAG_RAW);
        return;
    }
    let first = input[0];
    let mut freq = [0u64; 256];
    let mut runs = 1usize;
    let mut max_val = first;
    let mut prev = first;
    for &b in input {
        freq[b as usize] += 1;
        if b > max_val {
            max_val = b;
        }
        if b != prev {
            runs += 1;
            prev = b;
        }
    }
    if runs == 1 {
        out.push(TAG_CONST);
        out.push(first);
        return;
    }

    let mut best_tag = TAG_RAW;
    let mut best_body: Vec<u8> = Vec::new();
    let mut best_len = input.len();
    let zeros = freq[0] as usize;

    // Fast flat-histogram bailout: if Renyi-2 collision probability is near uniform (H2 > ~7.5 bpb)
    // and runs are high, order-0 tANS/RLE/bitpack cannot beat raw bytes — skip straight to TAG_RAW.
    if !allow_ord1 && !allow_lz && input.len() >= 1024 && runs * 2 >= input.len() {
        let mut sq = 0u128;
        for &f in &freq {
            let v = f as u128;
            sq += v * v;
        }
        let n = input.len() as u128;
        if sq * 180 < n * n {
            out.push(TAG_RAW);
            out.extend_from_slice(input);
            return;
        }
    }

    // Fast path for very runny streams: skip expensive `encode_pack_k` passes when RLE crushes them.
    let mut rle_done = false;
    if runs <= 16 && runs * 3 < input.len() {
        let rle = rle_sym_encode(input);
        rle_done = true;
        if rle.len() < best_len {
            best_len = rle.len();
            best_tag = TAG_RLE_SYM;
            best_body = rle;
        }
        if !allow_ord1 && best_len * 128 < input.len() {
            out.push(best_tag);
            out.extend_from_slice(&best_body);
            return;
        }
    }

    // Pack k symbols/byte for tiny-alphabet streams (`max_val <= 15`):
    // captures multi-row Markov structure with 2-8x fewer tANS steps and zero hash table.
    let mut packed_won = false;
    let skip_pack_k = !allow_ord1 && rle_done && best_len <= 64 && best_len * 64 < input.len();
    if !skip_pack_k && input.len() >= 128 {
        if let Some((radix, k)) = pack_k_params(max_val) {
            let prefer_ctx_only = !allow_ord1 && radix <= 5 && input.len() >= 8192;
            if prefer_ctx_only {
                let k_ctx = if radix == 4 { 3 } else { k };
                let mut cand_ctx = Vec::with_capacity(best_len);
                sc.block_tmp.clear();
                if encode_pack_k(input, radix, k_ctx, 1, sc, &mut cand_ctx) && cand_ctx.len() < best_len {
                    best_len = cand_ctx.len();
                    best_tag = TAG_PACK_K_TANS;
                    best_body = cand_ctx;
                    packed_won = true;
                }
            }
            if !packed_won {
                let mut cand = Vec::with_capacity(best_len);
                sc.block_tmp.clear();
                if encode_pack_k(input, radix, k, 0, sc, &mut cand) && cand.len() < best_len {
                    best_len = cand.len();
                    best_tag = TAG_PACK_K_TANS;
                    best_body = cand;
                    packed_won = true;
                }
            }
            // Context-conditioned packing (`prev_last_sym`, 2..=6 tiny L1D-hot tables) crushes
            // smooth ternary/quaternary/quinary residual streams (e.g. tidal waves, logs, flags).
            if !prefer_ctx_only && radix <= 6 && input.len() >= 1024 {
                let k_ctx = if radix == 4 { 3 } else { k };
                let mut cand_ctx = Vec::with_capacity(best_len);
                sc.block_tmp.clear();
                if encode_pack_k(input, radix, k_ctx, 1, sc, &mut cand_ctx) && cand_ctx.len() < best_len {
                    best_len = cand_ctx.len();
                    best_tag = TAG_PACK_K_TANS;
                    best_body = cand_ctx;
                    packed_won = true;
                }
            }
        }
    }

    if !rle_done && runs * 3 < input.len() {
        let rle = rle_sym_encode(input);
        if rle.len() < best_len {
            best_len = rle.len();
            best_tag = TAG_RLE_SYM;
            best_body = rle;
        }
    }

    if input.len() >= 16 && max_val <= 15 && !packed_won {
        if let Some(bp) = try_bitpack(input, max_val) {
            if bp.len() < best_len {
                best_len = bp.len();
                best_tag = TAG_BITPACK;
                best_body = bp;
            }
        }
    }

    let fast_packed_done = packed_won && !allow_ord1 && best_len * 4 <= input.len() * 3;
    // Try fast byte-level tANS4 before LZ unless packed-k already crushed it at fast levels.
    if input.len() >= 32 && best_len > 16 && !fast_packed_done {
        let tlog = choose_table_log(input.len());
        let mut cand = Vec::with_capacity(best_len);
        if encode_tans4_body(input, &freq, tlog, sc, &mut cand) && cand.len() < best_len {
            best_len = cand.len();
            best_tag = TAG_TANS4;
            best_body = cand;
        }
    }

    // Only invoke LZ when the stream still looks worthwhile (skips <=7,440-row columns at L3).
    if allow_lz
        && !fast_packed_done
        && input.len() >= if allow_ord1 { 512 } else { 8_000 }
        && runs > 32
        && best_len > 128
        && (allow_ord1 || max_val > 15 || best_len * 6 > input.len())
    {
        let lz = mini_lz_encode(input, allow_ord1, sc);
        if lz.len() < best_len {
            best_len = lz.len();
            best_tag = TAG_MINI_LZ;
            best_body = lz;
        }
    }

    if allow_ord1 && input.len() >= 1024 && best_len > 64 && !packed_won {
        let mut ord1 = Vec::with_capacity(best_len);
        if encode_ord1_tans(input, sc, &mut ord1) && ord1.len() < best_len {
            best_len = ord1.len();
            best_tag = TAG_ORD1_TANS;
            best_body = ord1;
        }
    }

    if zeros * 2 >= input.len() && input.len() >= 32 && best_len > 16 {
        let rz = rle_zero_encode(input);
        if rz.len() * 5 < input.len() * 4 {
            let mut inner = Vec::with_capacity(rz.len() + 8);
            write_varint(&mut inner, rz.len() as u64);
            encode_bytes_no_rz(&rz, sc, &mut inner);
            if inner.len() < best_len {
                best_tag = TAG_RLE_ZERO_TANS4;
                best_body = inner;
            }
        }
    }

    out.push(best_tag);
    if best_tag == TAG_RAW {
        out.extend_from_slice(input);
    } else {
        out.extend_from_slice(&best_body);
    }
}

fn encode_bytes_no_rz(input: &[u8], sc: &mut Scratch, out: &mut Vec<u8>) {
    if input.is_empty() {
        out.push(TAG_RAW);
        return;
    }
    let first = input[0];
    let mut freq = [0u64; 256];
    let mut all_same = true;
    for &b in input {
        freq[b as usize] += 1;
        if b != first {
            all_same = false;
        }
    }
    if all_same {
        out.push(TAG_CONST);
        out.push(first);
        return;
    }
    let mut best_tag = TAG_RAW;
    let mut best_body = Vec::new();
    let mut best_len = input.len();
    if input.len() >= 32 {
        let tlog = choose_table_log(input.len());
        let mut cand = Vec::with_capacity(input.len());
        if encode_tans4_body(input, &freq, tlog, sc, &mut cand) && cand.len() < best_len {
            best_len = cand.len();
            best_tag = TAG_TANS4;
            best_body = cand;
        }
    }
    if best_tag == TAG_RAW {
        let rle = rle_sym_encode(input);
        if rle.len() < best_len {
            best_tag = TAG_RLE_SYM;
            best_body = rle;
        }
    }
    out.push(best_tag);
    if best_tag == TAG_RAW {
        out.extend_from_slice(input);
    } else {
        out.extend_from_slice(&best_body);
    }
}

pub fn decode_bytes(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("encoded stream output too large".to_string());
    }
    let mut out = Vec::with_capacity(expected_len);
    decode_bytes_depth(data, expected_len, true, true, &mut out)?;
    Ok(out)
}

pub fn decode_bytes_into(data: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Result<(), String> {
    decode_bytes_depth(data, expected_len, true, true, out)
}

fn decode_bytes_depth(
    data: &[u8],
    expected_len: usize,
    allow_rz: bool,
    allow_complex: bool,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("encoded stream output too large".to_string());
    }
    let tag = *data.first().ok_or_else(|| "empty encoded stream".to_string())?;
    let body = &data[1..];
    match tag {
        TAG_RAW => {
            if body.len() != expected_len {
                return Err("raw stream length mismatch".to_string());
            }
            out.extend_from_slice(body);
            Ok(())
        }
        TAG_CONST => {
            if body.len() != 1 {
                return Err("const stream length mismatch".to_string());
            }
            let new_len = out.len().checked_add(expected_len).ok_or_else(|| "const output overflow".to_string())?;
            out.resize(new_len, body[0]);
            Ok(())
        }
        TAG_RLE_SYM => {
            let v = rle_sym_decode(body, expected_len)?;
            out.extend_from_slice(&v);
            Ok(())
        }
        TAG_BITPACK => {
            let v = decode_bitpack(body, expected_len)?;
            out.extend_from_slice(&v);
            Ok(())
        }
        TAG_TANS4 => {
            let mut pos = 0usize;
            decode_tans4_body_into(body, &mut pos, expected_len, out)?;
            if pos != body.len() {
                return Err("trailing bytes in tANS stream".to_string());
            }
            Ok(())
        }
        TAG_PACK_K_TANS => decode_pack_k_into(body, expected_len, out),
        TAG_RLE_ZERO_TANS4 => {
            if !allow_rz {
                return Err("nested rle_zero rejected".to_string());
            }
            let mut pos = 0usize;
            let rz_len = usize::try_from(read_varint(body, &mut pos)?)
                .map_err(|_| "rz len overflow".to_string())?;
            if rz_len > expected_len.saturating_mul(2).saturating_add(16) || rz_len > MAX_DECODE_GUARD {
                return Err("rz len exceeds bound".to_string());
            }
            let mut rz = Vec::with_capacity(rz_len);
            decode_bytes_depth(&body[pos..], rz_len, false, false, &mut rz)?;
            let v = rle_zero_decode(&rz, expected_len)?;
            out.extend_from_slice(&v);
            Ok(())
        }
        TAG_MINI_LZ => {
            if !allow_complex {
                return Err("nested mini_lz rejected".to_string());
            }
            let v = mini_lz_decode(body, expected_len)?;
            out.extend_from_slice(&v);
            Ok(())
        }
        TAG_ORD1_TANS => {
            if !allow_complex {
                return Err("nested ord1_tans rejected".to_string());
            }
            let v = decode_ord1_tans(body, expected_len)?;
            out.extend_from_slice(&v);
            Ok(())
        }
        _ => Err("unknown col_entropy tag".to_string()),
    }
}

pub fn decode_blob(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    decode_bytes(data, expected_len)
}

pub fn write_block_scratch(out: &mut Vec<u8>, input: &[u8], allow_lz: bool, allow_ord1: bool, sc: &mut Scratch) {
    let mut tmp = std::mem::take(&mut sc.block_tmp);
    tmp.clear();
    encode_bytes_inner(input, allow_lz, allow_ord1, sc, &mut tmp);
    write_varint(out, tmp.len() as u64);
    out.extend_from_slice(&tmp);
    sc.block_tmp = tmp;
}

pub fn read_block(data: &[u8], pos: &mut usize, expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("entropy block too large".to_string());
    }
    let mut out = Vec::with_capacity(expected_len);
    read_block_into(data, pos, expected_len, &mut out)?;
    Ok(out)
}

pub fn read_block_into(data: &[u8], pos: &mut usize, expected_len: usize, out: &mut Vec<u8>) -> Result<(), String> {
    read_block_depth(data, pos, expected_len, true, true, out)
}

fn read_block_depth(
    data: &[u8],
    pos: &mut usize,
    expected_len: usize,
    allow_rz: bool,
    allow_complex: bool,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "block len overflow".to_string())?;
    let end = pos.checked_add(len).ok_or_else(|| "block len overflow".to_string())?;
    let slice = data.get(*pos..end).ok_or_else(|| "truncated entropy block".to_string())?;
    *pos = end;
    decode_bytes_depth(slice, expected_len, allow_rz, allow_complex, out)
}

pub fn encode_zigzag_ints_scratch(residuals: &[i64], level: u8, sc: &mut Scratch, out: &mut Vec<u8>) {
    if residuals.is_empty() {
        return;
    }
    sc.tokens.clear();
    sc.extras.clear();
    sc.tokens.reserve(residuals.len());
    let mut bw = BitWriterLsb::new();
    for &r in residuals {
        let (tok, ebits, extra) = int_token(zig(r));
        sc.tokens.push(tok);
        if ebits > 0 {
            bw.write(extra, ebits as u32, &mut sc.extras);
        }
    }
    bw.finish_zero_padded(&mut sc.extras);
    let tokens = std::mem::take(&mut sc.tokens);
    let extras = std::mem::take(&mut sc.extras);
    write_block_scratch(out, &tokens, true, level >= 5, sc);
    write_varint(out, extras.len() as u64);
    if extras.len() >= 256 {
        // Skip tANS/LZ on near-uniform packed mantissa bits at fast levels.
        let fast_uniform = level < 5 && extras.len() < 4096 && {
            let mut f = [0u32; 256];
            for &b in &extras[..256] {
                f[b as usize] += 1;
            }
            let sq: u32 = f.iter().map(|&c| c * c).sum();
            sq < 420
        };
        if fast_uniform {
            write_varint(out, (extras.len() + 1) as u64);
            out.push(TAG_RAW);
            out.extend_from_slice(&extras);
        } else {
            write_block_scratch(out, &extras, level >= 5, level >= 5, sc);
        }
    } else {
        out.extend_from_slice(&extras);
    }
    sc.tokens = tokens;
    sc.extras = extras;
}

pub fn decode_zigzag_ints(data: &[u8], pos: &mut usize, count: usize) -> Result<Vec<i64>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let tokens = read_block(data, pos, count)?;
    let elen = usize::try_from(read_varint(data, pos)?).map_err(|_| "extras len overflow".to_string())?;
    let owned_extras: Vec<u8>;
    let extras: &[u8] = if elen >= 256 {
        owned_extras = read_block(data, pos, elen)?;
        &owned_extras
    } else {
        let end = pos.checked_add(elen).ok_or_else(|| "extras len overflow".to_string())?;
        let sl = data.get(*pos..end).ok_or_else(|| "truncated int extras".to_string())?;
        *pos = end;
        sl
    };

    let mut br = BitReaderLsb::new(extras);
    let mut out = Vec::with_capacity(count);
    for tok in tokens {
        let (base, ebits) = int_token_base(tok)?;
        let z = if ebits == 0 {
            base
        } else {
            base + br.read(ebits as u32)?
        };
        out.push(unzig(z));
    }
    Ok(out)
}

/// Compact decoded representation avoiding materializing huge `Arith`/`Const` timestamp vectors.
pub enum IntSeries {
    Const(i64),
    Arith { start: i64, step: i64 },
    Values(Vec<i64>),
}

pub fn encode_i64_series_scratch(values: &[i64], level: u8, sc: &mut Scratch, out: &mut Vec<u8>) {
    if values.is_empty() {
        out.push(0);
        write_varint(out, 0);
        return;
    }
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        out.push(0);
        write_varint(out, zig(first));
        return;
    }
    if values.len() >= 2 {
        let step = values[1].wrapping_sub(first);
        let mut is_arith = true;
        for i in 2..values.len() {
            if values[i].wrapping_sub(values[i - 1]) != step {
                is_arith = false;
                break;
            }
        }
        if is_arith {
            out.push(1);
            write_varint(out, zig(first));
            write_varint(out, zig(step));
            return;
        }
    }

    // Fast path for binary `{0, 1}` flag columns: skip delta scoring, residuals, and BitWriterLsb.
    // Mode 10 stores raw `{0, 1}` bytes so decoders can emit `b'0'`/`b'1'` directly without `Vec<i64>`.
    if values.len() >= 16 && values.iter().all(|&v| v == 0 || v == 1) {
        let mut flags = std::mem::take(&mut sc.tokens);
        flags.clear();
        flags.reserve(values.len());
        let mut runs = 1usize;
        let mut prev = values[0] as u8;
        flags.push(prev);
        for &v in &values[1..] {
            let b = v as u8;
            if b != prev {
                runs += 1;
                prev = b;
            }
            flags.push(b);
        }
        out.push(10); // binary {0, 1} block
        if level < 5 {
            // Fast RLE / 1-bit packing avoids slow `pack_k(2, 8)` tANS at L3 (~10x faster on flags).
            if runs <= 64 {
                let rle = rle_sym_encode(&flags);
                if rle.len() < flags.len() {
                    write_varint(out, (1 + rle.len()) as u64);
                    out.push(TAG_RLE_SYM);
                    out.extend_from_slice(&rle);
                    sc.tokens = flags;
                    return;
                }
            }
            if let Some(bp) = try_bitpack(&flags, 1) {
                write_varint(out, (1 + bp.len()) as u64);
                out.push(TAG_BITPACK);
                out.extend_from_slice(&bp);
                sc.tokens = flags;
                return;
            }
        }
        write_block_scratch(out, &flags, false, false, sc);
        sc.tokens = flags;
        return;
    }

    // Score orders 0..=3 strictly after the 3-element warm-up so seed magnitudes never poison selection.
    let mut scores = [0u64; 4];
    let warm = values.len().min(3);
    let mut p1 = if warm > 0 { values[warm - 1] } else { 0 };
    let mut d1p = if warm > 1 {
        values[warm - 1].wrapping_sub(values[warm - 2])
    } else {
        0
    };
    let mut d2p = if warm > 2 {
        d1p.wrapping_sub(values[warm - 2].wrapping_sub(values[warm - 3]))
    } else {
        0
    };
    for &x in &values[warm..] {
        let d1 = x.wrapping_sub(p1);
        let d2 = d1.wrapping_sub(d1p);
        let d3 = d2.wrapping_sub(d2p);
        scores[0] += (64 - zig(x).leading_zeros()) as u64;
        scores[1] += (64 - zig(d1).leading_zeros()) as u64;
        scores[2] += (64 - zig(d2).leading_zeros()) as u64;
        scores[3] += (64 - zig(d3).leading_zeros()) as u64;
        p1 = x;
        d1p = d1;
        d2p = d2;
    }
    let order = if values.len() <= 3 {
        0usize
    } else {
        (0..4).min_by_key(|&i| scores[i]).unwrap()
    };

    // Emit the `order` seed values separately so residuals stay strictly clean (zero seed outliers).
    let mut residuals = std::mem::take(&mut sc.residuals);
    residuals.clear();
    residuals.reserve(values.len().saturating_sub(order));
    p1 = if order > 0 { values[order - 1] } else { 0 };
    d1p = if order > 1 {
        values[order - 1].wrapping_sub(values[order - 2])
    } else {
        0
    };
    d2p = if order > 2 {
        d1p.wrapping_sub(values[order - 2].wrapping_sub(values[order - 3]))
    } else {
        0
    };
    let mut max_abs = 0u64;
    for &x in &values[order..] {
        let d1 = x.wrapping_sub(p1);
        let d2 = d1.wrapping_sub(d1p);
        let d3 = d2.wrapping_sub(d2p);
        let r = match order {
            0 => x,
            1 => d1,
            2 => d2,
            _ => d3,
        };
        let z = zig(r);
        if z > max_abs {
            max_abs = z;
        }
        residuals.push(r);
        p1 = x;
        d1p = d1;
        d2p = d2;
    }
    let mut tok_enc = Vec::with_capacity(residuals.len() + 16);
    encode_zigzag_ints_scratch(&residuals, level, sc, &mut tok_enc);

    let try_vb_lz = values.len() >= 1024
        && max_abs >= 64
        && tok_enc.len() > values.len() / 8
        && (level >= 5 || values.len() >= 16384);
    if try_vb_lz {
        let mut vb = std::mem::take(&mut sc.vb);
        vb.clear();
        vb.reserve(residuals.len() * 2);
        for &r in &residuals {
            write_varint(&mut vb, zig(r));
        }
        let lz = mini_lz_encode(&vb, level >= 5, sc);
        if lz.len() + 16 < tok_enc.len() {
            out.push(6 + order as u8);
            for &seed in &values[..order] {
                write_varint(out, zig(seed));
            }
            write_varint(out, vb.len() as u64);
            write_varint(out, lz.len() as u64);
            out.extend_from_slice(&lz);
            sc.vb = vb;
            sc.residuals = residuals;
            return;
        }
        sc.vb = vb;
    }
    sc.residuals = residuals;

    out.push(2 + order as u8);
    for &seed in &values[..order] {
        write_varint(out, zig(seed));
    }
    out.extend_from_slice(&tok_enc);
}

/// Zero-alloc fused streaming decoder for order 1..=2 `TAG_PACK_K_TANS` series with `extras == 0`.
/// Returns `Ok(true)` if handled and every value was passed to `emit`, or `Ok(false)` (leaving
/// `pos` unchanged) to fall back to `decode_i64_series_compact`.
pub fn try_decode_i64_pack_k_stream<F: FnMut(i64) -> Result<(), String>>(
    data: &[u8],
    pos: &mut usize,
    count: usize,
    mut emit: F,
) -> Result<bool, String> {
    let start_pos = *pos;
    let Some(&mode) = data.get(*pos) else {
        return Ok(false);
    };
    if !matches!(mode, 3 | 4) || count < 16 {
        return Ok(false);
    }
    let order = (mode - 2) as usize;
    let mut p = *pos + 1;
    let mut seeds = [0i64; 2];
    for slot in &mut seeds[..order] {
        *slot = unzig(read_varint(data, &mut p)?);
    }
    let blen = usize::try_from(read_varint(data, &mut p)?).map_err(|_| "stream blk overflow".to_string())?;
    let bend = p.checked_add(blen).ok_or_else(|| "stream blk overflow".to_string())?;
    let blk = data.get(p..bend).ok_or_else(|| "truncated stream blk".to_string())?;
    p = bend;
    if blk.len() < 4 || blk[0] != TAG_PACK_K_TANS {
        *pos = start_pos;
        return Ok(false);
    }
    let elen = usize::try_from(read_varint(data, &mut p)?).map_err(|_| "stream extras overflow".to_string())?;
    if elen != 0 {
        *pos = start_pos;
        return Ok(false);
    }
    let (radix, k, ctx_mode) = (blk[1], blk[2], blk[3]);
    if !matches!((radix, k), (3, 5) | (4, 3) | (4, 4) | (5, 3) | (6, 3)) || ctx_mode > 1 {
        *pos = start_pos;
        return Ok(false);
    }
    let expected_res = count - order;
    let ks = k as usize;
    let n_groups = expected_res / ks;
    if n_groups > MAX_DECODE_GUARD {
        return Err("pack_k stream too large".to_string());
    }
    let rem_len = expected_res % ks;
    let mut bp = 4usize;

    // Decode all buckets contiguously into one L1D-friendly buffer (no per-bucket Vec allocs or merge).
    let mut flat = Vec::with_capacity(n_groups);
    let mut offsets = [0usize; 6];
    let mut ends = [0usize; 6];
    if ctx_mode == 0 {
        decode_tans4_body_into(blk, &mut bp, n_groups, &mut flat)?;
        ends[0] = n_groups;
    } else {
        let r = radix as usize;
        let mut total = 0usize;
        for ci in 0..r {
            let l = usize::try_from(read_varint(blk, &mut bp)?)
                .map_err(|_| "pack_k stream bkt overflow".to_string())?;
            if l > n_groups.saturating_sub(total) {
                return Err("pack_k stream bkt overrun".to_string());
            }
            total += l;
            offsets[ci] = flat.len();
            if l > 0 {
                let tag = *blk.get(bp).ok_or_else(|| "truncated pack_k stream tag".to_string())?;
                bp += 1;
                match tag {
                    TAG_CONST => {
                        let v = *blk.get(bp).ok_or_else(|| "truncated pack_k stream const".to_string())?;
                        bp += 1;
                        flat.resize(flat.len() + l, v);
                    }
                    TAG_TANS4 => decode_tans4_body_into(blk, &mut bp, l, &mut flat)?,
                    TAG_RAW => {
                        let end = bp.checked_add(l).ok_or_else(|| "pack_k stream raw overflow".to_string())?;
                        let sl = blk.get(bp..end).ok_or_else(|| "truncated pack_k stream raw".to_string())?;
                        flat.extend_from_slice(sl);
                        bp = end;
                    }
                    _ => return Err("invalid pack_k stream bkt tag".to_string()),
                }
            }
            ends[ci] = flat.len();
        }
        if total != n_groups {
            return Err("pack_k stream total mismatch".to_string());
        }
    }
    let rem_end = bp.checked_add(rem_len).ok_or_else(|| "pack_k stream rem overflow".to_string())?;
    let rem = blk.get(bp..rem_end).ok_or_else(|| "truncated pack_k stream tail".to_string())?;
    if rem_end != blk.len() {
        return Err("trailing bytes in pack_k stream".to_string());
    }

    let mut p1 = seeds[order - 1];
    let mut d1p = if order == 2 { seeds[1].wrapping_sub(seeds[0]) } else { 0 };
    for &s in &seeds[..order] {
        emit(s)?;
    }

    let mut step = |sym: u8| -> Result<(), String> {
        let r = unzig(sym as u64);
        if order == 2 {
            d1p = d1p.wrapping_add(r);
            p1 = p1.wrapping_add(d1p);
        } else {
            p1 = p1.wrapping_add(r);
        }
        emit(p1)
    };

    let r = radix as usize;
    let mut prev_sym = 0usize;
    for _ in 0..n_groups {
        let g = if ctx_mode == 0 {
            let idx = offsets[0];
            offsets[0] = idx + 1;
            flat[idx]
        } else {
            let idx = offsets[prev_sym];
            if idx >= ends[prev_sym] {
                return Err("pack_k stream ctx underrun".to_string());
            }
            offsets[prev_sym] = idx + 1;
            let gv = flat[idx];
            prev_sym = (gv as usize) % r;
            gv
        };
        match (radix, k) {
            (5, 3) => {
                if g >= 125 { return Err("pack_k symbol OOB".to_string()); }
                for &s in &UNPACK_5_3[g as usize] { step(s)?; }
            }
            (4, 3) => {
                if g >= 64 { return Err("pack_k symbol OOB".to_string()); }
                for &s in &UNPACK_4_3[g as usize] { step(s)?; }
            }
            (4, 4) => {
                step(g >> 6)?; step((g >> 4) & 3)?; step((g >> 2) & 3)?; step(g & 3)?;
            }
            (3, 5) => {
                if g >= 243 { return Err("pack_k symbol OOB".to_string()); }
                for &s in &UNPACK_3_5[g as usize] { step(s)?; }
            }
            (6, 3) => {
                if g >= 216 { return Err("pack_k symbol OOB".to_string()); }
                for &s in &UNPACK_6_3[g as usize] { step(s)?; }
            }
            _ => unreachable!(),
        }
    }
    for &s in rem {
        if s >= 64 {
            return Err("pack_k stream rem token invalid".to_string());
        }
        step(s)?;
    }
    *pos = p;
    Ok(true)
}

/// Zero-`Vec<i64>` fast decoder for binary `{0, 1}` columns (mode 10).
/// Returns `Ok(Some(ascii_01))` containing `b'0'`/`b'1'` bytes, or `Ok(None)` (leaving `pos`
/// unchanged) for any other series mode.
pub fn try_decode_i64_binary01(data: &[u8], pos: &mut usize, count: usize) -> Result<Option<Vec<u8>>, String> {
    if data.get(*pos) != Some(&10) {
        return Ok(None);
    }
    if count > MAX_DECODE_GUARD {
        return Err("binary01 count too large".to_string());
    }
    *pos += 1;
    let mut flags = read_block(data, pos, count)?;
    for b in &mut flags {
        if *b > 1 {
            return Err("invalid binary01 value".to_string());
        }
        *b += b'0';
    }
    Ok(Some(flags))
}

pub fn decode_i64_series_compact(data: &[u8], pos: &mut usize, count: usize) -> Result<IntSeries, String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated i64 mode".to_string())?;
    *pos += 1;
    match mode {
        0 => {
            let v = unzig(read_varint(data, pos)?);
            Ok(IntSeries::Const(v))
        }
        1 => {
            let start = unzig(read_varint(data, pos)?);
            let step = unzig(read_varint(data, pos)?);
            Ok(IntSeries::Arith { start, step })
        }
        2..=5 => {
            let order = (mode - 2) as usize;
            if order > count {
                return Err("i64 seed exceeds count".to_string());
            }
            let mut vals = Vec::with_capacity(count);
            for _ in 0..order {
                vals.push(unzig(read_varint(data, pos)?));
            }
            let res = decode_zigzag_ints(data, pos, count - order)?;
            vals.extend_from_slice(&res);
            reconstruct_order_seeded(&mut vals, order as u8);
            Ok(IntSeries::Values(vals))
        }
        6..=9 => {
            let order = (mode - 6) as usize;
            if order > count {
                return Err("i64 vb seed exceeds count".to_string());
            }
            let mut vals = Vec::with_capacity(count);
            for _ in 0..order {
                vals.push(unzig(read_varint(data, pos)?));
            }
            let vb_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "vb len overflow".to_string())?;
            let max_vb = (count - order).saturating_mul(10);
            if vb_len > max_vb || vb_len > MAX_DECODE_GUARD {
                return Err("vb len exceeds bound".to_string());
            }
            let lz_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "vb lz overflow".to_string())?;
            let end = pos.checked_add(lz_len).ok_or_else(|| "vb lz overflow".to_string())?;
            let lz = data.get(*pos..end).ok_or_else(|| "truncated vb lz".to_string())?;
            *pos = end;
            let vb = mini_lz_decode(lz, vb_len)?;
            let mut vp = 0usize;
            for _ in order..count {
                vals.push(unzig(read_varint(&vb, &mut vp)?));
            }
            if vp != vb.len() {
                return Err("trailing bytes in vb series".to_string());
            }
            reconstruct_order_seeded(&mut vals, order as u8);
            Ok(IntSeries::Values(vals))
        }
        10 => {
            if count > MAX_DECODE_GUARD / 8 {
                return Err("binary01 count too large".to_string());
            }
            let flags = read_block(data, pos, count)?;
            let mut vals = Vec::with_capacity(count);
            for b in flags {
                if b > 1 {
                    return Err("invalid binary01 value".to_string());
                }
                vals.push(b as i64);
            }
            Ok(IntSeries::Values(vals))
        }
        _ => Err("unknown i64 series mode".to_string()),
    }
}

/// Advance `pos` past one `write_block`-encoded entropy block without decompressing it.
pub fn skip_block(data: &[u8], pos: &mut usize) -> Result<(), String> {
    let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "block len overflow".to_string())?;
    let end = pos.checked_add(len).ok_or_else(|| "block len overflow".to_string())?;
    if end > data.len() {
        return Err("truncated entropy block".to_string());
    }
    *pos = end;
    Ok(())
}

/// Advance `pos` past one `encode_i64_series_scratch` column without decompressing it.
pub fn skip_i64_series(data: &[u8], pos: &mut usize, count: usize) -> Result<(), String> {
    let mode = *data.get(*pos).ok_or_else(|| "truncated i64 mode".to_string())?;
    *pos += 1;
    match mode {
        0 => {
            let _ = read_varint(data, pos)?;
            Ok(())
        }
        1 => {
            let _ = read_varint(data, pos)?;
            let _ = read_varint(data, pos)?;
            Ok(())
        }
        2..=5 => {
            let order = (mode - 2) as usize;
            if order > count {
                return Err("i64 seed exceeds count".to_string());
            }
            for _ in 0..order {
                let _ = read_varint(data, pos)?;
            }
            if order == count {
                return Ok(());
            }
            skip_block(data, pos)?;
            let elen = usize::try_from(read_varint(data, pos)?).map_err(|_| "extras len overflow".to_string())?;
            if elen >= 256 {
                skip_block(data, pos)
            } else {
                let end = pos.checked_add(elen).ok_or_else(|| "extras len overflow".to_string())?;
                if end > data.len() {
                    return Err("truncated int extras".to_string());
                }
                *pos = end;
                Ok(())
            }
        }
        6..=9 => {
            let order = (mode - 6) as usize;
            if order > count {
                return Err("i64 vb seed exceeds count".to_string());
            }
            for _ in 0..order {
                let _ = read_varint(data, pos)?;
            }
            let _ = read_varint(data, pos)?; // vb_len
            let lz_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "vb lz overflow".to_string())?;
            let end = pos.checked_add(lz_len).ok_or_else(|| "vb lz overflow".to_string())?;
            if end > data.len() {
                return Err("truncated vb lz".to_string());
            }
            *pos = end;
            Ok(())
        }
        10 => skip_block(data, pos),
        _ => Err("unknown i64 series mode".to_string()),
    }
}

pub fn decode_i64_series(data: &[u8], pos: &mut usize, count: usize) -> Result<Vec<i64>, String> {
    match decode_i64_series_compact(data, pos, count)? {
        IntSeries::Const(v) => {
            if count > MAX_DECODE_GUARD / 8 {
                return Err("i64 const count too large".to_string());
            }
            Ok(vec![v; count])
        }
        IntSeries::Arith { start, step } => {
            if count > MAX_DECODE_GUARD / 8 {
                return Err("i64 arith count too large".to_string());
            }
            let mut out = Vec::with_capacity(count);
            let mut cur = start;
            for _ in 0..count {
                out.push(cur);
                cur = cur.wrapping_add(step);
            }
            Ok(out)
        }
        IntSeries::Values(v) => Ok(v),
    }
}

#[inline]
fn reconstruct_order_seeded(vals: &mut [i64], order: u8) {
    let o = order as usize;
    if o == 0 || vals.len() <= o {
        return;
    }
    let mut p1 = vals[o - 1];
    let mut d1p = if o > 1 { vals[o - 1].wrapping_sub(vals[o - 2]) } else { 0 };
    let mut d2p = if o > 2 {
        d1p.wrapping_sub(vals[o - 2].wrapping_sub(vals[o - 3]))
    } else {
        0
    };
    for x in &mut vals[o..] {
        let mut r = *x;
        if o == 3 {
            r = r.wrapping_add(d2p);
            d2p = r;
        }
        if o >= 2 {
            r = r.wrapping_add(d1p);
        }
        let v = r.wrapping_add(p1);
        d1p = v.wrapping_sub(p1);
        p1 = v;
        *x = v;
    }
}

#[inline]
fn match_len(data: &[u8], a: usize, b: usize) -> usize {
    let mut ml = 0usize;
    let limit = data.len() - b;
    while ml + 8 <= limit {
        let wa = u64::from_ne_bytes(data[a + ml..a + ml + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(data[b + ml..b + ml + 8].try_into().unwrap());
        if wa != wb {
            let diff = wa ^ wb;
            #[cfg(target_endian = "little")]
            return ml + (diff.trailing_zeros() / 8) as usize;
            #[cfg(target_endian = "big")]
            return ml + (diff.leading_zeros() / 8) as usize;
        }
        ml += 8;
    }
    while ml < limit && data[a + ml] == data[b + ml] {
        ml += 1;
    }
    ml
}

fn mini_lz_encode(input: &[u8], thorough: bool, sc: &mut Scratch) -> Vec<u8> {
    let hash_bits: usize = if input.len() <= 16 * 1024 {
        12
    } else if input.len() <= 64 * 1024 {
        13
    } else if input.len() <= 256 * 1024 {
        14
    } else {
        15
    };
    let tab_len = 1usize << hash_bits;
    let shift = 32 - hash_bits;
    let mut tab = std::mem::take(&mut sc.lz_tab);
    tab.clear();
    tab.resize(tab_len, u32::MAX);

    let mut lits = Vec::with_capacity(input.len() / 2);
    let mut cmds = Vec::with_capacity(input.len() / 8 + 8);
    let mut dtoks = Vec::with_capacity(input.len() / 8 + 8);
    let mut extras = Vec::with_capacity(input.len() / 8 + 8);
    let mut bw = BitWriterLsb::new();
    let mut seqs = 0usize;
    let mut anchor = 0usize;
    let mut i = 0usize;
    let mut rep0 = 0usize;
    let limit = input.len().saturating_sub(4);

    let hash4 = |p: usize| -> usize {
        let v = u32::from_le_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
        (v.wrapping_mul(0x9E37_79B1) >> shift) as usize
    };

    while i < limit {
        if rep0 > 0 && rep0 <= i && input[i - rep0..i - rep0 + 4] == input[i..i + 4] {
            let ml = 4 + match_len(input, i - rep0 + 4, i + 4);
            let ll = i - anchor;
            lits.extend_from_slice(&input[anchor..i]);
            let (lt, lb, le) = int_token(ll as u64);
            let (mt, mb, me) = int_token((ml - 4) as u64);
            cmds.push(lt);
            cmds.push(mt);
            dtoks.push(0);
            if lb > 0 { bw.write(le, lb as u32, &mut extras); }
            if mb > 0 { bw.write(me, mb as u32, &mut extras); }
            seqs += 1;
            i += ml;
            anchor = i;
            if i < limit {
                tab[hash4(i - 2)] = (i - 2) as u32;
            }
            continue;
        }

        let h = hash4(i);
        let cand = tab[h];
        tab[h] = i as u32;
        if cand != u32::MAX {
            let c = cand as usize;
            let dist = i - c;
            if dist > 0 && dist <= LZ_WINDOW && input[c..c + 4] == input[i..i + 4] {
                let ml = 4 + match_len(input, c + 4, i + 4);
                let ll = i - anchor;
                lits.extend_from_slice(&input[anchor..i]);
                let (lt, lb, le) = int_token(ll as u64);
                let (mt, mb, me) = int_token((ml - 4) as u64);
                let (dt, db, de) = int_token(dist as u64);
                cmds.push(lt);
                cmds.push(mt);
                dtoks.push(dt);
                if lb > 0 { bw.write(le, lb as u32, &mut extras); }
                if mb > 0 { bw.write(me, mb as u32, &mut extras); }
                if db > 0 { bw.write(de, db as u32, &mut extras); }
                rep0 = dist;
                seqs += 1;
                i += ml;
                anchor = i;
                if i < limit {
                    tab[hash4(i - 2)] = (i - 2) as u32;
                }
                continue;
            }
        }
        i += if thorough { 1 } else { 1 + ((i - anchor) >> 7) };
    }
    sc.lz_tab = tab;
    lits.extend_from_slice(&input[anchor..]);
    bw.finish_zero_padded(&mut extras);

    let mut out = Vec::with_capacity(lits.len() / 2 + cmds.len() + dtoks.len() + extras.len() + 32);
    write_varint(&mut out, seqs as u64);
    write_varint(&mut out, lits.len() as u64);
    write_block_scratch(&mut out, &lits, false, false, sc);
    write_block_scratch(&mut out, &cmds, false, false, sc);
    write_block_scratch(&mut out, &dtoks, false, false, sc);
    write_varint(&mut out, extras.len() as u64);
    out.extend_from_slice(&extras);
    out
}

fn mini_lz_decode(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("lz output too large".to_string());
    }
    let mut pos = 0usize;
    let seqs = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "lz seqs overflow".to_string())?;
    let lit_len = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "lz lit len overflow".to_string())?;
    if lit_len > expected_len || seqs > expected_len / 4 + 1 {
        return Err("lz header out of bounds".to_string());
    }
    let mut lits = Vec::with_capacity(lit_len);
    read_block_depth(data, &mut pos, lit_len, true, false, &mut lits)?;
    let cmd_len = seqs.checked_mul(2).ok_or_else(|| "lz cmd overflow".to_string())?;
    let mut cmds = Vec::with_capacity(cmd_len);
    read_block_depth(data, &mut pos, cmd_len, true, false, &mut cmds)?;
    let mut dtoks = Vec::with_capacity(seqs);
    read_block_depth(data, &mut pos, seqs, true, false, &mut dtoks)?;
    let elen = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "lz extras overflow".to_string())?;
    let eend = pos.checked_add(elen).ok_or_else(|| "lz extras overflow".to_string())?;
    let extras = data.get(pos..eend).ok_or_else(|| "truncated lz extras".to_string())?;
    if eend != data.len() {
        return Err("trailing bytes in lz blob".to_string());
    }

    let mut br = BitReaderLsb::new(extras);
    let mut out = Vec::with_capacity(expected_len);
    let mut lpos = 0usize;
    let mut rep0 = 0usize;
    for s in 0..seqs {
        let (lb, lx) = int_token_base(cmds[s * 2])?;
        let ll = (lb + if lx > 0 { br.read(lx as u32)? } else { 0 }) as usize;
        let (mb, mx) = int_token_base(cmds[s * 2 + 1])?;
        let ml = 4usize
            .checked_add((mb + if mx > 0 { br.read(mx as u32)? } else { 0 }) as usize)
            .ok_or_else(|| "lz ml overflow".to_string())?;
        let dt = dtoks[s];
        let dist = if dt == 0 {
            if rep0 == 0 {
                return Err("lz rep0 before match".to_string());
            }
            rep0
        } else {
            let (db, dx) = int_token_base(dt)?;
            let d = (db + if dx > 0 { br.read(dx as u32)? } else { 0 }) as usize;
            rep0 = d;
            d
        };
        if ll > lits.len().saturating_sub(lpos) || ll > expected_len.saturating_sub(out.len()) {
            return Err("lz literal overrun".to_string());
        }
        out.extend_from_slice(&lits[lpos..lpos + ll]);
        lpos += ll;
        if dist == 0 || dist > out.len() || ml > expected_len.saturating_sub(out.len()) {
            return Err("lz match out of bounds".to_string());
        }
        if dist >= ml {
            let start = out.len() - dist;
            out.extend_from_within(start..start + ml);
        } else {
            let start = out.len() - dist;
            for k in 0..ml {
                let b = out[start + (k % dist)];
                out.push(b);
            }
        }
    }
    let rem = lits.len() - lpos;
    if rem != expected_len.saturating_sub(out.len()) {
        return Err("lz final length mismatch".to_string());
    }
    out.extend_from_slice(&lits[lpos..]);
    Ok(out)
}

fn encode_ord1_tans(input: &[u8], sc: &mut Scratch, out: &mut Vec<u8>) -> bool {
    const CTX: usize = 8;
    let mut buckets: [Vec<u8>; CTX] = std::array::from_fn(|_| Vec::new());
    let mut prev = 0u8;
    for &b in input {
        buckets[(prev & 7) as usize].push(b);
        prev = b;
    }
    if buckets.iter().filter(|b| !b.is_empty()).count() < 2 {
        return false;
    }
    let mut mask = 0u8;
    let mut body = Vec::with_capacity(input.len() / 2 + 64);
    for (ci, b) in buckets.iter().enumerate() {
        if b.is_empty() {
            continue;
        }
        mask |= 1 << ci;
        write_varint(&mut body, b.len() as u64);
        let mut enc = Vec::with_capacity(b.len() + 8);
        encode_bytes_no_rz(b, sc, &mut enc);
        write_varint(&mut body, enc.len() as u64);
        body.extend_from_slice(&enc);
    }
    out.push(mask);
    out.extend_from_slice(&body);
    true
}

fn decode_ord1_tans(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len > MAX_DECODE_GUARD {
        return Err("ord1 output too large".to_string());
    }
    const CTX: usize = 8;
    let mask = *data.first().ok_or_else(|| "truncated ord1 mask".to_string())?;
    let mut pos = 1usize;
    let mut buckets: [Vec<u8>; CTX] = std::array::from_fn(|_| Vec::new());
    let mut total = 0usize;
    for ci in 0..CTX {
        if mask & (1 << ci) == 0 {
            continue;
        }
        let raw_len = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "ord1 len overflow".to_string())?;
        let enc_len = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "ord1 enc overflow".to_string())?;
        let end = pos.checked_add(enc_len).ok_or_else(|| "ord1 enc overflow".to_string())?;
        let enc = data.get(pos..end).ok_or_else(|| "truncated ord1 bucket".to_string())?;
        pos = end;
        if raw_len > expected_len.saturating_sub(total) {
            return Err("ord1 total exceeds expected_len".to_string());
        }
        let mut bkt = Vec::with_capacity(raw_len);
        decode_bytes_depth(enc, raw_len, false, false, &mut bkt)?;
        buckets[ci] = bkt;
        total += raw_len;
    }
    if pos != data.len() || total != expected_len {
        return Err("ord1 length mismatch".to_string());
    }
    let mut cursors = [0usize; CTX];
    let mut out = Vec::with_capacity(expected_len);
    let mut prev = 0u8;
    for _ in 0..expected_len {
        let ci = (prev & 7) as usize;
        let idx = cursors[ci];
        let b = *buckets[ci].get(idx).ok_or_else(|| "ord1 bucket underflow".to_string())?;
        cursors[ci] = idx + 1;
        out.push(b);
        prev = b;
    }
    Ok(out)
}
