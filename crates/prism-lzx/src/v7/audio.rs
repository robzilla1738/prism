//! Lossless PCM audio codec for PZS v7 (WAV/RIFF, AIFF/FORM, Sun/NeXT .au).
//! Preserves all headers, extra chunks, and trailers verbatim.
//! - Fast (`level <= 5`): zero-alloc 4-quarter lockstep `i32` fixed-predictor Rice coder (16/24-bit LE).
//! - Ultra (`level >= 6`): 4-mode stereo (`L/R`, `M/S`, `L/S`, `R/S`), wasted-LSB shifting,
//!   fixed 0..4 polynomial vs adaptive Levinson-Durbin quantized integer LPC (1..=12),
//!   and partitioned Golomb-Rice (`po in {0, 2, 3, 4}`).
#![forbid(unsafe_code)]

const BLOCK_FRAMES: usize = 4096;
const MAX_CHANNELS: usize = 8;
const MAX_HEADER_OR_TRAILER: usize = 16 << 20;

const CH_HDR_RLE_FLAG: u8 = 0x80;

const VER_V1: u8 = 0x00;
const VER_V2_LPC: u8 = 0x10;
const VER_V2_FAST: u8 = 0x20;
const VER_V4_PFOR: u8 = 0x40;
const VER_MASK: u8 = 0xF0;

const SUB_RAW: u8 = 0;
const SUB_CONST: u8 = 1;
const SUB_FIXED: u8 = 2;
const SUB_LPC: u8 = 3;

const CH_INDEP: u8 = 0;
const CH_MID_SIDE: u8 = 1;
const CH_LEFT_SIDE: u8 = 2;
const CH_RIGHT_SIDE: u8 = 3;

const MAX_LPC_ORDER: usize = 12;

const PCM_U8: u8 = 0;
const PCM_I8: u8 = 1;
const PCM_I16_LE: u8 = 2;
const PCM_I16_BE: u8 = 3;
const PCM_I24_LE: u8 = 4;
const PCM_I24_BE: u8 = 5;
const PCM_I32_LE: u8 = 6;
const PCM_I32_BE: u8 = 7;

const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[derive(Clone, Copy)]
struct AudioLayout {
    data_start: usize,
    data_end: usize,
    channels: usize,
    fmt: u8,
    bytes_per_sample: usize,
    frames: usize,
}

impl AudioLayout {
    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 24 {
            return None;
        }
        if &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
            Self::wav_endian(data, false)
        } else if &data[0..4] == b"RIFX" && &data[8..12] == b"WAVE" {
            Self::wav_endian(data, true)
        } else if &data[0..4] == b"FORM" && &data[8..12] == b"AIFF" {
            Self::aiff(data)
        } else if &data[0..4] == b".snd" {
            Self::au(data)
        } else {
            None
        }
    }

    fn wav_endian(data: &[u8], be: bool) -> Option<Self> {
        let mut pos = 12usize;
        let mut fmt_info: Option<(usize, u8)> = None;
        let mut data_span: Option<(usize, usize)> = None;
        let mut chunks = 0usize;
        let ru16 = |o: usize| -> u16 {
            if be {
                u16::from_be_bytes([data[o], data[o + 1]])
            } else {
                u16::from_le_bytes([data[o], data[o + 1]])
            }
        };
        let ru32 = |o: usize| -> u32 {
            let b: [u8; 4] = data[o..o + 4].try_into().unwrap();
            if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
        };
        let mut guid_pcm_be = KSDATAFORMAT_SUBTYPE_PCM;
        guid_pcm_be[0..4].reverse();
        guid_pcm_be[4..6].reverse();
        guid_pcm_be[6..8].reverse();
        while pos + 8 <= data.len() && chunks < 1024 {
            chunks += 1;
            let id = &data[pos..pos + 4];
            let sz = ru32(pos + 4) as usize;
            let body_start = pos + 8;
            let body_end = body_start.checked_add(sz)?;
            if body_end > data.len() {
                return None;
            }
            if id == b"fmt " && sz >= 16 {
                let tag = ru16(body_start);
                let ch = ru16(body_start + 2) as usize;
                let block_align = ru16(body_start + 12) as usize;
                let bps = ru16(body_start + 14);
                let is_pcm = tag == 1
                    || (tag == 0xFFFE
                        && sz >= 40
                        && (data[body_start + 24..body_start + 40] == KSDATAFORMAT_SUBTYPE_PCM
                            || (be && data[body_start + 24..body_start + 40] == guid_pcm_be)));
                if !is_pcm || ch == 0 || ch > MAX_CHANNELS {
                    return None;
                }
                let fmt = match (bps, be) {
                    (8, _) => PCM_U8,
                    (16, false) => PCM_I16_LE,
                    (16, true) => PCM_I16_BE,
                    (24, false) => PCM_I24_LE,
                    (24, true) => PCM_I24_BE,
                    (32, false) => PCM_I32_LE,
                    (32, true) => PCM_I32_BE,
                    _ => return None,
                };
                if block_align != ch * (bps as usize / 8) {
                    return None;
                }
                fmt_info = Some((ch, fmt));
            } else if id == b"data" && data_span.is_none() {
                data_span = Some((body_start, body_end));
            }
            if fmt_info.is_some() && data_span.is_some() {
                break;
            }
            pos = body_end.checked_add(sz & 1)?;
        }
        let (channels, fmt) = fmt_info?;
        let (data_start, data_end) = data_span?;
        let bytes_per_sample = sample_width(fmt);
        let frame_bytes = channels * bytes_per_sample;
        let len = data_end - data_start;
        if len == 0 || len % frame_bytes != 0 {
            return None;
        }
        Some(Self {
            data_start,
            data_end,
            channels,
            fmt,
            bytes_per_sample,
            frames: len / frame_bytes,
        })
    }

    fn aiff(data: &[u8]) -> Option<Self> {
        let mut pos = 12usize;
        let mut fmt_info: Option<(usize, u8)> = None;
        let mut data_span: Option<(usize, usize)> = None;
        let mut chunks = 0usize;
        while pos + 8 <= data.len() && chunks < 1024 {
            chunks += 1;
            let id = &data[pos..pos + 4];
            let sz = u32::from_be_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body_start = pos + 8;
            let body_end = body_start.checked_add(sz)?;
            if body_end > data.len() {
                return None;
            }
            if id == b"COMM" && sz >= 18 {
                let ch = u16::from_be_bytes([data[body_start], data[body_start + 1]]) as usize;
                let bps = u16::from_be_bytes([data[body_start + 6], data[body_start + 7]]);
                if ch == 0 || ch > MAX_CHANNELS {
                    return None;
                }
                let fmt = match bps {
                    8 => PCM_I8,
                    16 => PCM_I16_BE,
                    24 => PCM_I24_BE,
                    32 => PCM_I32_BE,
                    _ => return None,
                };
                fmt_info = Some((ch, fmt));
            } else if id == b"SSND" && sz >= 8 && data_span.is_none() {
                let offset = u32::from_be_bytes(data[body_start..body_start + 4].try_into().unwrap())
                    as usize;
                let ss = body_start.checked_add(8)?.checked_add(offset)?;
                if ss > body_end {
                    return None;
                }
                data_span = Some((ss, body_end));
            }
            if fmt_info.is_some() && data_span.is_some() {
                break;
            }
            pos = body_end.checked_add(sz & 1)?;
        }
        let (channels, fmt) = fmt_info?;
        let (data_start, data_end) = data_span?;
        let bytes_per_sample = sample_width(fmt);
        let frame_bytes = channels * bytes_per_sample;
        let len = data_end - data_start;
        if len == 0 || len % frame_bytes != 0 {
            return None;
        }
        Some(Self {
            data_start,
            data_end,
            channels,
            fmt,
            bytes_per_sample,
            frames: len / frame_bytes,
        })
    }

    fn au(data: &[u8]) -> Option<Self> {
        let off = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
        let size = u32::from_be_bytes(data[8..12].try_into().unwrap()) as usize;
        let enc = u32::from_be_bytes(data[12..16].try_into().unwrap());
        let ch = u32::from_be_bytes(data[20..24].try_into().unwrap()) as usize;
        if off < 24 || off >= data.len() || ch == 0 || ch > MAX_CHANNELS {
            return None;
        }
        let fmt = match enc {
            2 => PCM_I8,
            3 => PCM_I16_BE,
            4 => PCM_I24_BE,
            5 => PCM_I32_BE,
            _ => return None,
        };
        let end = if size == u32::MAX as usize {
            data.len()
        } else {
            off.checked_add(size)?
        };
        if end > data.len() {
            return None;
        }
        let bytes_per_sample = sample_width(fmt);
        let frame_bytes = ch * bytes_per_sample;
        let len = end - off;
        if len == 0 || len % frame_bytes != 0 {
            return None;
        }
        Some(Self {
            data_start: off,
            data_end: end,
            channels: ch,
            fmt,
            bytes_per_sample,
            frames: len / frame_bytes,
        })
    }
}

#[inline]
const fn sample_width(fmt: u8) -> usize {
    match fmt {
        PCM_U8 | PCM_I8 => 1,
        PCM_I16_LE | PCM_I16_BE => 2,
        PCM_I24_LE | PCM_I24_BE => 3,
        _ => 4,
    }
}

#[inline]
fn decode_sample(b: &[u8], fmt: u8) -> i64 {
    match fmt {
        PCM_U8 => (b[0] as i64) - 128,
        PCM_I8 => (b[0] as i8) as i64,
        PCM_I16_LE => i16::from_le_bytes([b[0], b[1]]) as i64,
        PCM_I16_BE => i16::from_be_bytes([b[0], b[1]]) as i64,
        PCM_I24_LE => {
            let v = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
            ((v << 8) as i32 >> 8) as i64
        }
        PCM_I24_BE => {
            let v = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32);
            ((v << 8) as i32 >> 8) as i64
        }
        PCM_I32_LE => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64,
        _ => i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64,
    }
}

#[inline]
fn encode_sample(v: i64, fmt: u8, dst: &mut [u8]) -> Result<(), String> {
    match fmt {
        PCM_U8 => {
            if !(-128..=127).contains(&v) {
                return Err("u8 sample OOB".to_string());
            }
            dst[0] = (v + 128) as u8;
        }
        PCM_I8 => {
            if !(-128..=127).contains(&v) {
                return Err("i8 sample OOB".to_string());
            }
            dst[0] = (v as i8) as u8;
        }
        PCM_I16_LE => {
            let x = i16::try_from(v).map_err(|_| "i16 sample OOB".to_string())?;
            dst.copy_from_slice(&x.to_le_bytes());
        }
        PCM_I16_BE => {
            let x = i16::try_from(v).map_err(|_| "i16 sample OOB".to_string())?;
            dst.copy_from_slice(&x.to_be_bytes());
        }
        PCM_I24_LE => {
            if !(-(1 << 23)..(1 << 23)).contains(&v) {
                return Err("i24 sample OOB".to_string());
            }
            let u = v as i32 as u32;
            dst[0] = u as u8;
            dst[1] = (u >> 8) as u8;
            dst[2] = (u >> 16) as u8;
        }
        PCM_I24_BE => {
            if !(-(1 << 23)..(1 << 23)).contains(&v) {
                return Err("i24 sample OOB".to_string());
            }
            let u = v as i32 as u32;
            dst[0] = (u >> 16) as u8;
            dst[1] = (u >> 8) as u8;
            dst[2] = u as u8;
        }
        PCM_I32_LE => {
            let x = i32::try_from(v).map_err(|_| "i32 sample OOB".to_string())?;
            dst.copy_from_slice(&x.to_le_bytes());
        }
        _ => {
            let x = i32::try_from(v).map_err(|_| "i32 sample OOB".to_string())?;
            dst.copy_from_slice(&x.to_be_bytes());
        }
    }
    Ok(())
}

#[inline]
fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *data.get(*pos).ok_or_else(|| "truncated varint".to_string())?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && b > 1) || (b == 0 && shift > 0) {
            return Err("invalid varint".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

#[inline]
fn read_len(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    usize::try_from(read_varint(data, pos)?).map_err(|_| "varint len overflow".to_string())
}

#[inline]
fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = (*pos).checked_add(len).ok_or_else(|| "slice len overflow".to_string())?;
    let s = data.get(*pos..end).ok_or_else(|| "truncated slice".to_string())?;
    *pos = end;
    Ok(s)
}

#[inline]
fn zig64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn unzig64(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

// ---------- MSB-first bit writer / reader with byte-aligned escape ----------

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u64, count: u32) {
        let mut left = count;
        let mut shift = count;
        while left > 0 {
            let take = left.min(32);
            shift -= take;
            let mask = if take == 32 {
                u32::MAX as u64
            } else {
                (1u64 << take) - 1
            };
            let chunk = (val >> shift) & mask;
            self.bits += take;
            self.buf |= chunk << (64 - self.bits);
            while self.bits >= 32 {
                self.out
                    .extend_from_slice(&((self.buf >> 32) as u32).to_be_bytes());
                self.buf <<= 32;
                self.bits -= 32;
            }
            left -= take;
        }
    }

    #[inline]
    fn write_signed_fixed(&mut self, val: i64, bits: u32) {
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        self.write_bits((val as u64) & mask, bits);
    }

    #[inline]
    fn write_rice(&mut self, z: u64, k: u32) {
        let q = z >> k;
        let total = q + 1 + k as u64;
        if q < 16 && total <= 32 {
            let rem = if k == 0 { 0 } else { z & ((1u64 << k) - 1) };
            let bits = (1u64 << k) | rem;
            let t = total as u32;
            self.bits += t;
            self.buf |= bits << (64 - self.bits);
            if self.bits >= 32 {
                self.out
                    .extend_from_slice(&((self.buf >> 32) as u32).to_be_bytes());
                self.buf <<= 32;
                self.bits -= 32;
            }
        } else if q < 16 {
            let rem = if k == 0 { 0 } else { z & ((1u64 << k) - 1) };
            self.write_bits(1u64, (q + 1) as u32);
            if k > 0 {
                self.write_bits(rem, k);
            }
        } else {
            let blen = (64 - z.leading_zeros()).max(1);
            self.write_bits(0, 16);
            self.write_bits(blen as u64, 7);
            self.write_bits(z, blen);
        }
    }

    #[inline]
    fn write_rice_u32(&mut self, z: u32, k: u32) {
        let q = z >> k;
        let total = q + 1 + k;
        if q < 16 && total <= 32 {
            let rem = if k == 0 { 0 } else { z & ((1u32 << k) - 1) };
            let bits = ((1u64 << k) | (rem as u64)) << (64 - (self.bits + total));
            self.buf |= bits;
            self.bits += total;
            if self.bits >= 32 {
                self.out
                    .extend_from_slice(&((self.buf >> 32) as u32).to_be_bytes());
                self.buf <<= 32;
                self.bits -= 32;
            }
        } else {
            self.write_rice(z as u64, k);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.bits > 0 {
            self.out.push((self.buf >> 56) as u8);
            self.buf <<= 8;
            self.bits = self.bits.saturating_sub(8);
        }
        self.out
    }

    #[inline]
    fn clear(&mut self) {
        self.out.clear();
        self.buf = 0;
        self.bits = 0;
    }

    #[inline]
    fn flush_to_vec(&mut self) {
        while self.bits > 0 {
            self.out.push((self.buf >> 56) as u8);
            self.buf <<= 8;
            self.bits = self.bits.saturating_sub(8);
        }
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: i32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.bits <= 32 && self.pos + 4 <= self.data.len() {
            let w = u32::from_be_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]);
            self.buf |= (w as u64) << (32 - self.bits);
            self.pos += 4;
            self.bits += 32;
            return;
        }
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << (56 - self.bits);
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Result<u64, String> {
        let mut left = count;
        let mut out = 0u64;
        while left > 0 {
            let take = left.min(32);
            if self.bits < take as i32 {
                self.refill();
                if self.bits < take as i32 {
                    return Err("truncated audio bitstream".to_string());
                }
            }
            let v = self.buf >> (64 - take);
            self.buf <<= take;
            self.bits -= take as i32;
            out = (out << take) | v;
            left -= take;
        }
        Ok(out)
    }

    #[inline]
    fn read_signed_fixed(&mut self, bits: u32) -> Result<i64, String> {
        let u = self.read_bits(bits)?;
        let shift = 64 - bits;
        Ok(((u << shift) as i64) >> shift)
    }

    #[inline]
    fn read_rice(&mut self, k: u32) -> Result<u64, String> {
        if self.bits < 23 {
            self.refill();
        }
        let q = self.buf.leading_zeros();
        if q < 16 {
            // Fast unrolled path when remaining bits cover Rice prefix+rem cleanly without branchy read_bits calls.
            let need = q + 1 + k;
            if k <= 32 && self.bits >= need as i32 {
                let shifted = self.buf << (q + 1);
                let rem = if k == 0 { 0 } else { shifted >> (64 - k) };
                self.buf = shifted << k;
                self.bits -= need as i32;
                return Ok(((q as u64) << k) | rem);
            }
            if self.bits < (q + 1) as i32 {
                return Err("truncated audio rice".to_string());
            }
            self.buf <<= q + 1;
            self.bits -= (q + 1) as i32;
            let rem = if k == 0 { 0 } else { self.read_bits(k)? };
            Ok(((q as u64) << k) | rem)
        } else {
            if self.bits < 23 {
                return Err("truncated audio rice escape".to_string());
            }
            self.buf <<= 16;
            self.bits -= 16;
            let blen = self.read_bits(7)? as u32;
            if blen == 0 || blen > 64 {
                return Err("invalid audio escape width".to_string());
            }
            self.read_bits(blen)
        }
    }
    #[inline]
    fn read_rice_fast32(&mut self, k: u32) -> Result<u32, String> {
        if self.bits < 32 {
            self.refill();
        }
        let q = self.buf.leading_zeros();
        if q < 16 {
            let need = q + 1 + k;
            if self.bits >= need as i32 && k <= 24 {
                let shifted = self.buf << (q + 1);
                let rem = if k == 0 { 0 } else { (shifted >> (64 - k)) as u32 };
                self.buf = shifted << k;
                self.bits -= need as i32;
                return Ok((q << k) | rem);
            }
        }
        u32::try_from(self.read_rice(k)?).map_err(|_| "fast rice overflow".to_string())
    }
}

#[inline]
fn zig32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn unzig32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

// ---------- Adaptive Levinson-Durbin LPC (Ultra level >= 6) ----------

fn compute_lpc_quantized(data: &[i64], order_cap: usize) -> Option<(usize, i32, Vec<i64>)> {
    let n = data.len();
    let max_order = order_cap.min(MAX_LPC_ORDER).min(n / 4);
    if max_order == 0 || n < 32 {
        return None;
    }
    // Hann window + autocorrelation in f64 (integer predictor guarantees 100% bit-exactness).
    let mut win = vec![0.0f64; n];
    let scale = 2.0 * std::f64::consts::PI / (n.saturating_sub(1).max(1) as f64);
    for (i, (&s, w)) in data.iter().zip(win.iter_mut()).enumerate() {
        let h = 0.5 * (1.0 - (scale * i as f64).cos());
        *w = (s as f64) * h;
    }
    let mut r = [0.0f64; MAX_LPC_ORDER + 1];
    for lag in 0..=max_order {
        let mut acc = 0.0f64;
        let lim = n - lag;
        for i in 0..lim {
            acc += win[i] * win[i + lag];
        }
        r[lag] = acc;
    }
    if r[0] <= 1e-6 {
        return None;
    }

    let mut a = [[0.0f64; MAX_LPC_ORDER + 1]; MAX_LPC_ORDER + 1];
    let mut err = r[0];
    let mut best_order = 0usize;
    let mut best_score = f64::INFINITY;
    let nf = n as f64;
    for m in 1..=max_order {
        let mut num = r[m];
        for j in 1..m {
            num -= a[m - 1][j] * r[m - j];
        }
        if err.abs() <= 1e-12 {
            break;
        }
        let k = num / err;
        if !k.is_finite() || k.abs() >= 0.9999 {
            break;
        }
        a[m][m] = k;
        for j in 1..m {
            a[m][j] = a[m - 1][j] - k * a[m - 1][m - j];
        }
        err *= 1.0 - k * k;
        if err <= 1e-12 {
            err = 1e-12;
        }
        let score = 0.5 * nf * err.log2() + (m as f64) * 24.0;
        if score < best_score {
            best_score = score;
            best_order = m;
        }
    }
    if best_order == 0 {
        return None;
    }

    let mut max_abs = 0.0f64;
    for j in 1..=best_order {
        let av = a[best_order][j].abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if !max_abs.is_finite() || max_abs < 1e-9 {
        return None;
    }
    // 12-bit signed quantized coefficients (range -2047..=2047) with shift in 0..=15.
    let exp = max_abs.log2().floor() as i32;
    let shift = (11 - exp).clamp(0, 15);
    let qscale = (1u32 << shift) as f64;
    let mut coeffs = Vec::with_capacity(best_order);
    let mut err_acc = 0.0f64;
    for j in 1..=best_order {
        let v = a[best_order][j] * qscale + err_acc;
        let q = v.round().clamp(-2047.0, 2047.0);
        err_acc = v - q;
        coeffs.push(q as i64);
    }
    Some((best_order, shift, coeffs))
}

fn best_partition(res: &[u64], max_k: u32, po_cands: &[usize]) -> (usize, u64, Vec<u32>) {
    let mut best_po = 0usize;
    let mut best_bits = u64::MAX;
    let mut best_ks = Vec::new();
    for &po in po_cands {
        let parts = 1usize << po;
        let base_sz = res.len() / parts;
        let rem = res.len() % parts;
        let mut total = (parts as u64) * 5;
        let mut ks = Vec::with_capacity(parts);
        let mut off = 0usize;
        for p in 0..parts {
            let len = base_sz + usize::from(p < rem);
            let slice = &res[off..off + len];
            let k = fast_rice_k(slice, max_k);
            total += estimate_rice_bits(slice, k);
            ks.push(k);
            off += len;
        }
        if total < best_bits {
            best_bits = total;
            best_po = po;
            best_ks = ks;
        }
    }
    (best_po, best_bits, best_ks)
}

fn write_partitions(bw: &mut BitWriter, res: &[u64], po: usize, ks: &[u32]) {
    bw.write_bits(po as u64, 3);
    let parts = 1usize << po;
    let base_sz = res.len() / parts;
    let rem = res.len() % parts;
    let mut off = 0usize;
    for (p, &k) in ks.iter().enumerate() {
        let len = base_sz + usize::from(p < rem);
        bw.write_bits(k as u64, 5);
        for &z in &res[off..off + len] {
            bw.write_rice(z, k);
        }
        off += len;
    }
}

// ---------- fixed polynomial / LPC prediction & channel encoding ----------

fn estimate_rice_bits(res: &[u64], k: u32) -> u64 {
    let mut bits = 0u64;
    for &z in res {
        let q = z >> k;
        if q < 16 {
            bits += q + 1 + k as u64;
        } else {
            let blen = (64 - z.leading_zeros()).max(1) as u64;
            bits += 23 + blen;
        }
    }
    bits
}

fn fast_rice_k(res: &[u64], max_k: u32) -> u32 {
    if res.is_empty() {
        return 0;
    }
    let mut sum = 0u128;
    for &z in res {
        sum += z as u128;
    }
    let mean = (sum / res.len() as u128) as u64;
    if mean == 0 {
        0
    } else {
        (63 - mean.leading_zeros()).min(max_k)
    }
}

fn encode_subframe(bw: &mut BitWriter, samples: &[i64], raw_bits: u32, try_lpc: bool) {
    let n = samples.len();
    if n == 0 {
        return;
    }
    let first = samples[0];
    let mut or_all = first as u64;
    let mut all_same = true;
    for &s in &samples[1..] {
        all_same &= s == first;
        or_all |= s as u64;
    }
    if all_same {
        bw.write_bits(SUB_CONST as u64, 2);
        bw.write_signed_fixed(first, raw_bits);
        return;
    }

    let wasted = or_all.trailing_zeros().min(raw_bits - 1);
    let eff_bits = raw_bits - wasted;
    let shifted_buf: Vec<i64>;
    let data = if wasted > 0 {
        shifted_buf = samples.iter().map(|&s| s >> wasted).collect();
        &shifted_buf
    } else {
        samples
    };

    // Single-pass order 0..=4 evaluation via finite differences.
    let max_order = 4.min(n.saturating_sub(1));
    let mut sums = [0u128; 5];
    let (mut p1, mut p2, mut p3, mut p4) = (0i64, 0i64, 0i64, 0i64);
    for (i, &x) in data.iter().enumerate() {
        sums[0] += zig64(x) as u128;
        let d1 = x.wrapping_sub(p1);
        p1 = x;
        if i >= 1 {
            sums[1] += zig64(d1) as u128;
        }
        let d2 = d1.wrapping_sub(p2);
        p2 = d1;
        if i >= 2 {
            sums[2] += zig64(d2) as u128;
        }
        let d3 = d2.wrapping_sub(p3);
        p3 = d2;
        if i >= 3 {
            sums[3] += zig64(d3) as u128;
        }
        let d4 = d3.wrapping_sub(p4);
        p4 = d3;
        if i >= 4 {
            sums[4] += zig64(d4) as u128;
        }
    }
    let best_order = (0..=max_order).min_by_key(|&o| sums[o]).unwrap_or(0);

    let mut res = Vec::with_capacity(n - best_order);
    match best_order {
        0 => {
            for &x in data {
                res.push(zig64(x));
            }
        }
        1 => {
            for i in 1..n {
                res.push(zig64(data[i].wrapping_sub(data[i - 1])));
            }
        }
        2 => {
            for i in 2..n {
                let p = data[i - 1].wrapping_mul(2).wrapping_sub(data[i - 2]);
                res.push(zig64(data[i].wrapping_sub(p)));
            }
        }
        3 => {
            for i in 3..n {
                let p = data[i - 1]
                    .wrapping_mul(3)
                    .wrapping_sub(data[i - 2].wrapping_mul(3))
                    .wrapping_add(data[i - 3]);
                res.push(zig64(data[i].wrapping_sub(p)));
            }
        }
        _ => {
            for i in 4..n {
                let p = data[i - 1]
                    .wrapping_mul(4)
                    .wrapping_sub(data[i - 2].wrapping_mul(6))
                    .wrapping_add(data[i - 3].wrapping_mul(4))
                    .wrapping_sub(data[i - 4]);
                res.push(zig64(data[i].wrapping_sub(p)));
            }
        }
    }

    let max_k = eff_bits.min(30);
    let po_cands: &[usize] = if try_lpc && res.len() >= 1024 {
        &[0, 2, 3, 4]
    } else if res.len() >= 512 {
        &[0, 3]
    } else {
        &[0]
    };
    let (best_po, best_bits, best_ks) = best_partition(&res, max_k, po_cands);
    let fixed_overhead = 2 + 5 + 3 + (best_order as u64) * (eff_bits as u64) + 3 + best_bits;

    let mut lpc_best: Option<(usize, i32, Vec<i64>, Vec<u64>, usize, Vec<u32>, u64)> = None;
    if try_lpc {
        if let Some((lpc_order, shift, coeffs)) = compute_lpc_quantized(data, MAX_LPC_ORDER) {
            let mut lres = Vec::with_capacity(n - lpc_order);
            for i in lpc_order..n {
                let mut pred = 0i64;
                for (j, &c) in coeffs.iter().enumerate() {
                    pred = pred.wrapping_add(c.wrapping_mul(data[i - 1 - j]));
                }
                lres.push(zig64(data[i].wrapping_sub(pred >> shift)));
            }
            let lpo_cands: &[usize] = if lres.len() >= 1024 {
                &[0, 2, 3, 4]
            } else {
                &[0]
            };
            let (lpo, lbits, lks) = best_partition(&lres, max_k, lpo_cands);
            // Header: 2(kind) + 5(wasted) + 4(order-1) + 4(shift) + order*12(coeffs) + order*eff_bits + 3(po).
            let lpc_total =
                2 + 5 + 4 + 4 + (lpc_order as u64) * 12 + (lpc_order as u64) * (eff_bits as u64) + 3 + lbits;
            if lpc_total < fixed_overhead {
                lpc_best = Some((lpc_order, shift, coeffs, lres, lpo, lks, lpc_total));
            }
        }
    }

    let raw_total = 2 + (n as u64) * (raw_bits as u64);
    let best_enc = lpc_best.as_ref().map_or(fixed_overhead, |x| x.6);
    if best_enc >= raw_total {
        bw.write_bits(SUB_RAW as u64, 2);
        for &s in samples {
            bw.write_signed_fixed(s, raw_bits);
        }
        return;
    }

    if let Some((lpc_order, shift, coeffs, lres, lpo, lks, _)) = lpc_best {
        bw.write_bits(SUB_LPC as u64, 2);
        bw.write_bits(wasted as u64, 5);
        bw.write_bits((lpc_order - 1) as u64, 4);
        bw.write_bits(shift as u64, 4);
        for &c in &coeffs {
            bw.write_signed_fixed(c, 12);
        }
        for &s in &data[..lpc_order] {
            bw.write_signed_fixed(s, eff_bits);
        }
        write_partitions(bw, &lres, lpo, &lks);
        return;
    }

    bw.write_bits(SUB_FIXED as u64, 2);
    bw.write_bits(wasted as u64, 5);
    bw.write_bits(best_order as u64, 3);
    for &s in &data[..best_order] {
        bw.write_signed_fixed(s, eff_bits);
    }
    write_partitions(bw, &res, best_po, &best_ks);
}

fn decode_subframe(
    br: &mut BitReader<'_>,
    n: usize,
    raw_bits: u32,
    allow_lpc: bool,
) -> Result<Vec<i64>, String> {
    let kind = br.read_bits(2)? as u8;
    match kind {
        SUB_RAW => {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(br.read_signed_fixed(raw_bits)?);
            }
            Ok(out)
        }
        SUB_CONST => {
            let v = br.read_signed_fixed(raw_bits)?;
            Ok(vec![v; n])
        }
        SUB_FIXED => {
            let wasted = br.read_bits(5)? as u32;
            if wasted >= raw_bits {
                return Err("invalid wasted bits".to_string());
            }
            let eff_bits = raw_bits - wasted;
            let order = br.read_bits(3)? as usize;
            if order > 4 || order > n {
                return Err("invalid fixed LPC order".to_string());
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..order {
                out.push(br.read_signed_fixed(eff_bits)?);
            }
            let po = br.read_bits(3)? as u32;
            if po > 4 {
                return Err("invalid partition order".to_string());
            }
            let res_len = n - order;
            let parts = 1usize << po;
            let base_sz = res_len / parts;
            let rem = res_len % parts;
            for p in 0..parts {
                let len = base_sz + usize::from(p < rem);
                let k = br.read_bits(5)? as u32;
                if k > eff_bits {
                    return Err("invalid Rice parameter".to_string());
                }
                match order {
                    0 => {
                        for _ in 0..len {
                            out.push(unzig64(br.read_rice(k)?));
                        }
                    }
                    1 => {
                        let mut p1 = out[out.len() - 1];
                        for _ in 0..len {
                            p1 = p1.wrapping_add(unzig64(br.read_rice(k)?));
                            out.push(p1);
                        }
                    }
                    2 => {
                        let mut p2 = out[out.len() - 2];
                        let mut p1 = out[out.len() - 1];
                        for _ in 0..len {
                            let v = p1
                                .wrapping_mul(2)
                                .wrapping_sub(p2)
                                .wrapping_add(unzig64(br.read_rice(k)?));
                            out.push(v);
                            p2 = p1;
                            p1 = v;
                        }
                    }
                    3 => {
                        let mut p3 = out[out.len() - 3];
                        let mut p2 = out[out.len() - 2];
                        let mut p1 = out[out.len() - 1];
                        for _ in 0..len {
                            let v = p1
                                .wrapping_mul(3)
                                .wrapping_sub(p2.wrapping_mul(3))
                                .wrapping_add(p3)
                                .wrapping_add(unzig64(br.read_rice(k)?));
                            out.push(v);
                            p3 = p2;
                            p2 = p1;
                            p1 = v;
                        }
                    }
                    _ => {
                        let mut p4 = out[out.len() - 4];
                        let mut p3 = out[out.len() - 3];
                        let mut p2 = out[out.len() - 2];
                        let mut p1 = out[out.len() - 1];
                        for _ in 0..len {
                            let v = p1
                                .wrapping_mul(4)
                                .wrapping_sub(p2.wrapping_mul(6))
                                .wrapping_add(p3.wrapping_mul(4))
                                .wrapping_sub(p4)
                                .wrapping_add(unzig64(br.read_rice(k)?));
                            out.push(v);
                            p4 = p3;
                            p3 = p2;
                            p2 = p1;
                            p1 = v;
                        }
                    }
                }
            }
            if wasted > 0 {
                for v in &mut out {
                    *v = v.wrapping_shl(wasted);
                }
            }
            Ok(out)
        }
        SUB_LPC => {
            if !allow_lpc {
                return Err("SUB_LPC in v1 stream".to_string());
            }
            let wasted = br.read_bits(5)? as u32;
            if wasted >= raw_bits {
                return Err("invalid wasted bits".to_string());
            }
            let eff_bits = raw_bits - wasted;
            let order = (br.read_bits(4)? as usize) + 1;
            if order > MAX_LPC_ORDER || order > n {
                return Err("invalid LPC order".to_string());
            }
            let shift = br.read_bits(4)? as u32;
            if shift > 15 {
                return Err("invalid LPC shift".to_string());
            }
            let mut coeffs = [0i64; MAX_LPC_ORDER];
            for c in &mut coeffs[..order] {
                *c = br.read_signed_fixed(12)?;
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..order {
                out.push(br.read_signed_fixed(eff_bits)?);
            }
            let po = br.read_bits(3)? as u32;
            if po > 4 {
                return Err("invalid partition order".to_string());
            }
            let res_len = n - order;
            let parts = 1usize << po;
            let base_sz = res_len / parts;
            let rem = res_len % parts;
            for p in 0..parts {
                let len = base_sz + usize::from(p < rem);
                let k = br.read_bits(5)? as u32;
                if k > eff_bits {
                    return Err("invalid Rice parameter".to_string());
                }
                for _ in 0..len {
                    let cur = out.len();
                    let mut pred = 0i64;
                    for (j, &c) in coeffs[..order].iter().enumerate() {
                        pred = pred.wrapping_add(c.wrapping_mul(out[cur - 1 - j]));
                    }
                    out.push((pred >> shift).wrapping_add(unzig64(br.read_rice(k)?)));
                }
            }
            if wasted > 0 {
                for v in &mut out {
                    *v = v.wrapping_shl(wasted);
                }
            }
            Ok(out)
        }
        _ => Err("bad audio subframe tag".to_string()),
    }
}

// ---------- fast 4-quarter lockstep i32 path (L3, 16-bit & 24-bit LE mono/stereo) ----------

#[inline]
fn pick_stereo_mode_i32(l: &[i32], r: &[i32], m: &mut [i32], s: &mut [i32]) -> u8 {
    let n = l.len();
    let (mut c_lr, mut c_ms, mut c_ls, mut c_rs) = (0u64, 0u64, 0u64, 0u64);
    let (mut pl, mut pr, mut pm, mut ps) = (l[0], r[0], (l[0] + r[0]) >> 1, l[0] - r[0]);
    m[0] = pm;
    s[0] = ps;
    for i in 1..n {
        let lv = l[i];
        let rv = r[i];
        let mv = (lv + rv) >> 1;
        let sv = lv - rv;
        m[i] = mv;
        s[i] = sv;
        let dl = lv.wrapping_sub(pl).unsigned_abs() as u64;
        let dr = rv.wrapping_sub(pr).unsigned_abs() as u64;
        let dm = mv.wrapping_sub(pm).unsigned_abs() as u64;
        let ds = sv.wrapping_sub(ps).unsigned_abs() as u64;
        c_lr += dl + dr;
        c_ms += dm + ds;
        c_ls += dl + ds;
        c_rs += dr + ds;
        pl = lv;
        pr = rv;
        pm = mv;
        ps = sv;
    }
    let mut best = (c_lr, CH_INDEP);
    if c_ms < best.0 {
        best = (c_ms, CH_MID_SIDE);
    }
    if c_ls < best.0 {
        best = (c_ls, CH_LEFT_SIDE);
    }
    if c_rs < best.0 {
        best = (c_rs, CH_RIGHT_SIDE);
    }
    best.1
}

#[inline]
fn fast_k_from_sum(sum: u64, count: usize, max_k: u32) -> u32 {
    if count == 0 {
        return 0;
    }
    let mean = sum / (count as u64);
    if mean == 0 {
        0
    } else {
        (63 - mean.leading_zeros()).min(max_k)
    }
}

fn encode_fast_chan(
    out: &mut Vec<u8>,
    data: &[i32],
    raw_slot_bytes: usize,
    max_k: u32,
    res_buf: &mut [u32; 1025],
    lane_buf: &mut Vec<u8>,
    bw: &mut BitWriter,
) {
    let n = data.len();
    // Sample first 512 frames (or full slice if smaller) to pick predictor order cheaply.
    let s_end = n.min(512);
    let (mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64);
    let (mut p1, mut p2, mut p3) = (0i32, 0i32, 0i32);
    for (i, &x) in data[..s_end].iter().enumerate() {
        let d1 = x.wrapping_sub(p1);
        p1 = x;
        if i >= 1 {
            s1 += zig32(d1) as u64;
        }
        let d2 = d1.wrapping_sub(p2);
        p2 = d1;
        if i >= 2 {
            s2 += zig32(d2) as u64;
        }
        let d3 = d2.wrapping_sub(p3);
        p3 = d2;
        if i >= 3 {
            s3 += zig32(d3) as u64;
        }
    }
    let order = if s3 <= s2 && s3 <= s1 {
        3usize
    } else if s2 <= s1 {
        2usize
    } else {
        1usize
    };

    let q_len = n / 4;
    let start_mark = out.len();
    out.push(order as u8);
    lane_buf.clear();
    let mut ks = [0u8; 4];
    let mut lens = [0usize; 4];
    for q in 0..4usize {
        let q0 = q * q_len;
        let q1 = if q == 3 { n } else { q0 + q_len };
        let qd = &data[q0..q1];
        for &sd in &qd[..order] {
            out.extend_from_slice(&sd.to_le_bytes());
        }
        let mut sum = 0u64;
        let rlen = qd.len() - order;
        let res_q = &mut res_buf[..rlen];
        match order {
            1 => {
                let mut prev = qd[0];
                for (dst, &cur) in res_q.iter_mut().zip(&qd[1..]) {
                    let z = zig32(cur.wrapping_sub(prev));
                    prev = cur;
                    sum += z as u64;
                    *dst = z;
                }
            }
            2 => {
                let (mut a, mut b) = (qd[0], qd[1]);
                for (dst, &cur) in res_q.iter_mut().zip(&qd[2..]) {
                    let p = b.wrapping_mul(2).wrapping_sub(a);
                    let z = zig32(cur.wrapping_sub(p));
                    a = b;
                    b = cur;
                    sum += z as u64;
                    *dst = z;
                }
            }
            _ => {
                let (mut a, mut b, mut c) = (qd[0], qd[1], qd[2]);
                for (dst, &cur) in res_q.iter_mut().zip(&qd[3..]) {
                    let p = c.wrapping_sub(b).wrapping_mul(3).wrapping_add(a);
                    let z = zig32(cur.wrapping_sub(p));
                    a = b;
                    b = c;
                    c = cur;
                    sum += z as u64;
                    *dst = z;
                }
            }
        }
        let k = fast_k_from_sum(sum, rlen, max_k);
        ks[q] = k as u8;
        bw.clear();
        if k <= 16 {
            let mut buf = 0u64;
            let mut bits = 0u32;
            let mask = (1u32 << k) - 1;
            let one_k = 1u64 << k;
            bw.out.reserve(rlen * 4 + 16);
            for &z in res_q.iter() {
                let qv = z >> k;
                if qv < 16 {
                    let total = qv + 1 + k;
                    let code = one_k | ((z & mask) as u64);
                    bits += total;
                    buf |= code << (64 - bits);
                    if bits >= 32 {
                        bw.out.extend_from_slice(&((buf >> 32) as u32).to_be_bytes());
                        buf <<= 32;
                        bits -= 32;
                    }
                } else {
                    bw.buf = buf;
                    bw.bits = bits;
                    bw.write_rice(z as u64, k);
                    buf = bw.buf;
                    bits = bw.bits;
                }
            }
            bw.buf = buf;
            bw.bits = bits;
        } else {
            for &z in res_q.iter() {
                bw.write_rice_u32(z, k);
            }
        }
        bw.flush_to_vec();
        lens[q] = bw.out.len();
        lane_buf.extend_from_slice(&bw.out);
    }
    out.extend_from_slice(&ks);
    for l in lens {
        write_varint(out, l as u64);
    }
    out.extend_from_slice(lane_buf);

    let encoded_len = out.len() - start_mark;
    if encoded_len >= 1 + n * raw_slot_bytes {
        out.truncate(start_mark);
        out.push(0xFF);
        for &s in data {
            let b = s.to_le_bytes();
            out.extend_from_slice(&b[..raw_slot_bytes]);
        }
    }
}

fn decode_fast_chan(
    src: &[u8],
    pos: &mut usize,
    dst: &mut [i32],
    raw_slot_bytes: usize,
    max_k: u32,
) -> Result<(), String> {
    let n = dst.len();
    let order = *src.get(*pos).ok_or_else(|| "fast audio order trunc".to_string())? as usize;
    *pos += 1;
    if order == 0xFF {
        let raw = take_slice(src, pos, n * raw_slot_bytes)?;
        for (d, c) in dst.iter_mut().zip(raw.chunks_exact(raw_slot_bytes)) {
            *d = match raw_slot_bytes {
                2 => i16::from_le_bytes([c[0], c[1]]) as i32,
                3 => {
                    let u = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                    ((u << 8) as i32) >> 8
                }
                _ => i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            };
        }
        return Ok(());
    }
    if !(1..=3).contains(&order) || n < 64 {
        return Err("invalid fast audio order".to_string());
    }
    let q_len = n / 4;
    let seed_bytes = take_slice(src, pos, 4 * order * 4)?;
    let ks = take_slice(src, pos, 4)?;
    for &kb in ks {
        if (kb as u32) > max_k {
            return Err("invalid fast audio k".to_string());
        }
    }
    let l0 = read_len(src, pos)?;
    let l1 = read_len(src, pos)?;
    let l2 = read_len(src, pos)?;
    let l3 = read_len(src, pos)?;
    let s0 = take_slice(src, pos, l0)?;
    let s1 = take_slice(src, pos, l1)?;
    let s2 = take_slice(src, pos, l2)?;
    let s3 = take_slice(src, pos, l3)?;

    let (k0, k1, k2, k3) = (ks[0] as u32, ks[1] as u32, ks[2] as u32, ks[3] as u32);
    let ss = [s0, s1, s2, s3];
    let ks_arr = [k0, k1, k2, k3];
    let (d0, rest) = dst.split_at_mut(q_len);
    let (d1, rest) = rest.split_at_mut(q_len);
    let (d2, d3) = rest.split_at_mut(q_len);
    let read_seed = |q: usize, j: usize| -> i32 {
        let o = (q * order + j) * 4;
        i32::from_le_bytes([
            seed_bytes[o],
            seed_bytes[o + 1],
            seed_bytes[o + 2],
            seed_bytes[o + 3],
        ])
    };
    for j in 0..order {
        d0[j] = read_seed(0, j);
        d1[j] = read_seed(1, j);
        d2[j] = read_seed(2, j);
        d3[j] = read_seed(3, j);
    }

    let sync_br = |br: &mut BitReader<'_>, bp: usize| {
        br.pos = bp >> 3;
        br.buf = 0;
        br.bits = 0;
        let skip = (bp & 7) as u32;
        if skip > 0 {
            br.refill();
            br.buf <<= skip;
            br.bits -= skip as i32;
        }
    };

    // Process 2 quarters at a time so all state stays in ARM64/x86-64 registers (zero stack spills).
    let mut ds = [d0, d1, d2, d3];
    let [ref mut da0, ref mut da1, ref mut da2, ref mut da3] = ds;
    let pairs = [(0usize, 1usize, &mut **da0, &mut **da1), (2usize, 3usize, &mut **da2, &mut **da3)];
    for (q0, q1, d_a, d_b) in pairs {
        let sa = ss[q0];
        let sb = ss[q1];
        let ka = ks_arr[q0];
        let kb = ks_arr[q1];
        let ma = (1u64 << ka) - 1;
        let mb = (1u64 << kb) - 1;
        let can_fast = (ka | kb) <= 24 && sa.len() >= 8 && sb.len() >= 8;
        let can_fast2 = (ka | kb) <= 8 && sa.len() >= 8 && sb.len() >= 8;
        let lima = sa.len().saturating_sub(8);
        let limb = sb.len().saturating_sub(8);
        let (mut bpa, mut bpb) = (0usize, 0usize);
        let mut bra = BitReader::new(sa);
        let mut brb = BitReader::new(sb);

        macro_rules! pull2_pair {
            ($r0a:ident, $r1a:ident, $r0b:ident, $r1b:ident) => {
                let pa = bpa >> 3;
                let pb = bpb >> 3;
                if pa > lima || pb > limb { break; }
                let wa = u64::from_be_bytes(sa[pa..pa + 8].try_into().unwrap()) << (bpa & 7);
                let wb = u64::from_be_bytes(sb[pb..pb + 8].try_into().unwrap()) << (bpb & 7);
                let q0a = wa.leading_zeros();
                let q1a = wb.leading_zeros();
                if (q0a | q1a) >= 16 { break; }
                let ta = (wa << (q0a + 1)).rotate_left(ka);
                let tb = (wb << (q1a + 1)).rotate_left(kb);
                let $r0a = (q0a << ka) | ((ta & ma) as u32);
                let $r1a = (q1a << kb) | ((tb & mb) as u32);
                let na = ta & !ma;
                let nb = tb & !mb;
                let q0b = na.leading_zeros();
                let q1b = nb.leading_zeros();
                if (q0b | q1b) >= 16 { break; }
                let $r0b = (q0b << ka) | (((na << (q0b + 1)).rotate_left(ka) & ma) as u32);
                let $r1b = (q1b << kb) | (((nb << (q1b + 1)).rotate_left(kb) & mb) as u32);
                bpa += (q0a + q0b + 2 + 2 * ka) as usize;
                bpb += (q1a + q1b + 2 + 2 * kb) as usize;
            };
        }
        macro_rules! pull1_pair {
            ($r0:ident, $r1:ident) => {
                let pa = bpa >> 3;
                let pb = bpb >> 3;
                if pa > lima || pb > limb { break; }
                let wa = u64::from_be_bytes(sa[pa..pa + 8].try_into().unwrap()) << (bpa & 7);
                let wb = u64::from_be_bytes(sb[pb..pb + 8].try_into().unwrap()) << (bpb & 7);
                let q0 = wa.leading_zeros();
                let q1 = wb.leading_zeros();
                if (q0 | q1) >= 16 { break; }
                let $r0 = (q0 << ka) | (((wa << (q0 + 1)).rotate_left(ka) & ma) as u32);
                let $r1 = (q1 << kb) | (((wb << (q1 + 1)).rotate_left(kb) & mb) as u32);
                bpa += (q0 + 1 + ka) as usize;
                bpb += (q1 + 1 + kb) as usize;
            };
        }

        match order {
            1 => {
                let (mut aa, mut ab) = (d_a[0], d_b[0]);
                let mut i = 1usize;
                if can_fast2 {
                    while i + 1 < q_len {
                        pull2_pair!(r0a, r1a, r0b, r1b);
                        aa = aa.wrapping_add(unzig32(r0a)); ab = ab.wrapping_add(unzig32(r1a));
                        d_a[i] = aa; d_b[i] = ab;
                        aa = aa.wrapping_add(unzig32(r0b)); ab = ab.wrapping_add(unzig32(r1b));
                        d_a[i + 1] = aa; d_b[i + 1] = ab;
                        i += 2;
                    }
                }
                if can_fast {
                    while i < q_len {
                        pull1_pair!(r0, r1);
                        aa = aa.wrapping_add(unzig32(r0)); ab = ab.wrapping_add(unzig32(r1));
                        d_a[i] = aa; d_b[i] = ab;
                        i += 1;
                    }
                    sync_br(&mut bra, bpa);
                    sync_br(&mut brb, bpb);
                }
                for j in i..q_len {
                    aa = aa.wrapping_add(unzig32(bra.read_rice_fast32(ka)?));
                    ab = ab.wrapping_add(unzig32(brb.read_rice_fast32(kb)?));
                    d_a[j] = aa; d_b[j] = ab;
                }
                if q1 == 3 {
                    for slot in &mut d_b[q_len..] {
                        ab = ab.wrapping_add(unzig32(brb.read_rice_fast32(kb)?));
                        *slot = ab;
                    }
                }
            }
            2 => {
                let (mut a2, mut a1) = (d_a[0], d_a[1]);
                let (mut b2, mut b1) = (d_b[0], d_b[1]);
                let mut i = 2usize;
                if can_fast2 {
                    while i + 1 < q_len {
                        pull2_pair!(r0a, r1a, r0b, r1b);
                        let va = a1.wrapping_mul(2).wrapping_sub(a2).wrapping_add(unzig32(r0a));
                        let vb = b1.wrapping_mul(2).wrapping_sub(b2).wrapping_add(unzig32(r1a));
                        let ua = va.wrapping_mul(2).wrapping_sub(a1).wrapping_add(unzig32(r0b));
                        let ub = vb.wrapping_mul(2).wrapping_sub(b1).wrapping_add(unzig32(r1b));
                        d_a[i] = va; d_b[i] = vb; d_a[i + 1] = ua; d_b[i + 1] = ub;
                        a2 = va; a1 = ua; b2 = vb; b1 = ub;
                        i += 2;
                    }
                }
                if can_fast {
                    while i < q_len {
                        pull1_pair!(r0, r1);
                        let va = a1.wrapping_mul(2).wrapping_sub(a2).wrapping_add(unzig32(r0));
                        let vb = b1.wrapping_mul(2).wrapping_sub(b2).wrapping_add(unzig32(r1));
                        d_a[i] = va; d_b[i] = vb;
                        a2 = a1; a1 = va; b2 = b1; b1 = vb;
                        i += 1;
                    }
                    sync_br(&mut bra, bpa);
                    sync_br(&mut brb, bpb);
                }
                for j in i..q_len {
                    let va = a1.wrapping_mul(2).wrapping_sub(a2).wrapping_add(unzig32(bra.read_rice_fast32(ka)?));
                    let vb = b1.wrapping_mul(2).wrapping_sub(b2).wrapping_add(unzig32(brb.read_rice_fast32(kb)?));
                    d_a[j] = va; d_b[j] = vb;
                    a2 = a1; a1 = va; b2 = b1; b1 = vb;
                }
                if q1 == 3 {
                    for slot in &mut d_b[q_len..] {
                        let vb = b1.wrapping_mul(2).wrapping_sub(b2).wrapping_add(unzig32(brb.read_rice_fast32(kb)?));
                        *slot = vb;
                        b2 = b1; b1 = vb;
                    }
                }
            }
            _ => {
                let (mut a3, mut a2, mut a1) = (d_a[0], d_a[1], d_a[2]);
                let (mut b3, mut b2, mut b1) = (d_b[0], d_b[1], d_b[2]);
                let mut i = 3usize;
                if can_fast2 {
                    while i + 1 < q_len {
                        pull2_pair!(r0a, r1a, r0b, r1b);
                        let va = a1.wrapping_sub(a2).wrapping_mul(3).wrapping_add(a3).wrapping_add(unzig32(r0a));
                        let vb = b1.wrapping_sub(b2).wrapping_mul(3).wrapping_add(b3).wrapping_add(unzig32(r1a));
                        let ua = va.wrapping_sub(a1).wrapping_mul(3).wrapping_add(a2).wrapping_add(unzig32(r0b));
                        let ub = vb.wrapping_sub(b1).wrapping_mul(3).wrapping_add(b2).wrapping_add(unzig32(r1b));
                        d_a[i] = va; d_b[i] = vb; d_a[i + 1] = ua; d_b[i + 1] = ub;
                        a3 = a1; a2 = va; a1 = ua; b3 = b1; b2 = vb; b1 = ub;
                        i += 2;
                    }
                }
                if can_fast {
                    while i < q_len {
                        pull1_pair!(r0, r1);
                        let va = a1.wrapping_sub(a2).wrapping_mul(3).wrapping_add(a3).wrapping_add(unzig32(r0));
                        let vb = b1.wrapping_sub(b2).wrapping_mul(3).wrapping_add(b3).wrapping_add(unzig32(r1));
                        d_a[i] = va; d_b[i] = vb;
                        a3 = a2; a2 = a1; a1 = va; b3 = b2; b2 = b1; b1 = vb;
                        i += 1;
                    }
                    sync_br(&mut bra, bpa);
                    sync_br(&mut brb, bpb);
                }
                for j in i..q_len {
                    let va = a1.wrapping_sub(a2).wrapping_mul(3).wrapping_add(a3).wrapping_add(unzig32(bra.read_rice_fast32(ka)?));
                    let vb = b1.wrapping_sub(b2).wrapping_mul(3).wrapping_add(b3).wrapping_add(unzig32(brb.read_rice_fast32(kb)?));
                    d_a[j] = va; d_b[j] = vb;
                    a3 = a2; a2 = a1; a1 = va; b3 = b2; b2 = b1; b1 = vb;
                }
                if q1 == 3 {
                    for slot in &mut d_b[q_len..] {
                        let vb = b1.wrapping_sub(b2).wrapping_mul(3).wrapping_add(b3).wrapping_add(unzig32(brb.read_rice_fast32(kb)?));
                        *slot = vb;
                        b3 = b2; b2 = b1; b1 = vb;
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------- fast v4 PFor fixed-width signed-residual codec (L3, 16/24-bit LE mono/stereo) ----------
// 4-quarter lockstep over 4096-frame blocks, 256-sample sub-blocks:
// - Optimal signed bit-width w chosen in O(32) from bit-length histogram to minimize w*n + exc*patch_bits.
// - Wrapping mod-2^16 arithmetic for i16 mono/mid/left/right (100% bijective, zero range checks).
// - Zero Huffman tables, zero unary loops, zero branch mispredicts; 4 samples/u64 load for w <= 14.

const PFOR_SUB: usize = 256;
const PFOR_MAX_SUBS: usize = 17; // up to 4096/256 + 1 tail sub-block

#[inline]
fn signed_width_u16(v: i16) -> usize {
    let m = (v ^ (v >> 15)) as u16;
    if m == 0 {
        usize::from(v != 0)
    } else {
        (17 - m.leading_zeros() as usize).min(16)
    }
}

#[inline]
fn signed_width_u32(v: i32) -> usize {
    let m = (v ^ (v >> 31)) as u32;
    if m == 0 {
        usize::from(v != 0)
    } else {
        (33 - m.leading_zeros() as usize).min(32)
    }
}

#[inline]
fn pick_pfor_width(hist: &[u32; 33], max_w: usize, patch_bits: usize) -> (usize, usize) {
    let mut best_w = max_w;
    let mut best_exc = 0usize;
    let mut best_cost = usize::MAX;
    let mut exc = 0usize;
    let mut w = max_w;
    loop {
        if exc < 256 {
            let cost = w * PFOR_SUB + exc * patch_bits;
            if cost < best_cost {
                best_cost = cost;
                best_w = w;
                best_exc = exc;
            }
        }
        if w == 0 {
            break;
        }
        exc += hist[w] as usize;
        w -= 1;
    }
    (best_w, best_exc)
}

#[inline]
fn pack_signed_i16(res: &[i16], w: usize, out: &mut Vec<u8>) {
    if w == 0 {
        return;
    }
    if w == 8 {
        out.reserve(res.len());
        for &r in res {
            out.push(r as u8);
        }
        return;
    }
    if w == 16 {
        out.reserve(res.len() * 2);
        for &r in res {
            out.extend_from_slice(&r.to_le_bytes());
        }
        return;
    }
    let mask = (1u64 << w) - 1;
    let wk = w as u32;
    let mut acc = 0u64;
    let mut bits = 0u32;
    out.reserve((res.len() * w + 7) / 8 + 8);
    let mut chunks = res.chunks_exact(4);
    if w <= 14 {
        for c in &mut chunks {
            let p = ((c[0] as u16 as u64) & mask)
                | (((c[1] as u16 as u64) & mask) << wk)
                | (((c[2] as u16 as u64) & mask) << (2 * wk))
                | (((c[3] as u16 as u64) & mask) << (3 * wk));
            let nb = bits + 4 * wk;
            acc |= p << bits;
            if nb >= 64 {
                out.extend_from_slice(&acc.to_le_bytes());
                acc = if bits == 0 { 0 } else { p >> (64 - bits) };
                bits = nb - 64;
            } else {
                bits = nb;
            }
        }
        while bits >= 32 {
            out.extend_from_slice(&(acc as u32).to_le_bytes());
            acc >>= 32;
            bits -= 32;
        }
    } else {
        for c in &mut chunks {
            for &r in c {
                acc |= ((r as u16 as u64) & mask) << bits;
                bits += wk;
                if bits >= 32 {
                    out.extend_from_slice(&(acc as u32).to_le_bytes());
                    acc >>= 32;
                    bits -= 32;
                }
            }
        }
    }
    for &r in chunks.remainder() {
        acc |= ((r as u16 as u64) & mask) << bits;
        bits += wk;
        if bits >= 32 {
            out.extend_from_slice(&(acc as u32).to_le_bytes());
            acc >>= 32;
            bits -= 32;
        }
    }
    while bits > 0 {
        out.push(acc as u8);
        acc >>= 8;
        bits = bits.saturating_sub(8);
    }
}

#[inline]
fn unpack_signed_i16(src: &[u8], w: usize, dst: &mut [i16]) {
    let n = dst.len();
    if w == 0 {
        dst.fill(0);
        return;
    }
    if w == 8 {
        for (d, &b) in dst.iter_mut().zip(src) {
            *d = b as i8 as i16;
        }
        return;
    }
    if w == 16 {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
            *d = i16::from_le_bytes([c[0], c[1]]);
        }
        return;
    }
    let sh = 16 - w as u32;
    let wk = w as u32;
    let mut bp = 0usize;
    let lim = src.len().saturating_sub(8);
    let mut i = 0usize;
    if src.len() >= 8 && w <= 14 {
        while i + 4 <= n {
            let p = bp >> 3;
            if p > lim {
                break;
            }
            let word = u64::from_le_bytes(src[p..p + 8].try_into().unwrap()) >> (bp & 7);
            dst[i] = ((word as i16) << sh) >> sh;
            dst[i + 1] = (((word >> wk) as i16) << sh) >> sh;
            dst[i + 2] = (((word >> (2 * wk)) as i16) << sh) >> sh;
            dst[i + 3] = (((word >> (3 * wk)) as i16) << sh) >> sh;
            bp += 4 * w;
            i += 4;
        }
    } else if src.len() >= 8 {
        while i + 2 <= n {
            let p = bp >> 3;
            if p > lim {
                break;
            }
            let word = u64::from_le_bytes(src[p..p + 8].try_into().unwrap()) >> (bp & 7);
            dst[i] = ((word as i16) << sh) >> sh;
            dst[i + 1] = (((word >> wk) as i16) << sh) >> sh;
            bp += 2 * w;
            i += 2;
        }
    }
    while i < n {
        let p = bp >> 3;
        let mut tmp = [0u8; 8];
        let av = (src.len() - p).min(8);
        tmp[..av].copy_from_slice(&src[p..p + av]);
        let word = u64::from_le_bytes(tmp) >> (bp & 7);
        dst[i] = ((word as i16) << sh) >> sh;
        bp += w;
        i += 1;
    }
}

#[inline]
fn pack_signed_i32(res: &[i32], w: usize, out: &mut Vec<u8>) {
    if w == 0 {
        return;
    }
    if w == 8 {
        out.reserve(res.len());
        for &r in res { out.push(r as u8); }
        return;
    }
    if w == 16 {
        out.reserve(res.len() * 2);
        for &r in res { out.extend_from_slice(&(r as i16).to_le_bytes()); }
        return;
    }
    if w == 32 {
        out.reserve(res.len() * 4);
        for &r in res { out.extend_from_slice(&r.to_le_bytes()); }
        return;
    }
    let mask = (1u64 << w) - 1;
    let mut acc = 0u64;
    let mut bits = 0u32;
    out.reserve((res.len() * w + 7) / 8 + 4);
    for &r in res {
        acc |= ((r as u32 as u64) & mask) << bits;
        bits += w as u32;
        if bits >= 32 {
            out.extend_from_slice(&(acc as u32).to_le_bytes());
            acc >>= 32;
            bits -= 32;
        }
    }
    while bits > 0 {
        out.push(acc as u8);
        acc >>= 8;
        bits = bits.saturating_sub(8);
    }
}

#[inline]
fn unpack_signed_i32(src: &[u8], w: usize, dst: &mut [i32]) {
    let n = dst.len();
    if w == 0 {
        dst.fill(0);
        return;
    }
    if w == 8 {
        for (d, &b) in dst.iter_mut().zip(src) { *d = b as i8 as i32; }
        return;
    }
    if w == 16 {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
            *d = i16::from_le_bytes([c[0], c[1]]) as i32;
        }
        return;
    }
    if w == 32 {
        for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
            *d = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        return;
    }
    let sh = 32 - w as u32;
    let wk = w as u32;
    let mut bp = 0usize;
    let lim = src.len().saturating_sub(8);
    let mut i = 0usize;
    if src.len() >= 8 && w <= 14 {
        while i + 4 <= n {
            let p = bp >> 3;
            if p > lim { break; }
            let word = u64::from_le_bytes(src[p..p + 8].try_into().unwrap()) >> (bp & 7);
            dst[i] = ((word as i32) << sh) >> sh;
            dst[i + 1] = (((word >> wk) as i32) << sh) >> sh;
            dst[i + 2] = (((word >> (2 * wk)) as i32) << sh) >> sh;
            dst[i + 3] = (((word >> (3 * wk)) as i32) << sh) >> sh;
            bp += 4 * w;
            i += 4;
        }
    } else if src.len() >= 8 && w <= 28 {
        while i + 2 <= n {
            let p = bp >> 3;
            if p > lim { break; }
            let word = u64::from_le_bytes(src[p..p + 8].try_into().unwrap()) >> (bp & 7);
            dst[i] = ((word as i32) << sh) >> sh;
            dst[i + 1] = (((word >> wk) as i32) << sh) >> sh;
            bp += 2 * w;
            i += 2;
        }
    }
    while i < n {
        let p = bp >> 3;
        let mut tmp = [0u8; 8];
        let av = (src.len() - p).min(8);
        tmp[..av].copy_from_slice(&src[p..p + av]);
        let word = u64::from_le_bytes(tmp) >> (bp & 7);
        dst[i] = ((word as i32) << sh) >> sh;
        bp += w;
        i += 1;
    }
}

struct PforScratch {
    r16: [i16; BLOCK_FRAMES],
    r32: [i32; BLOCK_FRAMES],
    ws: [u8; PFOR_MAX_SUBS],
    ecs: [u8; PFOR_MAX_SUBS],
    packed: Vec<u8>,
    excs: Vec<u8>,
}

impl PforScratch {
    fn new() -> Self {
        Self {
            r16: [0i16; BLOCK_FRAMES],
            r32: [0i32; BLOCK_FRAMES],
            ws: [0u8; PFOR_MAX_SUBS],
            ecs: [0u8; PFOR_MAX_SUBS],
            packed: Vec::with_capacity(BLOCK_FRAMES * 4 + 64),
            excs: Vec::with_capacity(1024),
        }
    }
}

fn encode_pfor_chan_i16(out: &mut Vec<u8>, data: &[i16], sc: &mut PforScratch) {
    let n = data.len();
    let s_end = n.min(512);
    let (mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64);
    let (mut p1, mut p2, mut p3) = (0i16, 0i16, 0i16);
    for (i, &x) in data[..s_end].iter().enumerate() {
        let d1 = x.wrapping_sub(p1); p1 = x;
        if i >= 1 { s1 += d1.unsigned_abs() as u64; }
        let d2 = d1.wrapping_sub(p2); p2 = d1;
        if i >= 2 { s2 += d2.unsigned_abs() as u64; }
        let d3 = d2.wrapping_sub(p3); p3 = d2;
        if i >= 3 { s3 += d3.unsigned_abs() as u64; }
    }
    let order = if s3 <= s2 && s3 <= s1 { 3usize } else if s2 <= s1 { 2usize } else { 1usize };

    let start_mark = out.len();
    out.push(order as u8);
    let q_len = n / 4;
    let mut r_tot = 0usize;
    for q in 0..4usize {
        let q0 = q * q_len;
        let q1 = if q == 3 { n } else { q0 + q_len };
        let qd = &data[q0..q1];
        for &sd in &qd[..order] {
            out.extend_from_slice(&sd.to_le_bytes());
        }
        let rlen = qd.len() - order;
        let dst = &mut sc.r16[r_tot..r_tot + rlen];
        match order {
            1 => {
                let mut pr = qd[0];
                for (d, &c) in dst.iter_mut().zip(&qd[1..]) {
                    *d = c.wrapping_sub(pr);
                    pr = c;
                }
            }
            2 => {
                let (mut d1, mut pr) = (qd[1].wrapping_sub(qd[0]), qd[1]);
                for (d, &c) in dst.iter_mut().zip(&qd[2..]) {
                    let nd1 = c.wrapping_sub(pr);
                    *d = nd1.wrapping_sub(d1);
                    pr = c;
                    d1 = nd1;
                }
            }
            _ => {
                let d1a = qd[1].wrapping_sub(qd[0]);
                let mut d1 = qd[2].wrapping_sub(qd[1]);
                let mut d2 = d1.wrapping_sub(d1a);
                let mut pr = qd[2];
                for (d, &c) in dst.iter_mut().zip(&qd[3..]) {
                    let nd1 = c.wrapping_sub(pr);
                    let nd2 = nd1.wrapping_sub(d1);
                    *d = nd2.wrapping_sub(d2);
                    pr = c;
                    d1 = nd1;
                    d2 = nd2;
                }
            }
        }
        r_tot += rlen;
    }

    sc.packed.clear();
    sc.excs.clear();
    let mut nsub = 0usize;
    let mut off = 0usize;
    while off < r_tot {
        let sl = (r_tot - off).min(PFOR_SUB);
        let sub = &sc.r16[off..off + sl];
        let mut hist = [0u32; 33];
        for &r in sub {
            hist[signed_width_u16(r)] += 1;
        }
        let (w, exp_exc) = pick_pfor_width(&hist, 16, 24);
        sc.ws[nsub] = w as u8;
        pack_signed_i16(sub, w, &mut sc.packed);
        let mut ec = 0u8;
        if exp_exc > 0 && w < 16 {
            for (i, &r) in sub.iter().enumerate() {
                if signed_width_u16(r) > w {
                    sc.excs.push(i as u8);
                    sc.excs.extend_from_slice(&r.to_le_bytes());
                    ec += 1;
                }
            }
        }
        sc.ecs[nsub] = ec;
        nsub += 1;
        off += sl;
    }
    out.extend_from_slice(&sc.ws[..nsub]);
    out.extend_from_slice(&sc.ecs[..nsub]);
    out.extend_from_slice(&sc.packed);
    out.extend_from_slice(&sc.excs);
    if out.len() - start_mark >= 1 + n * 2 {
        out.truncate(start_mark);
        out.push(0xFF);
        for &s in data {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
}

fn decode_pfor_chan_i16(src: &[u8], pos: &mut usize, dst: &mut [i16], r_buf: &mut [i16; BLOCK_FRAMES]) -> Result<(), String> {
    let n = dst.len();
    let order = *src.get(*pos).ok_or_else(|| "v4 i16 order trunc".to_string())? as usize;
    *pos += 1;
    if order == 0xFF {
        let raw = take_slice(src, pos, n * 2)?;
        for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
            *d = i16::from_le_bytes([c[0], c[1]]);
        }
        return Ok(());
    }
    if !(1..=3).contains(&order) || n < 64 {
        return Err("v4 invalid i16 order".to_string());
    }
    let seeds = take_slice(src, pos, 4 * order * 2)?;
    let r_tot = n - 4 * order;
    let nsub = (r_tot + PFOR_SUB - 1) / PFOR_SUB;
    let ws = take_slice(src, pos, nsub)?;
    let ecs = take_slice(src, pos, nsub)?;
    let mut pack_bytes = 0usize;
    let mut exc_bytes = 0usize;
    let mut off = 0usize;
    for s in 0..nsub {
        let sl = (r_tot - off).min(PFOR_SUB);
        let w = ws[s] as usize;
        if w > 16 {
            return Err("v4 i16 width OOB".to_string());
        }
        let ec = ecs[s] as usize;
        if ec > sl {
            return Err("v4 i16 exc count".to_string());
        }
        pack_bytes += (sl * w + 7) / 8;
        exc_bytes += ec * 3;
        off += sl;
    }
    let packed = take_slice(src, pos, pack_bytes)?;
    let excs = take_slice(src, pos, exc_bytes)?;
    let mut pp = 0usize;
    let mut ep = 0usize;
    let mut roff = 0usize;
    for s in 0..nsub {
        let sl = (r_tot - roff).min(PFOR_SUB);
        let w = ws[s] as usize;
        let psz = (sl * w + 7) / 8;
        let sub = &mut r_buf[roff..roff + sl];
        unpack_signed_i16(&packed[pp..pp + psz], w, sub);
        pp += psz;
        let ec = ecs[s] as usize;
        for _ in 0..ec {
            let idx = excs[ep] as usize;
            if idx >= sl {
                return Err("v4 i16 exc idx".to_string());
            }
            sub[idx] = i16::from_le_bytes([excs[ep + 1], excs[ep + 2]]);
            ep += 3;
        }
        roff += sl;
    }
    // 4-quarter lockstep wrapping i16 prefix reconstruction directly into dst.
    let q_len = n / 4;
    let rl0 = q_len - order;
    let rl3 = (n - 3 * q_len) - order;
    let r0 = &r_buf[0..rl0];
    let r1 = &r_buf[rl0..2 * rl0];
    let r2 = &r_buf[2 * rl0..3 * rl0];
    let r3 = &r_buf[3 * rl0..3 * rl0 + rl3];
    let (d0, rest) = dst.split_at_mut(q_len);
    let (d1, rest) = rest.split_at_mut(q_len);
    let (d2, d3) = rest.split_at_mut(q_len);
    let rs = |q: usize, j: usize| -> i16 {
        let o = (q * order + j) * 2;
        i16::from_le_bytes([seeds[o], seeds[o + 1]])
    };
    for j in 0..order {
        d0[j] = rs(0, j); d1[j] = rs(1, j); d2[j] = rs(2, j); d3[j] = rs(3, j);
    }
    match order {
        1 => {
            let (mut x0, mut x1, mut x2, mut x3) = (d0[0], d1[0], d2[0], d3[0]);
            for i in 0..rl0 {
                x0 = x0.wrapping_add(r0[i]); d0[i + 1] = x0;
                x1 = x1.wrapping_add(r1[i]); d1[i + 1] = x1;
                x2 = x2.wrapping_add(r2[i]); d2[i + 1] = x2;
                x3 = x3.wrapping_add(r3[i]); d3[i + 1] = x3;
            }
            for i in rl0..rl3 {
                x3 = x3.wrapping_add(r3[i]); d3[i + 1] = x3;
            }
        }
        2 => {
            let (mut x0, mut e0) = (d0[1], d0[1].wrapping_sub(d0[0]));
            let (mut x1, mut e1) = (d1[1], d1[1].wrapping_sub(d1[0]));
            let (mut x2, mut e2) = (d2[1], d2[1].wrapping_sub(d2[0]));
            let (mut x3, mut e3) = (d3[1], d3[1].wrapping_sub(d3[0]));
            for i in 0..rl0 {
                e0 = e0.wrapping_add(r0[i]); x0 = x0.wrapping_add(e0); d0[i + 2] = x0;
                e1 = e1.wrapping_add(r1[i]); x1 = x1.wrapping_add(e1); d1[i + 2] = x1;
                e2 = e2.wrapping_add(r2[i]); x2 = x2.wrapping_add(e2); d2[i + 2] = x2;
                e3 = e3.wrapping_add(r3[i]); x3 = x3.wrapping_add(e3); d3[i + 2] = x3;
            }
            for i in rl0..rl3 {
                e3 = e3.wrapping_add(r3[i]); x3 = x3.wrapping_add(e3); d3[i + 2] = x3;
            }
        }
        _ => {
            let (mut x0, mut e0, mut f0) = { let a = d0[1].wrapping_sub(d0[0]); let b = d0[2].wrapping_sub(d0[1]); (d0[2], b, b.wrapping_sub(a)) };
            let (mut x1, mut e1, mut f1) = { let a = d1[1].wrapping_sub(d1[0]); let b = d1[2].wrapping_sub(d1[1]); (d1[2], b, b.wrapping_sub(a)) };
            let (mut x2, mut e2, mut f2) = { let a = d2[1].wrapping_sub(d2[0]); let b = d2[2].wrapping_sub(d2[1]); (d2[2], b, b.wrapping_sub(a)) };
            let (mut x3, mut e3, mut f3) = { let a = d3[1].wrapping_sub(d3[0]); let b = d3[2].wrapping_sub(d3[1]); (d3[2], b, b.wrapping_sub(a)) };
            for i in 0..rl0 {
                f0 = f0.wrapping_add(r0[i]); e0 = e0.wrapping_add(f0); x0 = x0.wrapping_add(e0); d0[i + 3] = x0;
                f1 = f1.wrapping_add(r1[i]); e1 = e1.wrapping_add(f1); x1 = x1.wrapping_add(e1); d1[i + 3] = x1;
                f2 = f2.wrapping_add(r2[i]); e2 = e2.wrapping_add(f2); x2 = x2.wrapping_add(e2); d2[i + 3] = x2;
                f3 = f3.wrapping_add(r3[i]); e3 = e3.wrapping_add(f3); x3 = x3.wrapping_add(e3); d3[i + 3] = x3;
            }
            for i in rl0..rl3 {
                f3 = f3.wrapping_add(r3[i]); e3 = e3.wrapping_add(f3); x3 = x3.wrapping_add(e3); d3[i + 3] = x3;
            }
        }
    }
    Ok(())
}

fn encode_pfor_chan_i32(out: &mut Vec<u8>, data: &[i32], raw_slot_bytes: usize, sc: &mut PforScratch) {
    let n = data.len();
    let s_end = n.min(512);
    let (mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64);
    let (mut p1, mut p2, mut p3) = (0i32, 0i32, 0i32);
    for (i, &x) in data[..s_end].iter().enumerate() {
        let d1 = x.wrapping_sub(p1); p1 = x;
        if i >= 1 { s1 += d1.unsigned_abs() as u64; }
        let d2 = d1.wrapping_sub(p2); p2 = d1;
        if i >= 2 { s2 += d2.unsigned_abs() as u64; }
        let d3 = d2.wrapping_sub(p3); p3 = d2;
        if i >= 3 { s3 += d3.unsigned_abs() as u64; }
    }
    let order = if s3 <= s2 && s3 <= s1 { 3usize } else if s2 <= s1 { 2usize } else { 1usize };

    let start_mark = out.len();
    out.push(order as u8);
    let q_len = n / 4;
    let mut r_tot = 0usize;
    for q in 0..4usize {
        let q0 = q * q_len;
        let q1 = if q == 3 { n } else { q0 + q_len };
        let qd = &data[q0..q1];
        for &sd in &qd[..order] {
            out.extend_from_slice(&sd.to_le_bytes());
        }
        let rlen = qd.len() - order;
        let dst = &mut sc.r32[r_tot..r_tot + rlen];
        match order {
            1 => {
                let mut pr = qd[0];
                for (d, &c) in dst.iter_mut().zip(&qd[1..]) { *d = c.wrapping_sub(pr); pr = c; }
            }
            2 => {
                let (mut d1, mut pr) = (qd[1].wrapping_sub(qd[0]), qd[1]);
                for (d, &c) in dst.iter_mut().zip(&qd[2..]) {
                    let nd1 = c.wrapping_sub(pr);
                    *d = nd1.wrapping_sub(d1);
                    pr = c; d1 = nd1;
                }
            }
            _ => {
                let d1a = qd[1].wrapping_sub(qd[0]);
                let mut d1 = qd[2].wrapping_sub(qd[1]);
                let mut d2 = d1.wrapping_sub(d1a);
                let mut pr = qd[2];
                for (d, &c) in dst.iter_mut().zip(&qd[3..]) {
                    let nd1 = c.wrapping_sub(pr);
                    let nd2 = nd1.wrapping_sub(d1);
                    *d = nd2.wrapping_sub(d2);
                    pr = c; d1 = nd1; d2 = nd2;
                }
            }
        }
        r_tot += rlen;
    }

    sc.packed.clear();
    sc.excs.clear();
    let mut nsub = 0usize;
    let mut off = 0usize;
    while off < r_tot {
        let sl = (r_tot - off).min(PFOR_SUB);
        let sub = &sc.r32[off..off + sl];
        let mut hist = [0u32; 33];
        for &r in sub {
            hist[signed_width_u32(r)] += 1;
        }
        let (w, exp_exc) = pick_pfor_width(&hist, 32, 40);
        sc.ws[nsub] = w as u8;
        pack_signed_i32(sub, w, &mut sc.packed);
        let mut ec = 0u8;
        if exp_exc > 0 && w < 32 {
            for (i, &r) in sub.iter().enumerate() {
                if signed_width_u32(r) > w {
                    sc.excs.push(i as u8);
                    sc.excs.extend_from_slice(&r.to_le_bytes());
                    ec += 1;
                }
            }
        }
        sc.ecs[nsub] = ec;
        nsub += 1;
        off += sl;
    }
    out.extend_from_slice(&sc.ws[..nsub]);
    out.extend_from_slice(&sc.ecs[..nsub]);
    out.extend_from_slice(&sc.packed);
    out.extend_from_slice(&sc.excs);
    if out.len() - start_mark >= 1 + n * raw_slot_bytes {
        out.truncate(start_mark);
        out.push(0xFF);
        for &s in data {
            let b = s.to_le_bytes();
            out.extend_from_slice(&b[..raw_slot_bytes]);
        }
    }
}

fn decode_pfor_chan_i32(
    src: &[u8],
    pos: &mut usize,
    dst: &mut [i32],
    raw_slot_bytes: usize,
    r_buf: &mut [i32; BLOCK_FRAMES],
) -> Result<(), String> {
    let n = dst.len();
    let order = *src.get(*pos).ok_or_else(|| "v4 i32 order trunc".to_string())? as usize;
    *pos += 1;
    if order == 0xFF {
        let raw = take_slice(src, pos, n * raw_slot_bytes)?;
        for (d, c) in dst.iter_mut().zip(raw.chunks_exact(raw_slot_bytes)) {
            *d = match raw_slot_bytes {
                3 => {
                    let u = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                    ((u << 8) as i32) >> 8
                }
                _ => i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            };
        }
        return Ok(());
    }
    if !(1..=3).contains(&order) || n < 64 {
        return Err("v4 invalid i32 order".to_string());
    }
    let seeds = take_slice(src, pos, 4 * order * 4)?;
    let r_tot = n - 4 * order;
    let nsub = (r_tot + PFOR_SUB - 1) / PFOR_SUB;
    let ws = take_slice(src, pos, nsub)?;
    let ecs = take_slice(src, pos, nsub)?;
    let mut pack_bytes = 0usize;
    let mut exc_bytes = 0usize;
    let mut off = 0usize;
    for s in 0..nsub {
        let sl = (r_tot - off).min(PFOR_SUB);
        let w = ws[s] as usize;
        if w > 32 {
            return Err("v4 i32 width OOB".to_string());
        }
        let ec = ecs[s] as usize;
        if ec > sl {
            return Err("v4 i32 exc count".to_string());
        }
        pack_bytes += (sl * w + 7) / 8;
        exc_bytes += ec * 5;
        off += sl;
    }
    let packed = take_slice(src, pos, pack_bytes)?;
    let excs = take_slice(src, pos, exc_bytes)?;
    let mut pp = 0usize;
    let mut ep = 0usize;
    let mut roff = 0usize;
    for s in 0..nsub {
        let sl = (r_tot - roff).min(PFOR_SUB);
        let w = ws[s] as usize;
        let psz = (sl * w + 7) / 8;
        let sub = &mut r_buf[roff..roff + sl];
        unpack_signed_i32(&packed[pp..pp + psz], w, sub);
        pp += psz;
        let ec = ecs[s] as usize;
        for _ in 0..ec {
            let idx = excs[ep] as usize;
            if idx >= sl {
                return Err("v4 i32 exc idx".to_string());
            }
            sub[idx] = i32::from_le_bytes([excs[ep + 1], excs[ep + 2], excs[ep + 3], excs[ep + 4]]);
            ep += 5;
        }
        roff += sl;
    }
    let q_len = n / 4;
    let rl0 = q_len - order;
    let rl3 = (n - 3 * q_len) - order;
    let r0 = &r_buf[0..rl0];
    let r1 = &r_buf[rl0..2 * rl0];
    let r2 = &r_buf[2 * rl0..3 * rl0];
    let r3 = &r_buf[3 * rl0..3 * rl0 + rl3];
    let (d0, rest) = dst.split_at_mut(q_len);
    let (d1, rest) = rest.split_at_mut(q_len);
    let (d2, d3) = rest.split_at_mut(q_len);
    let rs = |q: usize, j: usize| -> i32 {
        let o = (q * order + j) * 4;
        i32::from_le_bytes([seeds[o], seeds[o + 1], seeds[o + 2], seeds[o + 3]])
    };
    for j in 0..order {
        d0[j] = rs(0, j); d1[j] = rs(1, j); d2[j] = rs(2, j); d3[j] = rs(3, j);
    }
    match order {
        1 => {
            let (mut x0, mut x1, mut x2, mut x3) = (d0[0], d1[0], d2[0], d3[0]);
            for i in 0..rl0 {
                x0 = x0.wrapping_add(r0[i]); d0[i + 1] = x0;
                x1 = x1.wrapping_add(r1[i]); d1[i + 1] = x1;
                x2 = x2.wrapping_add(r2[i]); d2[i + 1] = x2;
                x3 = x3.wrapping_add(r3[i]); d3[i + 1] = x3;
            }
            for i in rl0..rl3 {
                x3 = x3.wrapping_add(r3[i]); d3[i + 1] = x3;
            }
        }
        2 => {
            let (mut x0, mut e0) = (d0[1], d0[1].wrapping_sub(d0[0]));
            let (mut x1, mut e1) = (d1[1], d1[1].wrapping_sub(d1[0]));
            let (mut x2, mut e2) = (d2[1], d2[1].wrapping_sub(d2[0]));
            let (mut x3, mut e3) = (d3[1], d3[1].wrapping_sub(d3[0]));
            for i in 0..rl0 {
                e0 = e0.wrapping_add(r0[i]); x0 = x0.wrapping_add(e0); d0[i + 2] = x0;
                e1 = e1.wrapping_add(r1[i]); x1 = x1.wrapping_add(e1); d1[i + 2] = x1;
                e2 = e2.wrapping_add(r2[i]); x2 = x2.wrapping_add(e2); d2[i + 2] = x2;
                e3 = e3.wrapping_add(r3[i]); x3 = x3.wrapping_add(e3); d3[i + 2] = x3;
            }
            for i in rl0..rl3 {
                e3 = e3.wrapping_add(r3[i]); x3 = x3.wrapping_add(e3); d3[i + 2] = x3;
            }
        }
        _ => {
            let (mut x0, mut e0, mut f0) = { let a = d0[1].wrapping_sub(d0[0]); let b = d0[2].wrapping_sub(d0[1]); (d0[2], b, b.wrapping_sub(a)) };
            let (mut x1, mut e1, mut f1) = { let a = d1[1].wrapping_sub(d1[0]); let b = d1[2].wrapping_sub(d1[1]); (d1[2], b, b.wrapping_sub(a)) };
            let (mut x2, mut e2, mut f2) = { let a = d2[1].wrapping_sub(d2[0]); let b = d2[2].wrapping_sub(d2[1]); (d2[2], b, b.wrapping_sub(a)) };
            let (mut x3, mut e3, mut f3) = { let a = d3[1].wrapping_sub(d3[0]); let b = d3[2].wrapping_sub(d3[1]); (d3[2], b, b.wrapping_sub(a)) };
            for i in 0..rl0 {
                f0 = f0.wrapping_add(r0[i]); e0 = e0.wrapping_add(f0); x0 = x0.wrapping_add(e0); d0[i + 3] = x0;
                f1 = f1.wrapping_add(r1[i]); e1 = e1.wrapping_add(f1); x1 = x1.wrapping_add(e1); d1[i + 3] = x1;
                f2 = f2.wrapping_add(r2[i]); e2 = e2.wrapping_add(f2); x2 = x2.wrapping_add(e2); d2[i + 3] = x2;
                f3 = f3.wrapping_add(r3[i]); e3 = e3.wrapping_add(f3); x3 = x3.wrapping_add(e3); d3[i + 3] = x3;
            }
            for i in rl0..rl3 {
                f3 = f3.wrapping_add(r3[i]); e3 = e3.wrapping_add(f3); x3 = x3.wrapping_add(e3); d3[i + 3] = x3;
            }
        }
    }
    Ok(())
}

fn encode_fast_v4_pfor(input: &[u8], l: &AudioLayout) -> Option<Vec<u8>> {
    let ch = l.channels;
    let bps = l.bytes_per_sample;
    let frame_bytes = ch * bps;
    let trailer = &input[l.data_end..];
    let mut bs = Vec::with_capacity((l.data_end - l.data_start) / 2 + 64);
    let mut l16 = [0i16; BLOCK_FRAMES];
    let mut r16 = [0i16; BLOCK_FRAMES];
    let mut m16 = [0i16; BLOCK_FRAMES];
    let mut l32 = [0i32; BLOCK_FRAMES];
    let mut r32 = [0i32; BLOCK_FRAMES];
    let mut m32 = [0i32; BLOCK_FRAMES];
    let mut s32 = [0i32; BLOCK_FRAMES];
    let mut sc = PforScratch::new();

    let mut frame_off = 0usize;
    while frame_off < l.frames {
        let count = (l.frames - frame_off).min(BLOCK_FRAMES);
        let base = l.data_start + frame_off * frame_bytes;
        let block_raw = &input[base..base + count * frame_bytes];
        if count < 64 {
            bs.extend_from_slice(block_raw);
            frame_off += count;
            continue;
        }
        if ch == 1 {
            if l.fmt == PCM_I16_LE {
                for (d, c) in l16[..count].iter_mut().zip(block_raw.chunks_exact(2)) {
                    *d = i16::from_le_bytes([c[0], c[1]]);
                }
                encode_pfor_chan_i16(&mut bs, &l16[..count], &mut sc);
            } else {
                for (d, c) in l32[..count].iter_mut().zip(block_raw.chunks_exact(3)) {
                    let u = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                    *d = ((u << 8) as i32) >> 8;
                }
                encode_pfor_chan_i32(&mut bs, &l32[..count], bps, &mut sc);
            }
        } else if l.fmt == PCM_I16_LE {
            let (mut c_lr, mut c_ms, mut c_ls, mut c_rs) = (0u64, 0u64, 0u64, 0u64);
            let (mut pl, mut pr, mut pm, mut ps) = (0i32, 0i32, 0i32, 0i32);
            for (i, c) in block_raw.chunks_exact(4).enumerate() {
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let lv = (w as i16) as i32;
                let rv = ((w >> 16) as i16) as i32;
                let mv = (lv + rv) >> 1;
                let sv = lv - rv;
                l16[i] = lv as i16;
                r16[i] = rv as i16;
                m16[i] = mv as i16;
                s32[i] = sv;
                if i > 0 {
                    let dl = lv.wrapping_sub(pl).unsigned_abs() as u64;
                    let dr = rv.wrapping_sub(pr).unsigned_abs() as u64;
                    let dm = mv.wrapping_sub(pm).unsigned_abs() as u64;
                    let ds = sv.wrapping_sub(ps).unsigned_abs() as u64;
                    c_lr += dl + dr; c_ms += dm + ds; c_ls += dl + ds; c_rs += dr + ds;
                }
                pl = lv; pr = rv; pm = mv; ps = sv;
            }
            let mut best = (c_lr, CH_INDEP);
            if c_ms < best.0 { best = (c_ms, CH_MID_SIDE); }
            if c_ls < best.0 { best = (c_ls, CH_LEFT_SIDE); }
            if c_rs < best.0 { best = (c_rs, CH_RIGHT_SIDE); }
            bs.push(best.1);
            match best.1 {
                CH_MID_SIDE => {
                    encode_pfor_chan_i16(&mut bs, &m16[..count], &mut sc);
                    encode_pfor_chan_i32(&mut bs, &s32[..count], 4, &mut sc);
                }
                CH_LEFT_SIDE => {
                    encode_pfor_chan_i16(&mut bs, &l16[..count], &mut sc);
                    encode_pfor_chan_i32(&mut bs, &s32[..count], 4, &mut sc);
                }
                CH_RIGHT_SIDE => {
                    encode_pfor_chan_i32(&mut bs, &s32[..count], 4, &mut sc);
                    encode_pfor_chan_i16(&mut bs, &r16[..count], &mut sc);
                }
                _ => {
                    encode_pfor_chan_i16(&mut bs, &l16[..count], &mut sc);
                    encode_pfor_chan_i16(&mut bs, &r16[..count], &mut sc);
                }
            }
        } else {
            for ((lb, rb), c) in l32[..count].iter_mut().zip(&mut r32[..count]).zip(block_raw.chunks_exact(6)) {
                let ul = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                let ur = (c[3] as u32) | ((c[4] as u32) << 8) | ((c[5] as u32) << 16);
                *lb = ((ul << 8) as i32) >> 8;
                *rb = ((ur << 8) as i32) >> 8;
            }
            let mode = pick_stereo_mode_i32(&l32[..count], &r32[..count], &mut m32[..count], &mut s32[..count]);
            bs.push(mode);
            match mode {
                CH_MID_SIDE => {
                    encode_pfor_chan_i32(&mut bs, &m32[..count], bps, &mut sc);
                    encode_pfor_chan_i32(&mut bs, &s32[..count], 4, &mut sc);
                }
                CH_LEFT_SIDE => {
                    encode_pfor_chan_i32(&mut bs, &l32[..count], bps, &mut sc);
                    encode_pfor_chan_i32(&mut bs, &s32[..count], 4, &mut sc);
                }
                CH_RIGHT_SIDE => {
                    encode_pfor_chan_i32(&mut bs, &s32[..count], 4, &mut sc);
                    encode_pfor_chan_i32(&mut bs, &r32[..count], bps, &mut sc);
                }
                _ => {
                    encode_pfor_chan_i32(&mut bs, &l32[..count], bps, &mut sc);
                    encode_pfor_chan_i32(&mut bs, &r32[..count], bps, &mut sc);
                }
            }
        }
        frame_off += count;
    }

    write_audio_envelope(
        l.fmt | VER_V4_PFOR,
        ch,
        l.frames,
        &input[..l.data_start],
        trailer,
        &bs,
        input.len(),
    )
}

#[allow(dead_code)]
fn encode_fast_pcm(input: &[u8], l: &AudioLayout) -> Option<Vec<u8>> {
    let ch = l.channels;
    let bps = l.bytes_per_sample;
    let frame_bytes = ch * bps;
    let raw_bits = (bps * 8) as u32;
    let trailer = &input[l.data_end..];
    let mut bs = Vec::with_capacity((l.data_end - l.data_start) / 2 + 64);
    let mut l_buf = [0i32; BLOCK_FRAMES];
    let mut r_buf = [0i32; BLOCK_FRAMES];
    let mut m_buf = [0i32; BLOCK_FRAMES];
    let mut s_buf = [0i32; BLOCK_FRAMES];
    let mut res_buf = [0u32; 1025];
    let mut lane_buf = Vec::with_capacity(BLOCK_FRAMES * 4 + 64);
    let mut bw = BitWriter::with_capacity(1025 * 4 + 32);

    let mut frame_off = 0usize;
    while frame_off < l.frames {
        let count = (l.frames - frame_off).min(BLOCK_FRAMES);
        let base = l.data_start + frame_off * frame_bytes;
        let block_raw = &input[base..base + count * frame_bytes];
        if count < 64 {
            bs.extend_from_slice(block_raw);
            frame_off += count;
            continue;
        }
        if ch == 1 {
            if l.fmt == PCM_I16_LE {
                for (d, c) in l_buf[..count].iter_mut().zip(block_raw.chunks_exact(2)) {
                    *d = i16::from_le_bytes([c[0], c[1]]) as i32;
                }
            } else {
                for (d, c) in l_buf[..count].iter_mut().zip(block_raw.chunks_exact(3)) {
                    let u = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                    *d = ((u << 8) as i32) >> 8;
                }
            }
            encode_fast_chan(&mut bs, &l_buf[..count], bps, raw_bits, &mut res_buf, &mut lane_buf, &mut bw);
        } else {
            let mode = if l.fmt == PCM_I16_LE {
                let (mut c_lr, mut c_ms, mut c_ls, mut c_rs) = (0u64, 0u64, 0u64, 0u64);
                let (mut pl, mut pr, mut pm, mut ps) = (0i32, 0i32, 0i32, 0i32);
                for (i, c) in block_raw.chunks_exact(4).enumerate() {
                    let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let lv = (w as i16) as i32;
                    let rv = ((w >> 16) as i16) as i32;
                    let mv = (lv + rv) >> 1;
                    let sv = lv - rv;
                    l_buf[i] = lv;
                    r_buf[i] = rv;
                    m_buf[i] = mv;
                    s_buf[i] = sv;
                    if i > 0 {
                        let dl = lv.wrapping_sub(pl).unsigned_abs() as u64;
                        let dr = rv.wrapping_sub(pr).unsigned_abs() as u64;
                        let dm = mv.wrapping_sub(pm).unsigned_abs() as u64;
                        let ds = sv.wrapping_sub(ps).unsigned_abs() as u64;
                        c_lr += dl + dr;
                        c_ms += dm + ds;
                        c_ls += dl + ds;
                        c_rs += dr + ds;
                    }
                    pl = lv;
                    pr = rv;
                    pm = mv;
                    ps = sv;
                }
                let mut best = (c_lr, CH_INDEP);
                if c_ms < best.0 { best = (c_ms, CH_MID_SIDE); }
                if c_ls < best.0 { best = (c_ls, CH_LEFT_SIDE); }
                if c_rs < best.0 { best = (c_rs, CH_RIGHT_SIDE); }
                best.1
            } else {
                for ((lb, rb), c) in l_buf[..count]
                    .iter_mut()
                    .zip(&mut r_buf[..count])
                    .zip(block_raw.chunks_exact(6))
                {
                    let ul = (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16);
                    let ur = (c[3] as u32) | ((c[4] as u32) << 8) | ((c[5] as u32) << 16);
                    *lb = ((ul << 8) as i32) >> 8;
                    *rb = ((ur << 8) as i32) >> 8;
                }
                pick_stereo_mode_i32(&l_buf[..count], &r_buf[..count], &mut m_buf[..count], &mut s_buf[..count])
            };
            bs.push(mode);
            let side_slot = 4;
            match mode {
                CH_MID_SIDE => {
                    encode_fast_chan(&mut bs, &m_buf[..count], bps, raw_bits, &mut res_buf, &mut lane_buf, &mut bw);
                    encode_fast_chan(&mut bs, &s_buf[..count], side_slot, raw_bits + 1, &mut res_buf, &mut lane_buf, &mut bw);
                }
                CH_LEFT_SIDE => {
                    encode_fast_chan(&mut bs, &l_buf[..count], bps, raw_bits, &mut res_buf, &mut lane_buf, &mut bw);
                    encode_fast_chan(&mut bs, &s_buf[..count], side_slot, raw_bits + 1, &mut res_buf, &mut lane_buf, &mut bw);
                }
                CH_RIGHT_SIDE => {
                    encode_fast_chan(&mut bs, &s_buf[..count], side_slot, raw_bits + 1, &mut res_buf, &mut lane_buf, &mut bw);
                    encode_fast_chan(&mut bs, &r_buf[..count], bps, raw_bits, &mut res_buf, &mut lane_buf, &mut bw);
                }
                _ => {
                    encode_fast_chan(&mut bs, &l_buf[..count], bps, raw_bits, &mut res_buf, &mut lane_buf, &mut bw);
                    encode_fast_chan(&mut bs, &r_buf[..count], bps, raw_bits, &mut res_buf, &mut lane_buf, &mut bw);
                }
            }
        }
        frame_off += count;
    }

    let mut out = Vec::with_capacity(bs.len() + l.data_start + trailer.len() + 32);
    out.push(l.fmt | VER_V2_FAST);
    out.push(ch as u8);
    write_varint(&mut out, l.frames as u64);
    write_varint(&mut out, l.data_start as u64);
    out.extend_from_slice(&input[..l.data_start]);
    write_varint(&mut out, trailer.len() as u64);
    out.extend_from_slice(trailer);
    write_varint(&mut out, bs.len() as u64);
    out.extend_from_slice(&bs);
    (out.len() < input.len()).then_some(out)
}

#[inline]
fn write_i32_sample(v: i32, fmt: u8, dst: &mut [u8]) -> Result<(), String> {
    if fmt == PCM_I16_LE {
        if !(i16::MIN as i32..=i16::MAX as i32).contains(&v) {
            return Err("i16 sample out of range".to_string());
        }
        let b = (v as i16).to_le_bytes();
        dst[0] = b[0];
        dst[1] = b[1];
    } else {
        if !(-(1 << 23)..=(1 << 23) - 1).contains(&v) {
            return Err("i24 sample out of range".to_string());
        }
        let b = v.to_le_bytes();
        dst[0] = b[0];
        dst[1] = b[1];
        dst[2] = b[2];
    }
    Ok(())
}

// ---------- header/trailer zero-RLE & exact-period bailout ----------

/// Zero/literal PackBits-style RLE for WAV FLLR/padding chunks:
/// tag 0..=127 => (tag + 1) literal bytes; tag 128..=255 => (tag - 126) zero bytes (2..=129).
fn zero_rle_encode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len().min(512));
    let mut i = 0usize;
    while i < src.len() {
        if src[i] == 0 {
            let mut j = i;
            while j < src.len() && src[j] == 0 && j - i < 129 {
                j += 1;
            }
            let zlen = j - i;
            if zlen >= 2 {
                out.push((zlen as u8) + 126);
                i = j;
                continue;
            }
        }
        let lit_start = i;
        while i < src.len() && i - lit_start < 128 {
            if i + 1 < src.len() && src[i] == 0 && src[i + 1] == 0 {
                break;
            }
            i += 1;
        }
        let llen = i - lit_start;
        out.push((llen - 1) as u8);
        out.extend_from_slice(&src[lit_start..i]);
    }
    out
}

fn zero_rle_decode(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected_len);
    let mut p = 0usize;
    while p < src.len() {
        let tag = src[p];
        p += 1;
        if tag < 128 {
            let n = tag as usize + 1;
            let s = take_slice(src, &mut p, n)?;
            if out.len().checked_add(n).is_none_or(|e| e > expected_len) {
                return Err("audio rle lit overflow".to_string());
            }
            out.extend_from_slice(s);
        } else {
            let n = tag as usize - 126;
            if out.len().checked_add(n).is_none_or(|e| e > expected_len) {
                return Err("audio rle zero overflow".to_string());
            }
            out.resize(out.len() + n, 0);
        }
    }
    if out.len() != expected_len {
        return Err("audio rle len mismatch".to_string());
    }
    Ok(out)
}

fn write_audio_envelope(tag: u8, ch: usize, frames: usize, hdr: &[u8], trailer: &[u8], bs: &[u8], raw_len: usize) -> Option<Vec<u8>> {
    let try_rle = hdr.len() >= 128 || trailer.len() >= 128;
    let (use_rle, h_rle, t_rle) = if try_rle {
        let hr = zero_rle_encode(hdr);
        let tr = zero_rle_encode(trailer);
        if hr.len() + tr.len() + 16 < hdr.len() + trailer.len() {
            (true, hr, tr)
        } else {
            (false, Vec::new(), Vec::new())
        }
    } else {
        (false, Vec::new(), Vec::new())
    };
    let mut out = Vec::with_capacity(bs.len() + if use_rle { h_rle.len() + t_rle.len() } else { hdr.len() + trailer.len() } + 40);
    out.push(tag);
    out.push((ch as u8) | if use_rle { CH_HDR_RLE_FLAG } else { 0 });
    write_varint(&mut out, frames as u64);
    write_varint(&mut out, hdr.len() as u64);
    if use_rle {
        write_varint(&mut out, h_rle.len() as u64);
        out.extend_from_slice(&h_rle);
    } else {
        out.extend_from_slice(hdr);
    }
    write_varint(&mut out, trailer.len() as u64);
    if use_rle {
        write_varint(&mut out, t_rle.len() as u64);
        out.extend_from_slice(&t_rle);
    } else {
        out.extend_from_slice(trailer);
    }
    write_varint(&mut out, bs.len() as u64);
    out.extend_from_slice(bs);
    (out.len() < raw_len).then_some(out)
}

/// Detects exact multi-byte frame periodicity (e.g., synthesized test tones repeating verbatim
/// every N frames like 44.1 kHz / 1 kHz => lag=441) so LZ/BWT handles them instead of LPC/PFor.
fn has_exact_period(input: &[u8], l: &AudioLayout) -> bool {
    let fb = l.channels * l.bytes_per_sample;
    if fb < 2 || fb > 8 || l.frames < 128 {
        return false;
    }
    let sample_frames = l.frames.min(4096);
    let mut seen = [u16::MAX; 512];
    let mut matches = 0usize;
    let mut best_cnt = 0usize;
    let mut cand_lag = 0usize;
    let mut cand_cnt = 0usize;
    for i in 0..sample_frames {
        let off = l.data_start + i * fb;
        let sl = &input[off..off + fb];
        let mut h = 0x811c_9dc5u32;
        for &b in sl {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
        let slot = (h >> 23) as usize;
        let prev = seen[slot];
        seen[slot] = i as u16;
        if prev != u16::MAX {
            let p = prev as usize;
            let lag = i - p;
            if (8..=2048).contains(&lag) && &input[l.data_start + p * fb..][..fb] == sl {
                // Skip exact silence runs.
                if sl.iter().any(|&b| b != 0) {
                    matches += 1;
                    if lag == cand_lag {
                        cand_cnt += 1;
                    } else if cand_cnt == 0 {
                        cand_lag = lag;
                        cand_cnt = 1;
                    } else {
                        cand_cnt -= 1;
                    }
                    if cand_cnt > best_cnt {
                        best_cnt = cand_cnt;
                    }
                }
            }
        }
    }
    matches * 100 >= sample_frames * 20 && best_cnt >= 32
}

// ---------- public API ----------

pub fn probe(input: &[u8]) -> bool {
    let Some(l) = AudioLayout::parse(input) else {
        return false;
    };
    // 8-bit unsigned PCM (often SFX/chiptunes) compresses tighter & ~7x faster in LZ/BWT.
    l.frames >= 16 && l.bytes_per_sample >= 2
}

pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    let l = AudioLayout::parse(input)?;
    if l.frames < 16 || l.bytes_per_sample < 2 {
        return None;
    }
    if level <= 5 && matches!(l.fmt, PCM_I16_LE | PCM_I24_LE) && matches!(l.channels, 1 | 2) {
        let res = encode_fast_v4_pfor(input, &l)?;
        if res.len() * 100 > input.len() * 50 && has_exact_period(input, &l) {
            return None;
        }
        return Some(res);
    }
    if l.bytes_per_sample >= 3 && has_exact_period(input, &l) {
        return None;
    }
    let use_lpc = level >= 6;
    let ch = l.channels;
    let bps = l.bytes_per_sample;
    let raw_bits = (bps * 8) as u32;
    let frame_bytes = ch * bps;
    let trailer = &input[l.data_end..];
    let mut bw = BitWriter::with_capacity((l.data_end - l.data_start) / 2 + 64);

    let mut ch_bufs: Vec<Vec<i64>> = (0..ch).map(|_| Vec::with_capacity(BLOCK_FRAMES)).collect();
    let mut mid_buf = Vec::with_capacity(BLOCK_FRAMES);
    let mut side_buf = Vec::with_capacity(BLOCK_FRAMES);

    let mut frame_off = 0usize;
    while frame_off < l.frames {
        let count = (l.frames - frame_off).min(BLOCK_FRAMES);
        for b in &mut ch_bufs {
            b.clear();
        }
        let base = l.data_start + frame_off * frame_bytes;
        for f in 0..count {
            let fb = base + f * frame_bytes;
            for (c, buf) in ch_bufs.iter_mut().enumerate() {
                buf.push(decode_sample(&input[fb + c * bps..fb + (c + 1) * bps], l.fmt));
            }
        }

        if ch == 2 {
            mid_buf.clear();
            side_buf.clear();
            let (mut c_lr, mut c_ms, mut c_ls, mut c_rs) = (0u128, 0u128, 0u128, 0u128);
            for i in 0..count {
                let lv = ch_bufs[0][i];
                let rv = ch_bufs[1][i];
                let s = lv - rv;
                let m = (lv + rv) >> 1;
                mid_buf.push(m);
                side_buf.push(s);
                if i > 0 {
                    let dl = (lv - ch_bufs[0][i - 1]).unsigned_abs() as u128;
                    let dr = (rv - ch_bufs[1][i - 1]).unsigned_abs() as u128;
                    let dm = (m - mid_buf[i - 1]).unsigned_abs() as u128;
                    let ds = (s - side_buf[i - 1]).unsigned_abs() as u128;
                    c_lr += dl + dr;
                    c_ms += dm + ds;
                    c_ls += dl + ds;
                    c_rs += dr + ds;
                }
            }
            if use_lpc {
                let mut best = (c_lr, CH_INDEP);
                if c_ms < best.0 {
                    best = (c_ms, CH_MID_SIDE);
                }
                if c_ls < best.0 {
                    best = (c_ls, CH_LEFT_SIDE);
                }
                if c_rs < best.0 {
                    best = (c_rs, CH_RIGHT_SIDE);
                }
                bw.write_bits(best.1 as u64, 2);
                match best.1 {
                    CH_MID_SIDE => {
                        encode_subframe(&mut bw, &mid_buf, raw_bits, true);
                        encode_subframe(&mut bw, &side_buf, raw_bits + 1, true);
                    }
                    CH_LEFT_SIDE => {
                        encode_subframe(&mut bw, &ch_bufs[0], raw_bits, true);
                        encode_subframe(&mut bw, &side_buf, raw_bits + 1, true);
                    }
                    CH_RIGHT_SIDE => {
                        encode_subframe(&mut bw, &side_buf, raw_bits + 1, true);
                        encode_subframe(&mut bw, &ch_bufs[1], raw_bits, true);
                    }
                    _ => {
                        encode_subframe(&mut bw, &ch_bufs[0], raw_bits, true);
                        encode_subframe(&mut bw, &ch_bufs[1], raw_bits, true);
                    }
                }
            } else if c_ms < c_lr {
                bw.write_bits(CH_MID_SIDE as u64, 1);
                encode_subframe(&mut bw, &mid_buf, raw_bits, false);
                encode_subframe(&mut bw, &side_buf, raw_bits + 1, false);
            } else {
                bw.write_bits(CH_INDEP as u64, 1);
                encode_subframe(&mut bw, &ch_bufs[0], raw_bits, false);
                encode_subframe(&mut bw, &ch_bufs[1], raw_bits, false);
            }
        } else {
            for buf in &ch_bufs {
                encode_subframe(&mut bw, buf, raw_bits, use_lpc);
            }
        }
        frame_off += count;
    }

    let bs = bw.finish();
    write_audio_envelope(
        l.fmt | if use_lpc { VER_V2_LPC } else { VER_V1 },
        ch,
        l.frames,
        &input[..l.data_start],
        trailer,
        &bs,
        input.len(),
    )
}

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if payload.len() < 4 {
        return Err("audio payload too short".to_string());
    }
    let mut pos = 0usize;
    let tag = payload[pos];
    pos += 1;
    let ver = tag & VER_MASK;
    let fmt = tag & 0x0F;
    let ch_raw = payload[pos];
    pos += 1;
    let hdr_rle = (ch_raw & CH_HDR_RLE_FLAG) != 0;
    let ch = (ch_raw & !CH_HDR_RLE_FLAG) as usize;
    if !matches!(ver, VER_V1 | VER_V2_LPC | VER_V2_FAST | VER_V4_PFOR)
        || fmt > PCM_I32_BE
        || ch == 0
        || ch > MAX_CHANNELS
    {
        return Err("invalid audio format".to_string());
    }
    if matches!(ver, VER_V2_FAST | VER_V4_PFOR)
        && (!matches!(fmt, PCM_I16_LE | PCM_I24_LE) || !matches!(ch, 1 | 2))
    {
        return Err("invalid fast audio format".to_string());
    }
    let bps = sample_width(fmt);
    let raw_bits = (bps * 8) as u32;
    let frames = read_len(payload, &mut pos)?;
    let hdr_len = read_len(payload, &mut pos)?;
    if hdr_len > MAX_HEADER_OR_TRAILER {
        return Err("audio header bounds".to_string());
    }
    let hdr_owned: Vec<u8>;
    let hdr: &[u8] = if hdr_rle {
        let hrl = read_len(payload, &mut pos)?;
        let hs = take_slice(payload, &mut pos, hrl)?;
        hdr_owned = zero_rle_decode(hs, hdr_len)?;
        &hdr_owned
    } else {
        take_slice(payload, &mut pos, hdr_len)?
    };
    let trailer_len = read_len(payload, &mut pos)?;
    if trailer_len > MAX_HEADER_OR_TRAILER {
        return Err("audio trailer bounds".to_string());
    }
    let tr_owned: Vec<u8>;
    let trailer: &[u8] = if hdr_rle {
        let trl = read_len(payload, &mut pos)?;
        let ts = take_slice(payload, &mut pos, trl)?;
        tr_owned = zero_rle_decode(ts, trailer_len)?;
        &tr_owned
    } else {
        take_slice(payload, &mut pos, trailer_len)?
    };
    let frame_bytes = ch.checked_mul(bps).ok_or_else(|| "frame bytes overflow".to_string())?;
    let data_bytes = frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| "data bytes overflow".to_string())?;
    let total = hdr_len
        .checked_add(data_bytes)
        .and_then(|v| v.checked_add(trailer_len))
        .ok_or_else(|| "audio size overflow".to_string())?;
    if total != expected_len {
        return Err("audio expected_len mismatch".to_string());
    }
    let bs_len = read_len(payload, &mut pos)?;
    let bs = take_slice(payload, &mut pos, bs_len)?;
    if pos != payload.len() {
        return Err("trailing bytes in audio frame".to_string());
    }

    let mut out = vec![0u8; expected_len];
    out[..hdr_len].copy_from_slice(hdr);
    out[hdr_len + data_bytes..].copy_from_slice(trailer);

    if ver == VER_V4_PFOR {
        let mut bp = 0usize;
        let mut r16_buf = [0i16; BLOCK_FRAMES];
        let mut r32_buf = [0i32; BLOCK_FRAMES];
        let mut a16 = [0i16; BLOCK_FRAMES];
        let mut b16 = [0i16; BLOCK_FRAMES];
        let mut a32 = [0i32; BLOCK_FRAMES];
        let mut b32 = [0i32; BLOCK_FRAMES];
        let mut frame_off = 0usize;
        while frame_off < frames {
            let count = (frames - frame_off).min(BLOCK_FRAMES);
            let base = hdr_len + frame_off * frame_bytes;
            if count < 64 {
                let raw = take_slice(bs, &mut bp, count * frame_bytes)?;
                out[base..base + count * frame_bytes].copy_from_slice(raw);
                frame_off += count;
                continue;
            }
            if ch == 1 {
                if fmt == PCM_I16_LE {
                    decode_pfor_chan_i16(bs, &mut bp, &mut a16[..count], &mut r16_buf)?;
                    let blk_out = &mut out[base..base + count * 2];
                    let mut chunks = blk_out.chunks_exact_mut(8);
                    let mut i = 0usize;
                    for dst in &mut chunks {
                        let p = ((a16[i] as u16) as u64)
                            | (((a16[i + 1] as u16) as u64) << 16)
                            | (((a16[i + 2] as u16) as u64) << 32)
                            | (((a16[i + 3] as u16) as u64) << 48);
                        dst.copy_from_slice(&p.to_le_bytes());
                        i += 4;
                    }
                    for (dst, &v) in chunks.into_remainder().chunks_exact_mut(2).zip(&a16[i..count]) {
                        dst.copy_from_slice(&v.to_le_bytes());
                    }
                } else {
                    decode_pfor_chan_i32(bs, &mut bp, &mut a32[..count], bps, &mut r32_buf)?;
                    let mut bad = 0u64;
                    for (dst, &v) in out[base..base + count * 3].chunks_exact_mut(3).zip(&a32[..count]) {
                        bad |= (v as i64 + (1 << 23)) as u64 >> 24;
                        let b = v.to_le_bytes();
                        dst[0] = b[0]; dst[1] = b[1]; dst[2] = b[2];
                    }
                    if bad != 0 {
                        return Err("v3 i24 sample out of range".to_string());
                    }
                }
            } else {
                let mode = *bs.get(bp).ok_or_else(|| "v3 audio mode trunc".to_string())?;
                bp += 1;
                if mode > CH_RIGHT_SIDE {
                    return Err("invalid v3 stereo mode".to_string());
                }
                let blk_out = &mut out[base..base + count * frame_bytes];
                let mut bad = 0u64;
                if fmt == PCM_I16_LE {
                    match mode {
                        CH_MID_SIDE => {
                            decode_pfor_chan_i16(bs, &mut bp, &mut a16[..count], &mut r16_buf)?;
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], 4, &mut r32_buf)?;
                            let mut chunks = blk_out.chunks_exact_mut(8);
                            let mut i = 0usize;
                            for dst in &mut chunks {
                                let s0 = b32[i] as i64;
                                let m2_0 = (a16[i] as i64) * 2 + (s0 & 1);
                                let lv0 = (m2_0 + s0) >> 1;
                                let rv0 = (m2_0 - s0) >> 1;
                                let s1 = b32[i + 1] as i64;
                                let m2_1 = (a16[i + 1] as i64) * 2 + (s1 & 1);
                                let lv1 = (m2_1 + s1) >> 1;
                                let rv1 = (m2_1 - s1) >> 1;
                                bad |= ((lv0 + 32768) | (rv0 + 32768) | (lv1 + 32768) | (rv1 + 32768)) as u64 >> 16;
                                let p = ((lv0 as u16) as u64)
                                    | (((rv0 as u16) as u64) << 16)
                                    | (((lv1 as u16) as u64) << 32)
                                    | (((rv1 as u16) as u64) << 48);
                                dst.copy_from_slice(&p.to_le_bytes());
                                i += 2;
                            }
                            for (dst, (&mc, &sc)) in chunks.into_remainder().chunks_exact_mut(4).zip(a16[i..count].iter().zip(&b32[i..count])) {
                                let s = sc as i64;
                                let m2 = (mc as i64) * 2 + (s & 1);
                                let lv = (m2 + s) >> 1;
                                let rv = (m2 - s) >> 1;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                dst.copy_from_slice(&(((lv as u16) as u32) | (((rv as u16) as u32) << 16)).to_le_bytes());
                            }
                        }
                        CH_LEFT_SIDE => {
                            decode_pfor_chan_i16(bs, &mut bp, &mut a16[..count], &mut r16_buf)?;
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], 4, &mut r32_buf)?;
                            for ((dst, &lc), &sc) in blk_out.chunks_exact_mut(4).zip(&a16[..count]).zip(&b32[..count]) {
                                let lv = lc as i64;
                                let rv = lv - sc as i64;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                dst.copy_from_slice(&(((lv as u16) as u32) | (((rv as u16) as u32) << 16)).to_le_bytes());
                            }
                        }
                        CH_RIGHT_SIDE => {
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], 4, &mut r32_buf)?;
                            decode_pfor_chan_i16(bs, &mut bp, &mut a16[..count], &mut r16_buf)?;
                            for ((dst, &rc), &sc) in blk_out.chunks_exact_mut(4).zip(&a16[..count]).zip(&b32[..count]) {
                                let rv = rc as i64;
                                let lv = rv + sc as i64;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                dst.copy_from_slice(&(((lv as u16) as u32) | (((rv as u16) as u32) << 16)).to_le_bytes());
                            }
                        }
                        _ => {
                            decode_pfor_chan_i16(bs, &mut bp, &mut a16[..count], &mut r16_buf)?;
                            decode_pfor_chan_i16(bs, &mut bp, &mut b16[..count], &mut r16_buf)?;
                            for ((dst, &lc), &rc) in blk_out.chunks_exact_mut(4).zip(&a16[..count]).zip(&b16[..count]) {
                                dst.copy_from_slice(&(((lc as u16) as u32) | (((rc as u16) as u32) << 16)).to_le_bytes());
                            }
                        }
                    }
                    if bad != 0 {
                        return Err("v3 i16 sample out of range".to_string());
                    }
                } else {
                    match mode {
                        CH_MID_SIDE => {
                            decode_pfor_chan_i32(bs, &mut bp, &mut a32[..count], bps, &mut r32_buf)?;
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], 4, &mut r32_buf)?;
                            for ((dst, &mc), &sc) in blk_out.chunks_exact_mut(6).zip(&a32[..count]).zip(&b32[..count]) {
                                let s = sc as i64;
                                let m2 = (mc as i64) * 2 + (s & 1);
                                let lv = (m2 + s) >> 1;
                                let rv = (m2 - s) >> 1;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                        CH_LEFT_SIDE => {
                            decode_pfor_chan_i32(bs, &mut bp, &mut a32[..count], bps, &mut r32_buf)?;
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], 4, &mut r32_buf)?;
                            for ((dst, &lc), &sc) in blk_out.chunks_exact_mut(6).zip(&a32[..count]).zip(&b32[..count]) {
                                let lv = lc as i64;
                                let rv = lv - sc as i64;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                        CH_RIGHT_SIDE => {
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], 4, &mut r32_buf)?;
                            decode_pfor_chan_i32(bs, &mut bp, &mut a32[..count], bps, &mut r32_buf)?;
                            for ((dst, &rc), &sc) in blk_out.chunks_exact_mut(6).zip(&a32[..count]).zip(&b32[..count]) {
                                let rv = rc as i64;
                                let lv = rv + sc as i64;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                        _ => {
                            decode_pfor_chan_i32(bs, &mut bp, &mut a32[..count], bps, &mut r32_buf)?;
                            decode_pfor_chan_i32(bs, &mut bp, &mut b32[..count], bps, &mut r32_buf)?;
                            for ((dst, &lc), &rc) in blk_out.chunks_exact_mut(6).zip(&a32[..count]).zip(&b32[..count]) {
                                let lv = lc as i64;
                                let rv = rc as i64;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                    }
                    if bad != 0 {
                        return Err("v3 i24 sample out of range".to_string());
                    }
                }
            }
            frame_off += count;
        }
        if bp != bs.len() {
            return Err("trailing v3 fast audio bytes".to_string());
        }
        return Ok(out);
    }

    if ver == VER_V2_FAST {
        let mut bp = 0usize;
        let mut c0 = [0i32; BLOCK_FRAMES];
        let mut c1 = [0i32; BLOCK_FRAMES];
        let mut frame_off = 0usize;
        while frame_off < frames {
            let count = (frames - frame_off).min(BLOCK_FRAMES);
            let base = hdr_len + frame_off * frame_bytes;
            if count < 64 {
                let raw = take_slice(bs, &mut bp, count * frame_bytes)?;
                out[base..base + count * frame_bytes].copy_from_slice(raw);
                frame_off += count;
                continue;
            }
            if ch == 1 {
                decode_fast_chan(bs, &mut bp, &mut c0[..count], bps, raw_bits)?;
                if fmt == PCM_I16_LE {
                    for (dst, &v) in out[base..base + count * 2].chunks_exact_mut(2).zip(&c0[..count]) {
                        write_i32_sample(v, fmt, dst)?;
                    }
                } else {
                    for (dst, &v) in out[base..base + count * 3].chunks_exact_mut(3).zip(&c0[..count]) {
                        write_i32_sample(v, fmt, dst)?;
                    }
                }
            } else {
                let mode = *bs.get(bp).ok_or_else(|| "fast audio mode trunc".to_string())?;
                bp += 1;
                if mode > CH_RIGHT_SIDE {
                    return Err("invalid fast stereo mode".to_string());
                }
                match mode {
                    CH_MID_SIDE => {
                        decode_fast_chan(bs, &mut bp, &mut c0[..count], bps, raw_bits)?;
                        decode_fast_chan(bs, &mut bp, &mut c1[..count], 4, raw_bits + 1)?;
                    }
                    CH_LEFT_SIDE => {
                        decode_fast_chan(bs, &mut bp, &mut c0[..count], bps, raw_bits)?;
                        decode_fast_chan(bs, &mut bp, &mut c1[..count], 4, raw_bits + 1)?;
                    }
                    CH_RIGHT_SIDE => {
                        decode_fast_chan(bs, &mut bp, &mut c1[..count], 4, raw_bits + 1)?;
                        decode_fast_chan(bs, &mut bp, &mut c0[..count], bps, raw_bits)?;
                    }
                    _ => {
                        decode_fast_chan(bs, &mut bp, &mut c0[..count], bps, raw_bits)?;
                        decode_fast_chan(bs, &mut bp, &mut c1[..count], bps, raw_bits)?;
                    }
                }
                let blk_out = &mut out[base..base + count * frame_bytes];
                let mut bad = 0u64;
                if fmt == PCM_I16_LE {
                    match mode {
                        CH_MID_SIDE => {
                            let mut chunks = blk_out.chunks_exact_mut(8);
                            let mut i = 0usize;
                            for dst in &mut chunks {
                                let s0 = c1[i] as i64;
                                let m2_0 = (c0[i] as i64) * 2 + (s0 & 1);
                                let lv0 = (m2_0 + s0) >> 1;
                                let rv0 = (m2_0 - s0) >> 1;
                                let s1 = c1[i + 1] as i64;
                                let m2_1 = (c0[i + 1] as i64) * 2 + (s1 & 1);
                                let lv1 = (m2_1 + s1) >> 1;
                                let rv1 = (m2_1 - s1) >> 1;
                                bad |= ((lv0 + 32768) | (rv0 + 32768) | (lv1 + 32768) | (rv1 + 32768)) as u64 >> 16;
                                let p = ((lv0 as u16) as u64)
                                    | (((rv0 as u16) as u64) << 16)
                                    | (((lv1 as u16) as u64) << 32)
                                    | (((rv1 as u16) as u64) << 48);
                                dst.copy_from_slice(&p.to_le_bytes());
                                i += 2;
                            }
                            for (dst, (&mc, &sc)) in chunks
                                .into_remainder()
                                .chunks_exact_mut(4)
                                .zip(c0[i..count].iter().zip(&c1[i..count]))
                            {
                                let s = sc as i64;
                                let m2 = (mc as i64) * 2 + (s & 1);
                                let lv = (m2 + s) >> 1;
                                let rv = (m2 - s) >> 1;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                let p = ((lv as u16) as u32) | (((rv as u16) as u32) << 16);
                                dst.copy_from_slice(&p.to_le_bytes());
                            }
                        }
                        CH_LEFT_SIDE => {
                            for ((dst, &lc), &sc) in blk_out.chunks_exact_mut(4).zip(&c0[..count]).zip(&c1[..count]) {
                                let lv = lc as i64;
                                let rv = lv - sc as i64;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                let p = ((lv as u16) as u32) | (((rv as u16) as u32) << 16);
                                dst.copy_from_slice(&p.to_le_bytes());
                            }
                        }
                        CH_RIGHT_SIDE => {
                            for ((dst, &rc), &sc) in blk_out.chunks_exact_mut(4).zip(&c0[..count]).zip(&c1[..count]) {
                                let rv = rc as i64;
                                let lv = rv + sc as i64;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                let p = ((lv as u16) as u32) | (((rv as u16) as u32) << 16);
                                dst.copy_from_slice(&p.to_le_bytes());
                            }
                        }
                        _ => {
                            for ((dst, &lc), &rc) in blk_out.chunks_exact_mut(4).zip(&c0[..count]).zip(&c1[..count]) {
                                let lv = lc as i64;
                                let rv = rc as i64;
                                bad |= ((lv + 32768) | (rv + 32768)) as u64 >> 16;
                                let p = ((lv as u16) as u32) | (((rv as u16) as u32) << 16);
                                dst.copy_from_slice(&p.to_le_bytes());
                            }
                        }
                    }
                    if bad != 0 {
                        return Err("fast i16 sample out of range".to_string());
                    }
                } else {
                    match mode {
                        CH_MID_SIDE => {
                            for ((dst, &mc), &sc) in blk_out.chunks_exact_mut(6).zip(&c0[..count]).zip(&c1[..count]) {
                                let s = sc as i64;
                                let m2 = (mc as i64) * 2 + (s & 1);
                                let lv = (m2 + s) >> 1;
                                let rv = (m2 - s) >> 1;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                        CH_LEFT_SIDE => {
                            for ((dst, &lc), &sc) in blk_out.chunks_exact_mut(6).zip(&c0[..count]).zip(&c1[..count]) {
                                let lv = lc as i64;
                                let rv = lv - sc as i64;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                        CH_RIGHT_SIDE => {
                            for ((dst, &rc), &sc) in blk_out.chunks_exact_mut(6).zip(&c0[..count]).zip(&c1[..count]) {
                                let rv = rc as i64;
                                let lv = rv + sc as i64;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                        _ => {
                            for ((dst, &lc), &rc) in blk_out.chunks_exact_mut(6).zip(&c0[..count]).zip(&c1[..count]) {
                                let lv = lc as i64;
                                let rv = rc as i64;
                                bad |= ((lv + (1 << 23)) | (rv + (1 << 23))) as u64 >> 24;
                                let lb = (lv as i32).to_le_bytes();
                                let rb = (rv as i32).to_le_bytes();
                                dst[0] = lb[0]; dst[1] = lb[1]; dst[2] = lb[2];
                                dst[3] = rb[0]; dst[4] = rb[1]; dst[5] = rb[2];
                            }
                        }
                    }
                    if bad != 0 {
                        return Err("fast i24 sample out of range".to_string());
                    }
                }
            }
            frame_off += count;
        }
        if bp != bs.len() {
            return Err("trailing fast audio bytes".to_string());
        }
        return Ok(out);
    }

    let allow_lpc = ver == VER_V2_LPC;
    let mut br = BitReader::new(bs);
    let mut frame_off = 0usize;
    while frame_off < frames {
        let count = (frames - frame_off).min(BLOCK_FRAMES);
        let decoded: Vec<Vec<i64>> = if ch == 2 {
            let mode = if allow_lpc {
                br.read_bits(2)? as u8
            } else {
                br.read_bits(1)? as u8
            };
            match mode {
                CH_MID_SIDE => {
                    let mid = decode_subframe(&mut br, count, raw_bits, allow_lpc)?;
                    let side = decode_subframe(&mut br, count, raw_bits + 1, allow_lpc)?;
                    let mut left = Vec::with_capacity(count);
                    let mut right = Vec::with_capacity(count);
                    for i in 0..count {
                        let s = side[i];
                        let m2 = mid[i]
                            .checked_mul(2)
                            .and_then(|v| v.checked_add(s & 1))
                            .ok_or_else(|| "midside overflow".to_string())?;
                        left.push(
                            m2.checked_add(s)
                                .ok_or_else(|| "midside L overflow".to_string())?
                                >> 1,
                        );
                        right.push(
                            m2.checked_sub(s)
                                .ok_or_else(|| "midside R overflow".to_string())?
                                >> 1,
                        );
                    }
                    vec![left, right]
                }
                CH_LEFT_SIDE => {
                    let left = decode_subframe(&mut br, count, raw_bits, allow_lpc)?;
                    let side = decode_subframe(&mut br, count, raw_bits + 1, allow_lpc)?;
                    let mut right = Vec::with_capacity(count);
                    for i in 0..count {
                        right.push(
                            left[i]
                                .checked_sub(side[i])
                                .ok_or_else(|| "leftside overflow".to_string())?,
                        );
                    }
                    vec![left, right]
                }
                CH_RIGHT_SIDE => {
                    let side = decode_subframe(&mut br, count, raw_bits + 1, allow_lpc)?;
                    let right = decode_subframe(&mut br, count, raw_bits, allow_lpc)?;
                    let mut left = Vec::with_capacity(count);
                    for i in 0..count {
                        left.push(
                            right[i]
                                .checked_add(side[i])
                                .ok_or_else(|| "rightside overflow".to_string())?,
                        );
                    }
                    vec![left, right]
                }
                _ => vec![
                    decode_subframe(&mut br, count, raw_bits, allow_lpc)?,
                    decode_subframe(&mut br, count, raw_bits, allow_lpc)?,
                ],
            }
        } else {
            let mut v = Vec::with_capacity(ch);
            for _ in 0..ch {
                v.push(decode_subframe(&mut br, count, raw_bits, allow_lpc)?);
            }
            v
        };

        let base = hdr_len + frame_off * frame_bytes;
        for f in 0..count {
            let fb = base + f * frame_bytes;
            for (c, chan) in decoded.iter().enumerate() {
                encode_sample(chan[f], fmt, &mut out[fb + c * bps..fb + (c + 1) * bps])?;
            }
        }
        frame_off += count;
    }

    Ok(out)
}
