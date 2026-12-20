//! Lossless PCM audio codec for PZS v7 (WAV/RIFF, AIFF/FORM, Sun/NeXT .au).
//! Preserves all headers, extra chunks, and trailers verbatim. Uses reversible Mid/Side lifting,
//! wasted-LSB shifting, per-block fixed 0..4 polynomial prediction, and partitioned Golomb-Rice.
#![forbid(unsafe_code)]

const BLOCK_FRAMES: usize = 4096;
const MAX_CHANNELS: usize = 8;
const MAX_HEADER_OR_TRAILER: usize = 16 << 20;

const SUB_RAW: u8 = 0;
const SUB_CONST: u8 = 1;
const SUB_FIXED: u8 = 2;

const CH_INDEP: u8 = 0;
const CH_MID_SIDE: u8 = 1;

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
            Self::wav(data)
        } else if &data[0..4] == b"FORM" && &data[8..12] == b"AIFF" {
            Self::aiff(data)
        } else if &data[0..4] == b".snd" {
            Self::au(data)
        } else {
            None
        }
    }

    fn wav(data: &[u8]) -> Option<Self> {
        let mut pos = 12usize;
        let mut fmt_info: Option<(usize, u8)> = None;
        let mut data_span: Option<(usize, usize)> = None;
        let mut chunks = 0usize;
        while pos + 8 <= data.len() && chunks < 1024 {
            chunks += 1;
            let id = &data[pos..pos + 4];
            let sz = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body_start = pos + 8;
            let body_end = body_start.checked_add(sz)?;
            if body_end > data.len() {
                return None;
            }
            if id == b"fmt " && sz >= 16 {
                let tag = u16::from_le_bytes([data[body_start], data[body_start + 1]]);
                let ch = u16::from_le_bytes([data[body_start + 2], data[body_start + 3]]) as usize;
                let block_align =
                    u16::from_le_bytes([data[body_start + 12], data[body_start + 13]]) as usize;
                let bps = u16::from_le_bytes([data[body_start + 14], data[body_start + 15]]);
                let is_pcm = tag == 1
                    || (tag == 0xFFFE
                        && sz >= 40
                        && data[body_start + 24..body_start + 40] == KSDATAFORMAT_SUBTYPE_PCM);
                if !is_pcm || ch == 0 || ch > MAX_CHANNELS {
                    return None;
                }
                let fmt = match bps {
                    8 => PCM_U8,
                    16 => PCM_I16_LE,
                    24 => PCM_I24_LE,
                    32 => PCM_I32_LE,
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
        if q < 16 {
            let rem = if k == 0 { 0 } else { z & ((1u64 << k) - 1) };
            self.write_bits(1u64, (q + 1) as u32);
            if k > 0 {
                self.write_bits(rem, k);
            }
        } else {
            // Escape: 16 zero bits + 6-bit bitlen (0..=63) + exact value bits (Wait: if val==0 impossible since q>=16).
            let blen = (64 - z.leading_zeros()).max(1);
            self.write_bits(0, 16);
            self.write_bits(blen as u64, 7);
            self.write_bits(z, blen);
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
}

// ---------- fixed polynomial prediction & channel encoding ----------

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

fn encode_subframe(bw: &mut BitWriter, samples: &[i64], raw_bits: u32) {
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

    // Single-pass order 0..=4 evaluation via finite differences (no 5x re-scans!).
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
    // Test single partition (po=0) vs 8 partitions (po=3) when large enough — 2 fast checks.
    let po_cands: &[usize] = if res.len() >= 512 { &[0, 3] } else { &[0] };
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

    let fixed_overhead = 2 + 5 + 3 + (best_order as u64) * (eff_bits as u64) + 3 + best_bits;
    let raw_total = 2 + (n as u64) * (raw_bits as u64);
    if fixed_overhead >= raw_total {
        bw.write_bits(SUB_RAW as u64, 2);
        for &s in samples {
            bw.write_signed_fixed(s, raw_bits);
        }
        return;
    }

    bw.write_bits(SUB_FIXED as u64, 2);
    bw.write_bits(wasted as u64, 5);
    bw.write_bits(best_order as u64, 3);
    for &s in &data[..best_order] {
        bw.write_signed_fixed(s, eff_bits);
    }
    bw.write_bits(best_po as u64, 3);
    let parts = 1usize << best_po;
    let base_sz = res.len() / parts;
    let rem = res.len() % parts;
    let mut off = 0usize;
    for (p, &k) in best_ks.iter().enumerate() {
        let len = base_sz + usize::from(p < rem);
        bw.write_bits(k as u64, 5);
        for &z in &res[off..off + len] {
            bw.write_rice(z, k);
        }
        off += len;
    }
}

fn decode_subframe(br: &mut BitReader<'_>, n: usize, raw_bits: u32) -> Result<Vec<i64>, String> {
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
                            let v = p1.wrapping_mul(2).wrapping_sub(p2).wrapping_add(unzig64(br.read_rice(k)?));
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
        _ => Err("bad audio subframe tag".to_string()),
    }
}

// ---------- public API ----------

pub fn probe(input: &[u8]) -> bool {
    let Some(l) = AudioLayout::parse(input) else {
        return false;
    };
    l.frames >= 16
}

pub fn compress(input: &[u8], _level: u8) -> Option<Vec<u8>> {
    let l = AudioLayout::parse(input)?;
    if l.frames < 16 {
        return None;
    }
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
            let mut indep_cost = 0u128;
            let mut ms_cost = 0u128;
            for i in 0..count {
                let lv = ch_bufs[0][i];
                let rv = ch_bufs[1][i];
                let s = lv - rv;
                let m = (lv + rv) >> 1;
                mid_buf.push(m);
                side_buf.push(s);
                if i > 0 {
                    indep_cost += (lv - ch_bufs[0][i - 1]).unsigned_abs() as u128
                        + (rv - ch_bufs[1][i - 1]).unsigned_abs() as u128;
                    ms_cost += (m - mid_buf[i - 1]).unsigned_abs() as u128
                        + (s - side_buf[i - 1]).unsigned_abs() as u128;
                }
            }
            if ms_cost < indep_cost {
                bw.write_bits(CH_MID_SIDE as u64, 1);
                // Side can span (raw_bits + 1) signed bits (exact lossless lifting!).
                encode_subframe(&mut bw, &mid_buf, raw_bits);
                encode_subframe(&mut bw, &side_buf, raw_bits + 1);
            } else {
                bw.write_bits(CH_INDEP as u64, 1);
                encode_subframe(&mut bw, &ch_bufs[0], raw_bits);
                encode_subframe(&mut bw, &ch_bufs[1], raw_bits);
            }
        } else {
            for buf in &ch_bufs {
                encode_subframe(&mut bw, buf, raw_bits);
            }
        }
        frame_off += count;
    }

    let bs = bw.finish();
    let mut out = Vec::with_capacity(bs.len() + l.data_start + trailer.len() + 32);
    out.push(l.fmt);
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

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if payload.len() < 4 {
        return Err("audio payload too short".to_string());
    }
    let mut pos = 0usize;
    let fmt = payload[pos];
    pos += 1;
    let ch = payload[pos] as usize;
    pos += 1;
    if fmt > PCM_I32_BE || ch == 0 || ch > MAX_CHANNELS {
        return Err("invalid audio format".to_string());
    }
    let bps = sample_width(fmt);
    let raw_bits = (bps * 8) as u32;
    let frames = read_len(payload, &mut pos)?;
    let hdr_len = read_len(payload, &mut pos)?;
    if hdr_len > MAX_HEADER_OR_TRAILER {
        return Err("audio header bounds".to_string());
    }
    let hdr = take_slice(payload, &mut pos, hdr_len)?;
    let trailer_len = read_len(payload, &mut pos)?;
    if trailer_len > MAX_HEADER_OR_TRAILER {
        return Err("audio trailer bounds".to_string());
    }
    let trailer = take_slice(payload, &mut pos, trailer_len)?;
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

    let mut br = BitReader::new(bs);
    let mut frame_off = 0usize;
    while frame_off < frames {
        let count = (frames - frame_off).min(BLOCK_FRAMES);
        let decoded: Vec<Vec<i64>> = if ch == 2 {
            let mode = br.read_bits(1)? as u8;
            if mode == CH_MID_SIDE {
                let mid = decode_subframe(&mut br, count, raw_bits)?;
                let side = decode_subframe(&mut br, count, raw_bits + 1)?;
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
            } else {
                vec![
                    decode_subframe(&mut br, count, raw_bits)?,
                    decode_subframe(&mut br, count, raw_bits)?,
                ]
            }
        } else {
            let mut v = Vec::with_capacity(ch);
            for _ in 0..ch {
                v.push(decode_subframe(&mut br, count, raw_bits)?);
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
