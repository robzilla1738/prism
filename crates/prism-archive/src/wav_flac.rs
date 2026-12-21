#![forbid(unsafe_code)]

//! Hardened FLAC-style frame-adaptive PCM WAV codec (Fixed 0..=4 + Levinson-Durbin LPC 1..=6 +
//! Rice coding `k=0..=14`, verbatim RIFF header/tail preservation).
//! Pure safe Rust, zero external crates, zero panics on hostile inputs (`orig_len` + `CRC32` verified by `PZX1`).

use prism_isa::IsaError;

use crate::limits::MAX_CLUSTER_UNCOMP_BYTES;

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn write(&mut self, val: u64, n: u32) {
        self.acc = (self.acc << n) | (val & ((1u64 << n) - 1));
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.buf.push((self.acc >> self.nbits) as u8);
        }
    }

    #[inline]
    fn write_rice(&mut self, u: u32, k: u32) {
        let q = u >> k;
        let mut rem = q;
        while rem > 32 {
            self.write(0, 32);
            rem -= 32;
        }
        self.write(1, rem + 1);
        if k > 0 {
            self.write((u & ((1u32 << k) - 1)) as u64, k);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.acc << (8 - self.nbits)) as u8);
        }
        self.buf
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            acc: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.nbits <= 56 && self.pos < self.buf.len() {
            self.acc = (self.acc << 8) | self.buf[self.pos] as u64;
            self.pos += 1;
            self.nbits += 8;
        }
    }

    #[inline]
    fn read(&mut self, n: u32) -> Result<u64, IsaError> {
        if n == 0 {
            return Ok(0);
        }
        if self.nbits < n {
            self.refill();
        }
        if self.nbits < n {
            return Err(IsaError::UnexpectedEof);
        }
        self.nbits -= n;
        Ok((self.acc >> self.nbits) & ((1u64 << n) - 1))
    }

    #[inline]
    fn read_rice(&mut self, k: u32) -> Result<u32, IsaError> {
        let mut q = 0u32;
        loop {
            if self.nbits == 0 {
                self.refill();
                if self.nbits == 0 {
                    return Err(IsaError::UnexpectedEof);
                }
            }
            if self.read(1)? == 1 {
                break;
            }
            q = q.checked_add(1).ok_or(IsaError::CorruptStream("FLC4 rice quotient overflow"))?;
            if q > 1 << 20 {
                return Err(IsaError::CorruptStream("FLC4 rice quotient too large"));
            }
        }
        let r = if k > 0 { self.read(k)? as u32 } else { 0 };
        q.checked_shl(k)
            .map(|hi| hi | r)
            .ok_or(IsaError::CorruptStream("FLC4 rice shift overflow"))
    }
}

#[inline]
fn zz_enc(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}

#[inline]
fn zz_dec(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

fn rice_cost(res: &[i32]) -> (u32, u64) {
    let mut best_k = 0u32;
    let mut best_b = u64::MAX;
    for k in 0..=14u32 {
        let mut b = 4u64;
        for &r in res {
            let u = zz_enc(r);
            b = b.saturating_add((u >> k) as u64 + 1 + k as u64);
            if b >= best_b {
                break;
            }
        }
        if b < best_b {
            best_b = b;
            best_k = k;
        }
    }
    (best_k, best_b)
}

fn fixed_pred(prev: &[i16], idx: usize, ord: usize) -> i32 {
    let s = |o: usize| prev[idx - o] as i32;
    match ord {
        0 => 0,
        1 => s(1),
        2 => 2 * s(1) - s(2),
        3 => 3 * s(1) - 3 * s(2) + s(3),
        4 => 4 * s(1) - 6 * s(2) + 4 * s(3) - s(4),
        _ => 0,
    }
}

fn fit_lpc(blk: &[i16], ord: usize) -> Option<(Vec<i16>, u8)> {
    if blk.len() <= ord + 4 {
        return None;
    }
    let mut r = vec![0.0f64; ord + 1];
    for lag in 0..=ord {
        let mut acc = 0.0f64;
        for i in lag..blk.len() {
            acc += blk[i] as f64 * blk[i - lag] as f64;
        }
        r[lag] = acc;
    }
    if r[0] <= 1e-6 {
        return None;
    }
    r[0] *= 1.0001;
    let mut a = vec![0.0f64; ord + 1];
    let mut e = r[0];
    for m in 1..=ord {
        let mut acc = r[m];
        for j in 1..m {
            acc -= a[j] * r[m - j];
        }
        let k = acc / e;
        if k.abs() >= 0.9999 {
            break;
        }
        let mut an = a.clone();
        an[m] = k;
        for j in 1..m {
            an[j] = a[j] - k * a[m - j];
        }
        a = an;
        e *= 1.0 - k * k;
        if e <= 1e-6 {
            break;
        }
    }
    let max_a = a[1..=ord].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if max_a < 1e-6 {
        return Some((vec![0i16; ord], 10));
    }
    let mut shift = 11u8;
    while shift > 6 && max_a * ((1u32 << shift) as f64) > 2046.0 {
        shift -= 1;
    }
    let sc = (1u32 << shift) as f64;
    let q: Vec<i16> = (1..=ord)
        .map(|j| (a[j] * sc).round().clamp(-2047.0, 2047.0) as i16)
        .collect();
    Some((q, shift))
}

fn find_wav_data(raw: &[u8]) -> Option<(usize, usize, usize)> {
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return None;
    }
    let mut p = 12usize;
    let mut ch = 0usize;
    let mut fmt_ok = false;
    while p.checked_add(8).is_some_and(|e| e <= raw.len()) {
        let id = &raw[p..p + 4];
        let sz = u32::from_le_bytes([raw[p + 4], raw[p + 5], raw[p + 6], raw[p + 7]]) as usize;
        p += 8;
        if id == b"fmt " && p.checked_add(16).is_some_and(|e| e <= raw.len()) && sz >= 16 {
            let fmt = u16::from_le_bytes([raw[p], raw[p + 1]]);
            ch = u16::from_le_bytes([raw[p + 2], raw[p + 3]]) as usize;
            let bps = u16::from_le_bytes([raw[p + 14], raw[p + 15]]) as usize;
            fmt_ok = fmt == 1 && (ch == 1 || ch == 2) && bps == 16;
        } else if id == b"data" && fmt_ok {
            let dlen = sz.min(raw.len().saturating_sub(p));
            let aligned = dlen - (dlen % (2 * ch));
            if aligned == 0 {
                return None;
            }
            return Some((p, aligned, ch));
        }
        p = p.checked_add(sz)?.checked_add(sz & 1)?;
    }
    None
}

fn encode_channel(samples: &[i16], bs: usize, bw: &mut BitWriter) {
    let n = samples.len();
    let mut pos = 0usize;
    while pos < n {
        let end = (pos + bs).min(n);
        let blk = &samples[pos..end];
        let blen = blk.len();
        let mut best_bits = u64::MAX;
        let mut best_kind = 0u8;
        let mut best_ord = 0usize;
        let mut best_k = 0u32;
        let mut best_q: Vec<i16> = Vec::new();
        let mut best_sh = 10u8;
        let mut best_res: Vec<i32> = Vec::new();

        for ord in 0..=4usize {
            if ord >= blen {
                break;
            }
            let mut res = Vec::with_capacity(blen - ord);
            for i in ord..blen {
                res.push(blk[i] as i32 - fixed_pred(blk, i, ord));
            }
            let (k, rb) = rice_cost(&res);
            let tot = 1 + 3 + (ord as u64) * 16 + rb;
            if tot < best_bits {
                best_bits = tot;
                best_kind = 0;
                best_ord = ord;
                best_k = k;
                best_q.clear();
                best_sh = 0;
                best_res = res;
            }
        }
        for ord in 1..=6usize {
            if ord + 4 >= blen {
                break;
            }
            if let Some((q, sh)) = fit_lpc(blk, ord) {
                let mut res = Vec::with_capacity(blen - ord);
                for i in ord..blen {
                    let mut p = 0i64;
                    for j in 0..ord {
                        p += q[j] as i64 * blk[i - 1 - j] as i64;
                    }
                    res.push(blk[i] as i32 - (p >> sh) as i32);
                }
                let (k, rb) = rice_cost(&res);
                let tot = 1 + 3 + 3 + (ord as u64) * 12 + (ord as u64) * 16 + rb;
                if tot < best_bits {
                    best_bits = tot;
                    best_kind = 1;
                    best_ord = ord;
                    best_k = k;
                    best_q = q;
                    best_sh = sh;
                    best_res = res;
                }
            }
        }
        bw.write(best_kind as u64, 1);
        if best_kind == 0 {
            bw.write(best_ord as u64, 3);
        } else {
            bw.write((best_ord - 1) as u64, 3);
            bw.write((best_sh - 6) as u64, 3);
            for &qv in &best_q {
                bw.write((qv as i32 & 0xFFF) as u64, 12);
            }
        }
        for &s in &blk[..best_ord] {
            bw.write((s as u16) as u64, 16);
        }
        bw.write(best_k as u64, 4);
        for r in best_res {
            bw.write_rice(zz_enc(r), best_k);
        }
        pos = end;
    }
}

fn decode_channel(nsamp: usize, bs: usize, br: &mut BitReader<'_>) -> Result<Vec<i16>, IsaError> {
    let mut out = Vec::with_capacity(nsamp);
    while out.len() < nsamp {
        let blen = bs.min(nsamp - out.len());
        let kind = br.read(1)? as u8;
        let (ord, sh, q) = if kind == 0 {
            let o = br.read(3)? as usize;
            if o > 4 || o > blen {
                return Err(IsaError::CorruptStream("FLC4 invalid fixed order"));
            }
            (o, 0u8, Vec::new())
        } else {
            let o = br.read(3)? as usize + 1;
            let s = br.read(3)? as u8 + 6;
            if o > 6 || o > blen || s > 11 {
                return Err(IsaError::CorruptStream("FLC4 invalid LPC params"));
            }
            let mut qs = Vec::with_capacity(o);
            for _ in 0..o {
                let raw = br.read(12)? as i32;
                let sg = if raw & 0x800 != 0 { raw - 4096 } else { raw };
                qs.push(sg as i16);
            }
            (o, s, qs)
        };
        let mut blk = vec![0i16; blen];
        for slot in &mut blk[..ord] {
            *slot = br.read(16)? as u16 as i16;
        }
        let k = br.read(4)? as u32;
        if k > 14 {
            return Err(IsaError::CorruptStream("FLC4 invalid rice parameter"));
        }
        for i in ord..blen {
            let r = zz_dec(br.read_rice(k)?);
            let p = if kind == 0 {
                fixed_pred(&blk, i, ord)
            } else {
                let mut acc = 0i64;
                for j in 0..ord {
                    acc += q[j] as i64 * blk[i - 1 - j] as i64;
                }
                (acc >> sh) as i32
            };
            blk[i] = p.wrapping_add(r) as i16;
        }
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

/// Encode a 16-bit mono/stereo PCM WAV payload into `FLC4` format (bs=512).
/// Returns `None` if input is not a valid 16-bit PCM WAV or if encoded bytes don't shrink.
pub fn encode_wav_flac_payload(raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() > MAX_CLUSTER_UNCOMP_BYTES as usize {
        return None;
    }
    let (doff, dlen, ch) = find_wav_data(raw)?;
    let tail = &raw[doff + dlen..];
    let nframes = dlen / (2 * ch);
    let bs = 512usize;
    let mut chans: Vec<Vec<i16>> = vec![Vec::with_capacity(nframes); ch];
    for i in 0..nframes {
        for (c, ch_vec) in chans.iter_mut().enumerate() {
            let off = doff + (i * ch + c) * 2;
            ch_vec.push(i16::from_le_bytes([raw[off], raw[off + 1]]));
        }
    }
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(b"FLC4");
    out.extend_from_slice(&(doff as u32).to_le_bytes());
    out.extend_from_slice(&(dlen as u32).to_le_bytes());
    out.extend_from_slice(&(tail.len() as u32).to_le_bytes());
    out.push(ch as u8);
    out.extend_from_slice(&(bs as u16).to_le_bytes());
    out.extend_from_slice(&raw[..doff]);
    out.extend_from_slice(tail);
    let mut bw = BitWriter::new();
    for ch_vec in &chans {
        encode_channel(ch_vec, bs, &mut bw);
    }
    out.extend_from_slice(&bw.finish());
    if out.len() < raw.len() {
        Some(out)
    } else {
        None
    }
}

/// Hardened decoder for `FLC4` payloads wrapped inside `PZX1(XFORM_WAV_FLAC)`.
pub fn decode_wav_flac_payload(arch: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    if arch.len() < 19 || &arch[..4] != b"FLC4" {
        return Err(IsaError::CorruptStream("invalid FLC4 header"));
    }
    let rd = |o: usize| u32::from_le_bytes([arch[o], arch[o + 1], arch[o + 2], arch[o + 3]]) as usize;
    let doff = rd(4);
    let dlen = rd(8);
    let tlen = rd(12);
    let ch = arch[16] as usize;
    let bs = u16::from_le_bytes([arch[17], arch[18]]) as usize;
    if !(ch == 1 || ch == 2) || !(16..=8192).contains(&bs) || dlen % (2 * ch) != 0 {
        return Err(IsaError::CorruptStream("FLC4 bad geometry"));
    }
    let total = doff
        .checked_add(dlen)
        .and_then(|v| v.checked_add(tlen))
        .ok_or(IsaError::CorruptStream("FLC4 size overflow"))?;
    if total != expected_len || (total as u64) > MAX_CLUSTER_UNCOMP_BYTES {
        return Err(IsaError::CorruptStream("FLC4 orig_len mismatch"));
    }
    let hdr_end = 19usize.checked_add(doff).ok_or(IsaError::UnexpectedEof)?;
    let tail_end = hdr_end.checked_add(tlen).ok_or(IsaError::UnexpectedEof)?;
    if tail_end > arch.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let hdr = &arch[19..hdr_end];
    let tail = &arch[hdr_end..tail_end];
    let bits = &arch[tail_end..];
    let nframes = dlen / (2 * ch);
    let mut br = BitReader::new(bits);
    let mut chans = Vec::with_capacity(ch);
    for _ in 0..ch {
        chans.push(decode_channel(nframes, bs, &mut br)?);
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(hdr);
    for i in 0..nframes {
        for ch_vec in &chans {
            out.extend_from_slice(&ch_vec[i].to_le_bytes());
        }
    }
    out.extend_from_slice(tail);
    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("FLC4 final length mismatch"));
    }
    Ok(out)
}
