#![forbid(unsafe_code)]
//! Standalone safe-Rust frame-adaptive FLAC-style predictor (Fixed 0..4 + LPC 1..4)
//! + Rice coding (`k=0..14`) for 16-bit mono/stereo PCM WAV (verbatim header copy).
//! Zero external crates, exact bit-for-bit round-trip.

use std::env;
use std::fs;
use std::time::Instant;

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}
impl BitWriter {
    fn new() -> Self { Self { buf: Vec::new(), acc: 0, nbits: 0 } }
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
        // Emit q zeros + 1 one (chunked for large q)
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
    fn new(buf: &'a [u8]) -> Self { Self { buf, pos: 0, acc: 0, nbits: 0 } }
    #[inline]
    fn refill(&mut self) {
        while self.nbits <= 56 && self.pos < self.buf.len() {
            self.acc = (self.acc << 8) | self.buf[self.pos] as u64;
            self.pos += 1;
            self.nbits += 8;
        }
    }
    #[inline]
    fn read(&mut self, n: u32) -> u64 {
        if self.nbits < n { self.refill(); }
        self.nbits -= n;
        (self.acc >> self.nbits) & ((1u64 << n) - 1)
    }
    #[inline]
    fn read_rice(&mut self, k: u32) -> u32 {
        let mut q = 0u32;
        loop {
            if self.nbits == 0 { self.refill(); }
            if self.read(1) == 1 { break; }
            q += 1;
        }
        let r = if k > 0 { self.read(k) as u32 } else { 0 };
        (q << k) | r
    }
}

#[inline] fn zz_enc(x: i32) -> u32 { ((x << 1) ^ (x >> 31)) as u32 }
#[inline] fn zz_dec(u: u32) -> i32 { ((u >> 1) as i32) ^ -((u & 1) as i32) }

fn rice_cost(res: &[i32]) -> (u32, u64) {
    let mut best_k = 0u32;
    let mut best_b = u64::MAX;
    for k in 0..=14u32 {
        let mut b = 4u64;
        for &r in res {
            let u = zz_enc(r);
            b += (u >> k) as u64 + 1 + k as u64;
            if b >= best_b { break; }
        }
        if b < best_b { best_b = b; best_k = k; }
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

/// Levinson-Durbin LPC order `ord` (1..=8), returning quantized 12-bit coeffs & shift=10 (Q10).
fn fit_lpc(blk: &[i16], ord: usize) -> Option<(Vec<i16>, u8)> {
    if blk.len() <= ord + 4 { return None; }
    let mut r = vec![0.0f64; ord + 1];
    for lag in 0..=ord {
        let mut acc = 0.0f64;
        for i in lag..blk.len() {
            acc += blk[i] as f64 * blk[i - lag] as f64;
        }
        r[lag] = acc;
    }
    if r[0] <= 1e-6 { return None; }
    // Tiny ridge for numerical stability on tonal/near-periodic frames
    r[0] *= 1.0001;
    let mut a = vec![0.0f64; ord + 1];
    let mut e = r[0];
    for m in 1..=ord {
        let mut acc = r[m];
        for j in 1..m { acc -= a[j] * r[m - j]; }
        let k = acc / e;
        if k.abs() >= 0.9999 { break; }
        let mut an = a.clone();
        an[m] = k;
        for j in 1..m { an[j] = a[j] - k * a[m - j]; }
        a = an;
        e *= 1.0 - k * k;
        if e <= 1e-6 { break; }
    }
    let max_a = a[1..=ord].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if max_a < 1e-6 { return Some((vec![0i16; ord], 10)); }
    // Pick largest shift in 6..=11 so all coeffs fit in signed 12-bit [-2048, 2047]
    let mut shift = 11u8;
    while shift > 6 && max_a * ((1u32 << shift) as f64) > 2046.0 {
        shift -= 1;
    }
    let sc = (1u32 << shift) as f64;
    let q: Vec<i16> = (1..=ord).map(|j| (a[j] * sc).round().clamp(-2047.0, 2047.0) as i16).collect();
    Some((q, shift))
}

fn find_wav_data(raw: &[u8]) -> Option<(usize, usize, usize)> {
    // Returns (data_off, data_len, channels) for 16-bit PCM WAV
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" { return None; }
    let mut p = 12usize;
    let mut ch = 0usize;
    let mut bps = 0usize;
    let mut fmt_ok = false;
    while p + 8 <= raw.len() {
        let id = &raw[p..p + 4];
        let sz = u32::from_le_bytes(raw[p + 4..p + 8].try_into().unwrap()) as usize;
        p += 8;
        if id == b"fmt " && p + 16 <= raw.len() && sz >= 16 {
            let fmt = u16::from_le_bytes(raw[p..p + 2].try_into().unwrap());
            ch = u16::from_le_bytes(raw[p + 2..p + 4].try_into().unwrap()) as usize;
            bps = u16::from_le_bytes(raw[p + 14..p + 16].try_into().unwrap()) as usize;
            fmt_ok = fmt == 1 && (ch == 1 || ch == 2) && bps == 16;
        } else if id == b"data" && fmt_ok {
            let dlen = sz.min(raw.len() - p);
            return Some((p, dlen - (dlen % (2 * ch)), ch));
        }
        p += sz + (sz & 1);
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
        // Best candidate: mode_kind (0=fixed, 1=lpc), ord, k, coefs, shift, res
        let mut best_bits = u64::MAX;
        let mut best_kind = 0u8;
        let mut best_ord = 0usize;
        let mut best_k = 0u32;
        let mut best_q: Vec<i16> = Vec::new();
        let mut best_sh = 10u8;
        let mut best_res: Vec<i32> = Vec::new();

        // Try Fixed orders 0..=4 (header: 1b kind + 3b ord + 4b k = 8b)
        for ord in 0..=4usize {
            if ord >= blen { break; }
            let mut res = Vec::with_capacity(blen - ord);
            for i in ord..blen {
                res.push(blk[i] as i32 - fixed_pred(blk, i, ord));
            }
            let (k, rb) = rice_cost(&res);
            let tot = 1 + 3 + (ord as u64) * 16 + rb;
            if tot < best_bits {
                best_bits = tot; best_kind = 0; best_ord = ord; best_k = k; best_q.clear(); best_sh = 0; best_res = res;
            }
        }
        // Try LPC orders 1..=6 (header: 1b kind + 3b (ord-1) + 3b (sh-6) + ord*12b coefs + ord*16b warm + 4b k)
        for ord in 1..=6usize {
            if ord + 4 >= blen { break; }
            if let Some((q, sh)) = fit_lpc(blk, ord) {
                let mut res = Vec::with_capacity(blen - ord);
                for i in ord..blen {
                    let mut p = 0i64;
                    for j in 0..ord { p += q[j] as i64 * blk[i - 1 - j] as i64; }
                    res.push(blk[i] as i32 - (p >> sh) as i32);
                }
                let (k, rb) = rice_cost(&res);
                let tot = 1 + 3 + 3 + (ord as u64) * 12 + (ord as u64) * 16 + rb;
                if tot < best_bits {
                    best_bits = tot; best_kind = 1; best_ord = ord; best_k = k; best_q = q; best_sh = sh; best_res = res;
                }
            }
        }
        // Note: warm-up samples are encoded with fixed order 0 (16-bit raw); residual count = blen - best_ord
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
        for i in 0..best_ord {
            bw.write((blk[i] as u16) as u64, 16);
        }
        bw.write(best_k as u64, 4);
        for r in best_res {
            bw.write_rice(zz_enc(r), best_k);
        }
        pos = end;
    }
}

fn decode_channel(nsamp: usize, bs: usize, br: &mut BitReader) -> Vec<i16> {
    let mut out = Vec::with_capacity(nsamp);
    while out.len() < nsamp {
        let blen = bs.min(nsamp - out.len());
        let kind = br.read(1) as u8;
        let (ord, sh, q) = if kind == 0 {
            (br.read(3) as usize, 0u8, Vec::new())
        } else {
            let o = br.read(3) as usize + 1;
            let s = br.read(3) as u8 + 6;
            let mut qs = Vec::with_capacity(o);
            for _ in 0..o {
                let raw = br.read(12) as i32;
                let sg = if raw & 0x800 != 0 { raw - 4096 } else { raw };
                qs.push(sg as i16);
            }
            (o, s, qs)
        };
        let mut blk = vec![0i16; blen];
        for i in 0..ord { blk[i] = br.read(16) as u16 as i16; }
        let k = br.read(4) as u32;
        for i in ord..blen {
            let r = zz_dec(br.read_rice(k));
            let p = if kind == 0 {
                fixed_pred(&blk, i, ord)
            } else {
                let mut acc = 0i64;
                for j in 0..ord { acc += q[j] as i64 * blk[i - 1 - j] as i64; }
                (acc >> sh) as i32
            };
            blk[i] = (p + r) as i16;
        }
        out.extend_from_slice(&blk);
    }
    out
}

fn encode_wav(raw: &[u8], bs: usize) -> Vec<u8> {
    let (doff, dlen, ch) = find_wav_data(raw).expect("not 16-bit PCM WAV");
    let tail = &raw[doff + dlen..];
    let nframes = dlen / (2 * ch);
    let mut chans: Vec<Vec<i16>> = vec![Vec::with_capacity(nframes); ch];
    for i in 0..nframes {
        for c in 0..ch {
            let off = doff + (i * ch + c) * 2;
            chans[c].push(i16::from_le_bytes([raw[off], raw[off + 1]]));
        }
    }
    // Optional stereo mid-side decorrelation when ch==2 (keep simple: try L/R vs M/S)
    let mut out = Vec::new();
    out.extend_from_slice(b"FLC4");
    out.extend_from_slice(&(doff as u32).to_le_bytes());
    out.extend_from_slice(&(dlen as u32).to_le_bytes());
    out.extend_from_slice(&(tail.len() as u32).to_le_bytes());
    out.push(ch as u8);
    out.extend_from_slice(&(bs as u16).to_le_bytes());
    out.extend_from_slice(&raw[..doff]);
    out.extend_from_slice(tail);
    let mut bw = BitWriter::new();
    for c in 0..ch {
        encode_channel(&chans[c], bs, &mut bw);
    }
    out.extend_from_slice(&bw.finish());
    out
}

fn decode_wav(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    if arch.len() < 19 || &arch[0..4] != b"FLC4" { return Err("bad magic"); }
    let doff = u32::from_le_bytes(arch[4..8].try_into().unwrap()) as usize;
    let dlen = u32::from_le_bytes(arch[8..12].try_into().unwrap()) as usize;
    let tlen = u32::from_le_bytes(arch[12..16].try_into().unwrap()) as usize;
    let ch = arch[16] as usize;
    let bs = u16::from_le_bytes(arch[17..19].try_into().unwrap()) as usize;
    let hdr = &arch[19..19 + doff];
    let tail = &arch[19 + doff..19 + doff + tlen];
    let bits = &arch[19 + doff + tlen..];
    let nframes = dlen / (2 * ch);
    let mut br = BitReader::new(bits);
    let mut chans = Vec::with_capacity(ch);
    for _ in 0..ch { chans.push(decode_channel(nframes, bs, &mut br)); }
    let mut out = Vec::with_capacity(doff + dlen + tlen);
    out.extend_from_slice(hdr);
    for i in 0..nframes {
        for c in 0..ch {
            out.extend_from_slice(&chans[c][i].to_le_bytes());
        }
    }
    out.extend_from_slice(tail);
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let bs: usize = args[2].parse().unwrap();
        let raw = fs::read(&args[3]).expect("read");
        let t0 = Instant::now();
        let arch = encode_wav(&raw, bs);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[4], &arch).expect("write");
        eprintln!("ENC bs={} raw={} arch={} ({:.2}%) enc_ms={:.3}", bs, raw.len(), arch.len(), 100.0 * arch.len() as f64 / raw.len() as f64, dt);
    } else if args[1] == "dec" {
        let arch = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let raw = decode_wav(&arch).expect("dec");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &raw).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", arch.len(), raw.len(), dt, (raw.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
