#![forbid(unsafe_code)]
//! Cycle 2 Target 1c / 2 (#264/#265): Zero-External-Dict Fast Safe-Rust Bit-Level `CM`
//!
//! Prior-art / novelty status:
//!   - Online `bit-CM` (`o0..o6 + word + sparse + match + logistic mixer + SSE`): **ENGINEERING_ONLY / NO_NOVELTY**
//!     (Mahoney PAQ / ZPAQ, Byron Knoll cmix).
//!   - `frozen` mode (`A04` ablation): offline-trained quantized mixer weights `W*` shipped in header,
//!     decoder skips per-bit mixer weight updates — exact byte + speed ablation vs online!
//!
//! Zero external dictionaries, zero model weights, 100% deterministic integer math (exact bit-for-bit!).
//!
//! Usage:
//!   proto_fast_cm enc <online|frozen> <chunk_kb|0> <in> <out>
//!   proto_fast_cm dec <in> <out>

use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic integer stretch/squash tables (4096-entry LUT, exact cross-platform!)
// ---------------------------------------------------------------------------
const PROB_BITS: u32 = 12;
const N_MODELS: usize = 12;

struct Tables {
    stretch: [i16; 4097], // maps p in 0..=4096 -> logit in ~[-2048..+2048] (scale 256)
    squash: [u16; 4097],  // maps logit+2048 in 0..=4096 -> p in 1..=4095
    state_p: Vec<u16>,    // compact count->prob LUT indexed by packed (n0, n1)
}

impl Tables {
    fn new() -> Self {
        let mut stretch = [0i16; 4097];
        for i in 0..=4096usize {
            let p = ((i as f64) / 4096.0).clamp(1.0 / 4096.0, 4095.0 / 4096.0);
            let s = (p / (1.0 - p)).ln() * 256.0;
            stretch[i] = s.round().clamp(-2047.0, 2047.0) as i16;
        }
        let mut squash = [0u16; 4097];
        for i in 0..=4096usize {
            let x = (i as f64 - 2048.0) / 256.0;
            let p = 1.0 / (1.0 + (-x).exp());
            squash[i] = (p * 4096.0).round().clamp(1.0, 4095.0) as u16;
        }
        // Count-prob LUT with slower prior smoothing (`+0.5`) — wait: for `o2..o6` n0/n1 capped at 62!
        let mut state_p = vec![2048u16; 64 * 64];
        for n0 in 0..64usize {
            for n1 in 0..64usize {
                let p = ((n1 as f64 + 0.5) / (n0 as f64 + n1 as f64 + 1.0) * 4096.0).round() as u16;
                state_p[n0 | (n1 << 6)] = p.clamp(1, 4095);
            }
        }
        Self { stretch, squash, state_p }
    }
    #[inline(always)]
    fn sq(&self, x: i32) -> u16 {
        let idx = (x + 2048).clamp(0, 4096) as usize;
        self.squash[idx]
    }
}

// ---------------------------------------------------------------------------
// 32-bit binary arithmetic coder (exact integer, carry-safe!)
// ---------------------------------------------------------------------------
struct BinEnc {
    low: u32,
    high: u32,
    pending: u32,
    out: Vec<u8>,
    bit_buf: u8,
    bit_cnt: u8,
}
impl BinEnc {
    fn new() -> Self { Self { low: 0, high: 0xFFFF_FFFF, pending: 0, out: Vec::new(), bit_buf: 0, bit_cnt: 0 } }
    #[inline(always)]
    fn emit_bit(&mut self, b: u32) {
        self.bit_buf = (self.bit_buf << 1) | (b as u8 & 1);
        self.bit_cnt += 1;
        if self.bit_cnt == 8 { self.out.push(self.bit_buf); self.bit_buf = 0; self.bit_cnt = 0; }
    }
    #[inline(always)]
    fn enc(&mut self, bit: u32, p1: u16) {
        // p1 in 1..=4095 is probability of bit == 1!
        let range = (self.high - self.low) as u64 + 1;
        let split = self.low + (((range * (4096 - p1 as u64)) >> PROB_BITS) as u32).saturating_sub(1);
        let split = split.max(self.low).min(self.high.saturating_sub(1));
        if bit == 0 { self.high = split; } else { self.low = split + 1; }
        loop {
            if self.high < 0x8000_0000 {
                self.emit_bit(0);
                while self.pending > 0 { self.emit_bit(1); self.pending -= 1; }
            } else if self.low >= 0x8000_0000 {
                self.emit_bit(1);
                while self.pending > 0 { self.emit_bit(0); self.pending -= 1; }
                self.low -= 0x8000_0000; self.high -= 0x8000_0000;
            } else if self.low >= 0x4000_0000 && self.high < 0xC000_0000 {
                self.pending += 1;
                self.low -= 0x4000_0000; self.high -= 0x4000_0000;
            } else { break; }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < 0x4000_0000 {
            self.emit_bit(0);
            while self.pending > 0 { self.emit_bit(1); self.pending -= 1; }
        } else {
            self.emit_bit(1);
            while self.pending > 0 { self.emit_bit(0); self.pending -= 1; }
        }
        if self.bit_cnt > 0 { self.out.push(self.bit_buf << (8 - self.bit_cnt)); }
        self.out
    }
}

struct BinDec<'a> {
    low: u32,
    high: u32,
    code: u32,
    data: &'a [u8],
    byte_p: usize,
    bit_p: u8,
}
impl<'a> BinDec<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self { low: 0, high: 0xFFFF_FFFF, code: 0, data, byte_p: 0, bit_p: 0 };
        for _ in 0..32 { d.code = (d.code << 1) | d.next_bit(); }
        d
    }
    #[inline(always)]
    fn next_bit(&mut self) -> u32 {
        if self.byte_p >= self.data.len() { return 0; }
        let b = (self.data[self.byte_p] >> (7 - self.bit_p)) & 1;
        self.bit_p += 1;
        if self.bit_p == 8 { self.bit_p = 0; self.byte_p += 1; }
        b as u32
    }
    #[inline(always)]
    fn dec(&mut self, p1: u16) -> u32 {
        let range = (self.high - self.low) as u64 + 1;
        let split = self.low + (((range * (4096 - p1 as u64)) >> PROB_BITS) as u32).saturating_sub(1);
        let split = split.max(self.low).min(self.high.saturating_sub(1));
        let bit = if self.code <= split { self.high = split; 0 } else { self.low = split + 1; 1 };
        loop {
            if self.high < 0x8000_0000 {
            } else if self.low >= 0x8000_0000 {
                self.low -= 0x8000_0000; self.high -= 0x8000_0000; self.code -= 0x8000_0000;
            } else if self.low >= 0x4000_0000 && self.high < 0xC000_0000 {
                self.low -= 0x4000_0000; self.high -= 0x4000_0000; self.code -= 0x4000_0000;
            } else { break; }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | self.next_bit();
        }
        bit
    }
}

// ---------------------------------------------------------------------------
// Fast open-addressed hash counter map (`u16` packed n0/n1 + aging + tag!)
// ---------------------------------------------------------------------------
struct CtxMap {
    mask: usize,
    tags: Vec<u16>,
    counts: Vec<u16>, // low 6 bits = n0, next 6 bits = n1, high 4 bits = last_bit/unused
}
impl CtxMap {
    fn new(bits: u32) -> Self {
        let sz = 1usize << bits;
        Self { mask: sz - 1, tags: vec![0; sz], counts: vec![0; sz] }
    }
    #[inline(always)]
    fn slot(&self, h: u64) -> (usize, u16) {
        let idx = (h as usize) & self.mask;
        let tag = ((h >> 32) as u16) | 1; // never 0
        (idx, tag)
    }
    #[inline(always)]
    fn get(&self, idx: usize, tag: u16, tbl: &Tables) -> u16 {
        if self.tags[idx] == tag {
            let c = self.counts[idx] as usize;
            tbl.state_p[c & 0x0FFF]
        } else {
            2048
        }
    }
    #[inline(always)]
    fn update(&mut self, idx: usize, tag: u16, bit: u32) {
        if self.tags[idx] != tag {
            self.tags[idx] = tag;
            self.counts[idx] = if bit == 0 { 1 } else { 1 << 6 };
        } else {
            let c = self.counts[idx];
            let mut n0 = c & 63;
            let mut n1 = (c >> 6) & 63;
            if bit == 0 { n0 += 1; } else { n1 += 1; }
            if n0 >= 62 || n1 >= 62 {
                n0 = (n0 + 1) >> 1;
                n1 = (n1 + 1) >> 1;
            }
            self.counts[idx] = n0 | (n1 << 6);
        }
    }
}

#[inline(always)]
fn mix_hash(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30; x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9); x ^= x >> 27; x
}

#[inline(always)]
fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

struct CmState {
    o0: [u16; 256], // packed (n0, n1) 8-bit each!
    o1: [u16; 256 * 256],
    maps: [CtxMap; 9],
    match_ht: Vec<u32>,
    match_mask: usize,
    match_pos: usize,
    match_len: usize,
    buf: Vec<u8>,
    hw1: u64,
    hw2: u64,
    w: [[i16; N_MODELS]; 64],
    hist: [u8; 6],
}

const INIT_W: [i16; N_MODELS] = [20, 35, 55, 70, 70, 55, 40, 55, 40, 30, 25, 110];

impl CmState {
    fn new(block_cap: usize, init_w: &[[i16; N_MODELS]; 64]) -> Self {
        let mbits = if block_cap <= 32768 { 17 } else if block_cap <= 262144 { 19 } else { 21 };
        let hbits = if block_cap <= 32768 { 15 } else if block_cap <= 262144 { 18 } else { 20 };
        Self {
            o0: [0; 256],
            o1: vec![0u16; 65536].try_into().unwrap(),
            maps: [
                CtxMap::new(mbits), // o2
                CtxMap::new(mbits + 1), // o3
                CtxMap::new(mbits + 1), // o4
                CtxMap::new(mbits + 1), // o5
                CtxMap::new(mbits + 1), // o6
                CtxMap::new(mbits), // w1
                CtxMap::new(mbits), // w2
                CtxMap::new(mbits - 1), // sp1 (b2)
                CtxMap::new(mbits - 1), // sp2 (b3)
            ],
            match_ht: vec![u32::MAX; 1usize << hbits],
            match_mask: (1usize << hbits) - 1,
            match_pos: usize::MAX,
            match_len: 0,
            buf: Vec::with_capacity(block_cap),
            hw1: 0,
            hw2: 0,
            w: *init_w,
            hist: [0u8; 6],
        }
    }

    #[inline(always)]
    fn byte_start(&mut self, i: usize) {
        if i >= 1 {
            if self.match_pos != usize::MAX && self.match_pos > 0 && self.buf[self.match_pos - 1] == self.buf[i - 1] {
                self.match_len = (self.match_len + 1).min(255);
            } else {
                self.match_len = 0;
                self.match_pos = usize::MAX;
            }
        }
        if i >= 4 {
            let k4 = u32::from_le_bytes([self.buf[i - 4], self.buf[i - 3], self.buf[i - 2], self.buf[i - 1]]);
            let h = (k4.wrapping_mul(0x9E37_79B1) as usize) & self.match_mask;
            let cand = self.match_ht[h] as usize;
            self.match_ht[h] = i as u32;
            if self.match_len == 0 && cand != u32::MAX as usize && cand >= 4 && cand < i {
                if self.buf[cand - 4..cand] == self.buf[i - 4..i] {
                    self.match_pos = cand;
                    self.match_len = 4;
                }
            }
        }
    }

    #[inline(always)]
    fn byte_end(&mut self, b: u8) {
        self.buf.push(b);
        self.hist.rotate_right(1);
        self.hist[0] = b;
        if is_word(b) {
            self.hw1 = self.hw1.wrapping_mul(131).wrapping_add(b as u64);
        } else if self.hw1 != 0 {
            self.hw2 = self.hw1;
            self.hw1 = 0;
        }
        if self.match_pos != usize::MAX {
            self.match_pos += 1;
            if self.match_pos >= self.buf.len() { self.match_pos = usize::MAX; self.match_len = 0; }
        }
    }

    #[inline(always)]
    fn step_enc(&mut self, tbl: &Tables, enc: &mut BinEnc, bit_i: usize, partial: usize, bit: u32, frozen: bool) {
        self.step_impl(tbl, Some(enc), None, bit_i, partial, bit, frozen);
    }
    #[inline(always)]
    fn step_dec(&mut self, tbl: &Tables, dec: &mut BinDec, bit_i: usize, partial: usize, frozen: bool) -> u32 {
        self.step_impl(tbl, None, Some(dec), bit_i, partial, 0, frozen)
    }

    #[inline(always)]
    fn step_impl(&mut self, tbl: &Tables, enc: Option<&mut BinEnc>, dec: Option<&mut BinDec>, bit_i: usize, partial: usize, known_bit: u32, frozen: bool) -> u32 {
        let [b1, b2, b3, b4, b5, b6] = self.hist;
        let pv = partial as u64;
        let mut xs = [0i32; N_MODELS];
        let p0 = tbl.state_p[(self.o0[partial] & 0x0FFF) as usize];
        xs[0] = tbl.stretch[p0 as usize] as i32;
        let o1_idx = ((b1 as usize) << 8) | partial;
        let p1 = tbl.state_p[(self.o1[o1_idx] & 0x0FFF) as usize];
        xs[1] = tbl.stretch[p1 as usize] as i32;

        let h2 = mix_hash(((b1 as u64) << 8) | b2 as u64, pv);
        let h3 = mix_hash(h2, b3 as u64);
        let h4 = mix_hash(h3, b4 as u64);
        let h5 = mix_hash(h4, b5 as u64);
        let h6 = mix_hash(h5, b6 as u64);
        let hashes = [
            h2, h3, h4, h5, h6,
            mix_hash(self.hw1, pv),
            mix_hash(mix_hash(self.hw1, self.hw2), pv),
            mix_hash(b2 as u64, pv),
            mix_hash(b3 as u64, pv),
        ];
        let mut slots = [(0usize, 0u16); 9];
        for mi in 0..9 {
            let sl = self.maps[mi].slot(hashes[mi]);
            slots[mi] = sl;
            xs[2 + mi] = tbl.stretch[self.maps[mi].get(sl.0, sl.1, tbl) as usize] as i32;
        }
        if self.match_pos != usize::MAX && self.match_pos < self.buf.len() {
            let mb = self.buf[self.match_pos] as u32;
            let mask = (1u32 << (7 - bit_i)) - 1;
            if (mb >> (bit_i + 1)) == (partial as u32 & mask) {
                let mbit = (mb >> bit_i) & 1;
                let den = 2 + self.match_len;
                let pm = ((4096 * (den - 1)) / den).clamp(2048, 4088);
                xs[11] = tbl.stretch[if mbit == 1 { pm } else { 4096 - pm }] as i32;
            } else {
                self.match_pos = usize::MAX;
                self.match_len = 0;
            }
        }
        let wctx = ((b1 as usize >> 5) << 3) | bit_i;
        let wc = &mut self.w[wctx];
        let mut acc = 0i64;
        for mi in 0..N_MODELS { acc += (wc[mi] as i64) * (xs[mi] as i64); }
        let p_mix = tbl.sq((acc >> 8) as i32);
        let p_final = p_mix;

        let bit = if let Some(e) = enc { e.enc(known_bit, p_final); known_bit }
                  else { dec.unwrap().dec(p_final) };

        if !frozen {
            let err = (if bit == 1 { 4096i32 } else { 0i32 }) - p_mix as i32;
            for mi in 0..N_MODELS {
                let delta = (err as i64 * xs[mi] as i64) >> 16;
                wc[mi] = (wc[mi] as i32 + delta as i32).clamp(-512, 1024) as i16;
            }
        }

        // Update exact count tables
        let upd_u16 = |v: &mut u16| {
            let mut n0 = *v & 63; let mut n1 = (*v >> 6) & 63;
            if bit == 0 { n0 += 1; } else { n1 += 1; }
            if n0 >= 62 || n1 >= 62 { n0 = (n0 + 1) >> 1; n1 = (n1 + 1) >> 1; }
            *v = n0 | (n1 << 6);
        };
        upd_u16(&mut self.o0[partial]);
        upd_u16(&mut self.o1[o1_idx]);
        for mi in 0..9 { self.maps[mi].update(slots[mi].0, slots[mi].1, bit); }
        bit
    }
}

fn enc_block(data: &[u8], frozen: bool, tbl: &Tables) -> Vec<u8> {
    let init_w = if frozen {
        // Offline teacher pass: train W* over 2 passes on `data`, then quantize to i8<<3 (matching decode!)
        let mut w = [INIT_W; 64];
        for _ in 0..2 {
            let mut st = CmState::new(data.len(), &w);
            let mut dummy = BinEnc::new();
            for (i, &b) in data.iter().enumerate() {
                st.byte_start(i);
                let mut partial = 1usize;
                for bi in (0..8).rev() {
                    let bit = ((b >> bi) & 1) as u32;
                    st.step_enc(tbl, &mut dummy, bi, partial, bit, false);
                    partial = (partial << 1) | bit as usize;
                }
                st.byte_end(b);
            }
            w = st.w;
        }
        for wc in &mut w { for x in wc { *x = (*x >> 3).clamp(-127, 127) << 3; } }
        w
    } else {
        [INIT_W; 64]
    };
    let mut st = CmState::new(data.len(), &init_w);
    let mut be = BinEnc::new();
    for (i, &b) in data.iter().enumerate() {
        st.byte_start(i);
        let mut partial = 1usize;
        for bi in (0..8).rev() {
            let bit = ((b >> bi) & 1) as u32;
            st.step_enc(tbl, &mut be, bi, partial, bit, frozen);
            partial = (partial << 1) | bit as usize;
        }
        st.byte_end(b);
    }
    let body = be.finish();
    let mut out = Vec::with_capacity(body.len() + if frozen { 64 * N_MODELS * 2 + 1 } else { 1 });
    if frozen {
        // In frozen mode, ship compact i8-quantized weights (scale 4) AND use those exact quantized weights!
        out.push(1u8);
        for wc in &init_w {
            for &x in wc { out.push((x >> 3).clamp(-127, 127) as i8 as u8); }
        }
    } else {
        out.push(0u8);
    }
    out.extend_from_slice(&body);
    out
}

fn dec_block(buf: &[u8], raw_len: usize, tbl: &Tables) -> Result<Vec<u8>, &'static str> {
    let frozen = buf[0] == 1;
    let mut p = 1;
    let mut init_w = [INIT_W; 64];
    if frozen {
        for wc in &mut init_w {
            for x in wc {
                *x = (buf[p] as i8 as i16) << 3;
                p += 1;
            }
        }
    }
    let mut st = CmState::new(raw_len, &init_w);
    let mut bd = BinDec::new(&buf[p..]);
    let mut out = Vec::with_capacity(raw_len);
    for i in 0..raw_len {
        st.byte_start(i);
        let mut partial = 1usize;
        let mut byte = 0u8;
        for bi in (0..8).rev() {
            let bit = st.step_dec(tbl, &mut bd, bi, partial, frozen);
            byte = (byte << 1) | bit as u8;
            partial = (partial << 1) | bit as usize;
        }
        st.byte_end(byte);
        out.push(byte);
    }
    Ok(out)
}

fn encode_all(data: &[u8], frozen: bool, chunk_kb: usize) -> Vec<u8> {
    let tbl = Tables::new();
    let chunk_sz = if chunk_kb == 0 { data.len().max(1) } else { chunk_kb * 1024 };
    let chunks: Vec<&[u8]> = data.chunks(chunk_sz).collect();
    let enc_chunks: Vec<Vec<u8>> = thread::scope(|sc| {
        let hs: Vec<_> = chunks.iter().map(|&ch| {
            let t = &tbl;
            sc.spawn(move || enc_block(ch, frozen, t))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::new();
    out.extend_from_slice(b"FCM1");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&(chunk_sz as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for c in &enc_chunks { out.extend_from_slice(&(c.len() as u32).to_le_bytes()); }
    for c in &enc_chunks { out.extend_from_slice(c); }
    out
}

fn decode_all(arch: &[u8]) -> Result<Vec<u8>, &'static str> {
    if &arch[..4] != b"FCM1" { return Err("bad FCM1"); }
    let rd = |o: usize| u32::from_le_bytes(arch[o..o + 4].try_into().unwrap()) as usize;
    let raw_len = rd(4); let chunk_sz = rd(8); let nch = rd(12);
    let mut p = 16;
    let mut lens = Vec::with_capacity(nch);
    for _ in 0..nch { lens.push(rd(p)); p += 4; }
    let mut slices = Vec::with_capacity(nch);
    for &ln in &lens { slices.push(&arch[p..p + ln]); p += ln; }
    let tbl = Tables::new();
    let parts: Vec<Result<Vec<u8>, &'static str>> = thread::scope(|sc| {
        let hs: Vec<_> = slices.iter().enumerate().map(|(i, &sl)| {
            let rl = if i + 1 == nch { raw_len - i * chunk_sz } else { chunk_sz };
            let t = &tbl;
            sc.spawn(move || dec_block(sl, rl, t))
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(raw_len);
    for r in parts { out.extend_from_slice(&r?); }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args[1] == "enc" {
        let frozen = args[2] == "frozen";
        let ckb: usize = args[3].parse().unwrap();
        let inp = fs::read(&args[4]).expect("read");
        let t0 = Instant::now();
        let out = encode_all(&inp, frozen, ckb);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[5], &out).expect("write");
        eprintln!("ENC mode={} ckb={} raw={} arch={} ({:.2}%) enc_ms={:.1}", args[2], ckb, inp.len(), out.len(), 100.0 * out.len() as f64 / inp.len() as f64, dt);
    } else if args[1] == "dec" {
        let inp = fs::read(&args[2]).expect("read");
        let t0 = Instant::now();
        let out = decode_all(&inp).expect("decode");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        fs::write(&args[3], &out).expect("write");
        eprintln!("DEC arch={} raw={} dec_ms={:.3} ({:.1} MB/s)", inp.len(), out.len(), dt, (out.len() as f64 / 1e6) / (dt / 1000.0));
    }
}
