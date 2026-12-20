//! Non-LZ77 high-density block-sorting & context-modeling codec for `PZS\x07` (`TransformId = 10`).
//!
//! Pipeline per block (`<= MAX_BLOCK_SIZE`):
//! 1. Raw/RLE shortcut for tiny or uniform blocks.
//! 2. Optional Order-4 hash LZP pre-pass (`min_match = 64`) using the least-frequent byte as
//!    escape (zero escape cost on ASCII web/source/prose). When LZP collapses `> 90%` of a block,
//!    also checks raw BWT so extreme-repetition inputs never lose BWT `RUNA`/`RUNB` efficiency.
//! 3. Pure-safe `u32` linear-time SA-IS BWT with virtual end sentinel and 32 checkpointed LF
//!    chains for blocks `>= 64 KiB` (enabling 32-way parallel-ILP inverse BWT with chain-endpoint
//!    integrity checks and zero extra build pass).
//! 4. Division-free power-of-2 `EMA16` multi-symbol Range Coder over bijective `RLE0`
//!    (`RUNA`/`RUNB`) + `MTF-0` ranks: each row sums to exactly `4096`, mixing 7 contexts to exact
//!    power-of-2 total `32768` (`range >> 15`), zero `OnceLock` or float LUTs.
//!
//! Zero static dictionaries, zero hardcoded corpus strings, zero external crates.
#![forbid(unsafe_code)]

pub const VERSION: u8 = 2;
pub const MAX_BLOCK_SIZE: usize = 4 * 1024 * 1024;
const CKPT_LARGE: usize = 32;
const CKPT_THRESH: usize = 64 * 1024;

const BLK_RAW: u8 = 0;
const BLK_RLE: u8 = 1;
const BLK_BWT_EMA: u8 = 2;
const FLAG_LZP: u8 = 0x04;

const MIN_PROBE_LEN: usize = 1024;
const LZP_HASH_BITS: usize = 18;
const LZP_HASH_SIZE: usize = 1 << LZP_HASH_BITS;
const LZP_HASH_MASK: usize = LZP_HASH_SIZE - 1;
const LZP_MIN_MATCH: usize = 64;
const LZP_MAX_CTX: usize = 4;

const PROB_BITS: u32 = 12;
const PROB_SCALE: i32 = 1 << PROB_BITS; // 4096
const RC_TOP: u32 = 1 << 24;

// 16-symbol class alphabet (exact for r = 1..=7, zero extra bits on ~92%+ of tokens):
// 0=RUNA, 1=RUNB, 2..=8 = r1..=r7, 9=r8..11, 10=r12..15, 11=r16..23, 12=r24..31,
// 13=r32..63, 14=r64..127, 15=r128..255.
const NCLS: usize = 16;
const CLS_BASE: [usize; NCLS] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64, 128];
const CLS_BITS: [u32; NCLS] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 3, 3, 5, 6, 7];
// Universal geometric MTF-0/RLE0 prior summing to exactly 4096 (zero corpus words).
const PRIOR_EMA: [u16; NCLS] = [
    960, 800, 640, 384, 256, 192, 160, 128, 112, 128, 96, 80, 64, 48, 32, 16,
];

// ---------- varint helpers (canonical, overflow-checked) ----------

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
    for i in 0..10 {
        let b = *data
            .get(*pos)
            .ok_or_else(|| "truncated bwt_cm varint".to_string())?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err("bwt_cm varint overflow".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 0 && b == 0 {
                return Err("non-canonical bwt_cm varint".to_string());
            }
            return Ok(v);
        }
        shift += 7;
    }
    Err("bwt_cm varint overflow".to_string())
}

#[inline]
fn read_len(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    usize::try_from(read_varint(data, pos)?).map_err(|_| "bwt_cm length overflow".to_string())
}

// ---------- fast O(1) probe (<= 4 KiB sampled, zero heap allocs) ----------

#[inline]
fn has_compressed_magic(input: &[u8]) -> bool {
    input.starts_with(b"\x89PNG\r\n\x1a\n")
        || input.starts_with(&[0xFF, 0xD8, 0xFF])
        || input.starts_with(b"PK\x03\x04")
        || input.starts_with(&[0x1F, 0x8B])
        || input.starts_with(&[0x28, 0xB5, 0x2F, 0xFD])
        || input.starts_with(&[0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C])
        || input.starts_with(&[0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00])
        || input.starts_with(b"OggS")
        || input.starts_with(b"fLaC")
}

/// Fast zero-allocation O(1) probe detecting compressible text, web, code, and structured data.
pub fn probe(input: &[u8]) -> bool {
    if input.len() < MIN_PROBE_LEN || has_compressed_magic(input) {
        return false;
    }
    let mut hist = [0u32; 256];
    let mut sampled = 0usize;
    let mut printable = 0usize;
    let mut nul = 0usize;

    let mut scan = |chunk: &[u8]| {
        for &b in chunk {
            hist[b as usize] += 1;
            if (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t') {
                printable += 1;
            } else if b == 0 {
                nul += 1;
            }
        }
        sampled += chunk.len();
    };

    if input.len() <= 4096 {
        scan(input);
    } else {
        let win = 512usize;
        let stride = (input.len() - win) / 7;
        for k in 0..8 {
            let off = (k * stride).min(input.len() - win);
            scan(&input[off..off + win]);
        }
    }

    let unique = hist.iter().filter(|&&c| c > 0).count();
    if unique <= 1 || (unique >= 245 && printable * 100 < sampled * 50) {
        return false;
    }
    nul == 0 && printable * 100 >= sampled * 72
}

// ---------- carry-buffered 32-bit Range Coder (power-of-2 multi-symbol + binary) ----------

struct RcEnc {
    low: u64,
    range: u32,
    cache: u8,
    ff_count: u32,
    out: Vec<u8>,
}

impl RcEnc {
    fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            ff_count: 1,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u8;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(low_hi));
                temp = 0xFF;
                self.ff_count -= 1;
                if self.ff_count == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.ff_count += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline(always)]
    fn renorm(&mut self) {
        if self.range < RC_TOP {
            self.shift_low();
            self.range <<= 8;
            if self.range < RC_TOP {
                self.shift_low();
                self.range <<= 8;
            }
        }
    }

    #[inline(always)]
    fn encode_sym_p2(&mut self, cum: u32, freq: u32, bits: u32) {
        let r = self.range >> bits;
        self.low += (r * cum) as u64;
        self.range = r * freq;
        self.renorm();
    }

    #[inline(always)]
    fn encode_bit(&mut self, bit: bool, prob_one: u32) {
        let bound = (self.range >> PROB_BITS) * prob_one;
        if bit {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        self.renorm();
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

struct RcDec<'a> {
    data: &'a [u8],
    pos: usize,
    overread: usize,
    range: u32,
    code: u32,
}

impl<'a> RcDec<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 5 {
            return Err("truncated bwt_cm range stream".to_string());
        }
        if data[0] != 0 {
            return Err("invalid bwt_cm range stream header".to_string());
        }
        let code = u32::from_be_bytes([data[1], data[2], data[3], data[4]]);
        Ok(Self {
            data,
            pos: 5,
            overread: 0,
            range: u32::MAX,
            code,
        })
    }

    #[inline(always)]
    fn next_byte(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b as u32
        } else {
            self.overread += 1;
            0
        }
    }

    #[inline(always)]
    fn renorm(&mut self) {
        if self.range < RC_TOP {
            self.code = (self.code << 8) | self.next_byte();
            self.range <<= 8;
            if self.range < RC_TOP {
                self.code = (self.code << 8) | self.next_byte();
                self.range <<= 8;
            }
        }
    }

    #[inline(always)]
    fn target_p2(&self, bits: u32) -> (u32, u32) {
        let r = self.range >> bits;
        (r, self.code / r)
    }

    #[inline(always)]
    fn consume(&mut self, r: u32, cum: u32, freq: u32) {
        self.code -= r * cum;
        self.range = r * freq;
        self.renorm();
    }

    #[inline(always)]
    fn decode_bit(&mut self, prob_one: u32) -> bool {
        let bound = (self.range >> PROB_BITS) * prob_one;
        let bit = self.code < bound;
        if bit {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        self.renorm();
        bit
    }

    fn finish(self) -> Result<(), String> {
        if self.overread > 4 {
            return Err("bwt_cm range stream truncated".to_string());
        }
        Ok(())
    }
}

// ---------- Order-4 LZP pre-transform (least-frequent escape byte) ----------

#[inline(always)]
fn lzp_hash(buf: &[u8], pos: usize) -> usize {
    let w = u32::from_le_bytes([buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1]]);
    ((w.wrapping_mul(0x9E37_79B1)) ^ (w >> 13)) as usize & LZP_HASH_MASK
}

#[inline(always)]
fn match_len(a: &[u8], mut ia: usize, ib: usize) -> usize {
    let start = ib;
    let mut jb = ib;
    let lim = a.len();
    while jb + 8 <= lim && ia + 8 <= lim {
        let wa = u64::from_ne_bytes(a[ia..ia + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(a[jb..jb + 8].try_into().unwrap());
        if wa != wb {
            let diff = wa ^ wb;
            let bytes = if cfg!(target_endian = "little") {
                diff.trailing_zeros() >> 3
            } else {
                diff.leading_zeros() >> 3
            };
            return (jb - start) + bytes as usize;
        }
        ia += 8;
        jb += 8;
    }
    while jb < lim && a[ia] == a[jb] {
        ia += 1;
        jb += 1;
    }
    jb - start
}

fn lzp_encode(input: &[u8], hist: &[u32; 256], min_match: usize) -> Option<(u8, Vec<u8>)> {
    if input.len() < LZP_MAX_CTX + min_match + 16 {
        return None;
    }
    let mut esc = 0u8;
    let mut best_cnt = hist[0];
    for (b, &cnt) in hist.iter().enumerate().skip(1) {
        if cnt < best_cnt {
            best_cnt = cnt;
            esc = b as u8;
        }
    }

    let mut ht = vec![u32::MAX; LZP_HASH_SIZE];
    let mut out = Vec::with_capacity(input.len());
    for &b in &input[..LZP_MAX_CTX] {
        out.push(b);
        if b == esc {
            out.push(0);
        }
    }

    let mut pos = LZP_MAX_CTX;
    while pos < input.len() {
        let h = lzp_hash(input, pos);
        let cand = ht[h];
        ht[h] = pos as u32;
        if cand != u32::MAX {
            let m = match_len(input, cand as usize, pos);
            if m >= min_match {
                out.push(esc);
                let mut rem = m - min_match;
                while rem >= 254 {
                    out.push(255);
                    rem -= 254;
                }
                out.push((rem + 1) as u8);
                pos += m;
                continue;
            }
        }
        let b = input[pos];
        out.push(b);
        if b == esc {
            out.push(0);
        }
        pos += 1;
    }

    if out.len() + 64 < input.len() && out.len() * 100 <= input.len() * 99 {
        Some((esc, out))
    } else {
        None
    }
}

fn lzp_decode(src: &[u8], esc: u8, expected_len: usize, min_match: usize) -> Result<Vec<u8>, String> {
    let mut ht = vec![u32::MAX; LZP_HASH_SIZE];
    let mut out = Vec::with_capacity(expected_len.min(src.len().saturating_mul(64).max(64 * 1024)));
    let mut ip = 0usize;
    while ip < src.len() {
        if out.len() >= expected_len {
            return Err("bwt_cm lzp output exceeds expected length".to_string());
        }
        let b = src[ip];
        ip += 1;
        if out.len() >= LZP_MAX_CTX {
            let h = lzp_hash(&out, out.len());
            let cand = ht[h];
            ht[h] = out.len() as u32;
            if b != esc {
                out.push(b);
                continue;
            }
            let code = *src
                .get(ip)
                .ok_or_else(|| "truncated bwt_cm lzp escape".to_string())?;
            ip += 1;
            if code == 0 {
                out.push(esc);
                continue;
            }
            if cand == u32::MAX {
                return Err("bwt_cm lzp match with empty hash slot".to_string());
            }
            let mut extra = 0usize;
            let mut c = code;
            while c == 255 {
                extra = extra
                    .checked_add(254)
                    .ok_or_else(|| "bwt_cm lzp len overflow".to_string())?;
                if extra > expected_len {
                    return Err("bwt_cm lzp len exceeds output".to_string());
                }
                c = *src
                    .get(ip)
                    .ok_or_else(|| "truncated bwt_cm lzp length".to_string())?;
                ip += 1;
                if c == 0 {
                    return Err("invalid bwt_cm lzp length code".to_string());
                }
            }
            let m = min_match
                .checked_add(extra)
                .and_then(|v| v.checked_add((c - 1) as usize))
                .ok_or_else(|| "bwt_cm lzp match len overflow".to_string())?;
            let next_len = out
                .len()
                .checked_add(m)
                .filter(|&l| l <= expected_len)
                .ok_or_else(|| "bwt_cm lzp match exceeds output length".to_string())?;
            let mut cpos = cand as usize;
            if cpos >= out.len() {
                return Err("bwt_cm lzp invalid match offset".to_string());
            }
            if cpos + m <= out.len() {
                out.extend_from_within(cpos..cpos + m);
            } else {
                out.reserve(m);
                while out.len() < next_len {
                    let byte = out[cpos];
                    out.push(byte);
                    cpos += 1;
                }
            }
        } else if b == esc {
            let code = *src
                .get(ip)
                .ok_or_else(|| "truncated bwt_cm lzp header escape".to_string())?;
            ip += 1;
            if code != 0 {
                return Err("bwt_cm lzp match before context warm-up".to_string());
            }
            out.push(esc);
        } else {
            out.push(b);
        }
    }
    if out.len() != expected_len {
        return Err("bwt_cm lzp output length mismatch".to_string());
    }
    Ok(out)
}

// ---------- linear-time pure-safe u32 SA-IS BWT with virtual sentinel at `n` ----------

const EMPTY: u32 = u32::MAX;

struct BitVec {
    words: Vec<u64>,
}

impl BitVec {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> bool {
        (self.words[i >> 6] >> (i & 63)) & 1 != 0
    }

    #[inline(always)]
    fn set(&mut self, i: usize) {
        self.words[i >> 6] |= 1u64 << (i & 63);
    }
}

#[inline(always)]
fn is_lms(types: &BitVec, i: usize) -> bool {
    i > 0 && types.get(i) && !types.get(i - 1)
}

#[inline]
fn get_buckets(counts: &[u32], bkt: &mut [u32], end: bool) {
    let mut sum = 1u32;
    if end {
        for (c, b) in counts.iter().zip(bkt.iter_mut()) {
            sum += *c;
            *b = sum;
        }
    } else {
        for (c, b) in counts.iter().zip(bkt.iter_mut()) {
            *b = sum;
            sum += *c;
        }
    }
}

fn sais_u8(s: &[u8], sa: &mut [u32]) {
    let n = s.len();
    debug_assert_eq!(sa.len(), n + 1);
    if n == 0 {
        sa[0] = 0;
        return;
    }
    if n == 1 {
        sa[0] = 1;
        sa[1] = 0;
        return;
    }

    let mut types = BitVec::new(n + 1);
    types.set(n);
    for i in (0..n - 1).rev() {
        if s[i] < s[i + 1] || (s[i] == s[i + 1] && types.get(i + 1)) {
            types.set(i);
        }
    }

    let mut counts = [0u32; 256];
    for &b in s {
        counts[b as usize] += 1;
    }
    let mut bkt = [0u32; 256];

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for i in 1..n {
        if is_lms(&types, i) {
            let c = s[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as u32;
        }
    }
    induce_l_u8(s, sa, &types, &counts, &mut bkt);
    induce_s_u8(s, sa, &types, &counts, &mut bkt);

    let mut n1 = 0usize;
    for i in 0..=n {
        let p = sa[i] as usize;
        if is_lms(&types, p) {
            sa[n1] = p as u32;
            n1 += 1;
        }
    }
    sa[n1..=n].fill(EMPTY);

    let mut name = 0u32;
    let mut prev = EMPTY;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev == EMPTY {
            diff = true;
        } else {
            let prev_u = prev as usize;
            let mut d = 0usize;
            loop {
                let p_end = pos + d == n;
                let q_end = prev_u + d == n;
                if p_end != q_end
                    || (!p_end
                        && (s[pos + d] != s[prev_u + d]
                            || types.get(pos + d) != types.get(prev_u + d)))
                {
                    diff = true;
                    break;
                }
                if d > 0 && (p_end || (is_lms(&types, pos + d) && is_lms(&types, prev_u + d))) {
                    break;
                }
                d += 1;
            }
        }
        if diff {
            name += 1;
            prev = pos as u32;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    let mut j = n;
    for i in (n1..=n).rev() {
        if sa[i] != EMPTY {
            sa[j] = sa[i];
            j -= 1;
        }
    }
    let s1_start = n + 1 - n1;
    let s1 = &mut sa[s1_start..=n];

    let mut sa1 = vec![0u32; n1 + 1];
    if (name as usize) < n1 {
        sais_u32(s1, name as usize, &mut sa1);
    } else {
        sa1[0] = n1 as u32;
        for (idx, &sym) in s1.iter().enumerate() {
            sa1[sym as usize + 1] = idx as u32;
        }
    }

    let mut k_idx = 0usize;
    for i in 1..n {
        if is_lms(&types, i) {
            sa[s1_start + k_idx] = i as u32;
            k_idx += 1;
        }
    }
    sa[s1_start + k_idx] = n as u32;

    let mut ordered_lms = vec![0u32; n1];
    for i in 1..=n1 {
        ordered_lms[i - 1] = sa[s1_start + sa1[i] as usize];
    }

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for &p in ordered_lms.iter().rev() {
        if p as usize != n {
            let c = s[p as usize] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = p;
        }
    }
    induce_l_u8(s, sa, &types, &counts, &mut bkt);
    induce_s_u8(s, sa, &types, &counts, &mut bkt);
}

#[inline]
fn induce_l_u8(s: &[u8], sa: &mut [u32], types: &BitVec, counts: &[u32; 256], bkt: &mut [u32; 256]) {
    get_buckets(counts, bkt, false);
    for i in 0..=s.len() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if !types.get(j) {
                let c = s[j] as usize;
                sa[bkt[c] as usize] = j as u32;
                bkt[c] += 1;
            }
        }
    }
}

#[inline]
fn induce_s_u8(s: &[u8], sa: &mut [u32], types: &BitVec, counts: &[u32; 256], bkt: &mut [u32; 256]) {
    get_buckets(counts, bkt, true);
    for i in (0..=s.len()).rev() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if types.get(j) {
                let c = s[j] as usize;
                bkt[c] -= 1;
                sa[bkt[c] as usize] = j as u32;
            }
        }
    }
}

fn sais_u32(s: &[u32], k: usize, sa: &mut [u32]) {
    let n = s.len();
    debug_assert_eq!(sa.len(), n + 1);
    if n == 0 {
        sa[0] = 0;
        return;
    }
    if n == 1 {
        sa[0] = 1;
        sa[1] = 0;
        return;
    }

    let mut types = BitVec::new(n + 1);
    types.set(n);
    for i in (0..n - 1).rev() {
        if s[i] < s[i + 1] || (s[i] == s[i + 1] && types.get(i + 1)) {
            types.set(i);
        }
    }

    let mut counts = vec![0u32; k];
    for &sym in s {
        counts[sym as usize] += 1;
    }
    let mut bkt = vec![0u32; k];

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for i in 1..n {
        if is_lms(&types, i) {
            let c = s[i] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = i as u32;
        }
    }
    induce_l_u32(s, sa, &types, &counts, &mut bkt);
    induce_s_u32(s, sa, &types, &counts, &mut bkt);

    let mut n1 = 0usize;
    for i in 0..=n {
        let p = sa[i] as usize;
        if is_lms(&types, p) {
            sa[n1] = p as u32;
            n1 += 1;
        }
    }
    sa[n1..=n].fill(EMPTY);

    let mut name = 0u32;
    let mut prev = EMPTY;
    for i in 0..n1 {
        let pos = sa[i] as usize;
        let mut diff = false;
        if prev == EMPTY {
            diff = true;
        } else {
            let prev_u = prev as usize;
            let mut d = 0usize;
            loop {
                let p_end = pos + d == n;
                let q_end = prev_u + d == n;
                if p_end != q_end
                    || (!p_end
                        && (s[pos + d] != s[prev_u + d]
                            || types.get(pos + d) != types.get(prev_u + d)))
                {
                    diff = true;
                    break;
                }
                if d > 0 && (p_end || (is_lms(&types, pos + d) && is_lms(&types, prev_u + d))) {
                    break;
                }
                d += 1;
            }
        }
        if diff {
            name += 1;
            prev = pos as u32;
        }
        sa[n1 + (pos >> 1)] = name - 1;
    }

    let mut s1 = Vec::with_capacity(n1);
    for &v in &sa[n1..=n] {
        if v != EMPTY {
            s1.push(v);
        }
    }
    debug_assert_eq!(s1.len(), n1);

    let mut sa1 = vec![0u32; n1 + 1];
    if (name as usize) < n1 {
        sais_u32(&s1, name as usize, &mut sa1);
    } else {
        sa1[0] = n1 as u32;
        for (idx, &sym) in s1.iter().enumerate() {
            sa1[sym as usize + 1] = idx as u32;
        }
    }

    let mut lms_pos = Vec::with_capacity(n1);
    for i in 1..n {
        if is_lms(&types, i) {
            lms_pos.push(i as u32);
        }
    }
    lms_pos.push(n as u32);

    sa.fill(EMPTY);
    get_buckets(&counts, &mut bkt, true);
    sa[0] = n as u32;
    for i in (1..=n1).rev() {
        let p = lms_pos[sa1[i] as usize];
        if p as usize != n {
            let c = s[p as usize] as usize;
            bkt[c] -= 1;
            sa[bkt[c] as usize] = p;
        }
    }
    induce_l_u32(s, sa, &types, &counts, &mut bkt);
    induce_s_u32(s, sa, &types, &counts, &mut bkt);
}

#[inline]
fn induce_l_u32(s: &[u32], sa: &mut [u32], types: &BitVec, counts: &[u32], bkt: &mut [u32]) {
    get_buckets(counts, bkt, false);
    for i in 0..=s.len() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if !types.get(j) {
                let c = s[j] as usize;
                sa[bkt[c] as usize] = j as u32;
                bkt[c] += 1;
            }
        }
    }
}

#[inline]
fn induce_s_u32(s: &[u32], sa: &mut [u32], types: &BitVec, counts: &[u32], bkt: &mut [u32]) {
    get_buckets(counts, bkt, true);
    for i in (0..=s.len()).rev() {
        let v = sa[i];
        if v != EMPTY && v > 0 {
            let j = v as usize - 1;
            if types.get(j) {
                let c = s[j] as usize;
                bkt[c] -= 1;
                sa[bkt[c] as usize] = j as u32;
            }
        }
    }
}

/// Sentinel BWT producing `n` bytes, `pid` (`SA[pid] == 0`), and `k - 1` interior checkpoints
/// (`k = CKPT_LARGE` for `n >= CKPT_THRESH`, else `k = 1`).
pub fn bwt_forward(input: &[u8]) -> (Vec<u8>, u32, Vec<u32>) {
    let n = input.len();
    let mut sa = vec![0u32; n + 1];
    sais_u8(input, &mut sa);

    let k = if n >= CKPT_THRESH { CKPT_LARGE } else { 1 };
    let mut targets = vec![0u32; k - 1];
    for (i, t) in targets.iter_mut().enumerate() {
        *t = (((i + 1) * n) / k) as u32;
    }
    let mut ckpts = vec![0u32; k - 1];
    let mut bwt = Vec::with_capacity(n);
    let mut pid = 0u32;
    for (r, &pos) in sa.iter().enumerate() {
        if pos == 0 {
            pid = r as u32;
        } else {
            bwt.push(input[pos as usize - 1]);
            if !targets.is_empty() {
                for (i, &t) in targets.iter().enumerate() {
                    if pos == t {
                        ckpts[i] = r as u32;
                    }
                }
            }
        }
    }
    (bwt, pid, ckpts)
}

/// 1-way (`< 64 KiB`) or 32-way parallel-ILP (`>= 64 KiB`) checkpointed inverse BWT.
pub fn bwt_inverse(bwt: &[u8], pid: u32, ckpts: &[u32]) -> Result<Vec<u8>, String> {
    let n = bwt.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let pid_u = pid as usize;
    if pid_u == 0 || pid_u > n {
        return Err("bwt_cm invalid primary index".to_string());
    }
    let want_ckpts = if n >= CKPT_THRESH { CKPT_LARGE - 1 } else { 0 };
    if ckpts.len() != want_ckpts {
        return Err("bwt_cm checkpoint count mismatch".to_string());
    }
    for &c in ckpts {
        if c as usize > n {
            return Err("bwt_cm invalid checkpoint index".to_string());
        }
    }

    let hist = hist256(bwt);
    let mut base = [0u32; 256];
    let mut sum = 1u32; // row 0 is virtual end sentinel
    for (b, &cnt) in hist.iter().enumerate() {
        base[b] = sum;
        sum += cnt;
    }

    let mut lf = vec![0u32; n + 1];
    for (i, &b) in bwt[..pid_u].iter().enumerate() {
        let next = base[b as usize];
        base[b as usize] = next + 1;
        lf[i] = (next << 8) | b as u32;
    }
    for (i, &b) in bwt[pid_u..].iter().enumerate() {
        let next = base[b as usize];
        base[b as usize] = next + 1;
        lf[pid_u + 1 + i] = (next << 8) | b as u32;
    }

    let mut out = vec![0u8; n];
    if want_ckpts == 0 {
        let mut r = 0usize;
        for pos in (0..n).rev() {
            let entry = lf[r];
            out[pos] = entry as u8;
            r = (entry >> 8) as usize;
        }
        if r != pid_u {
            return Err("bwt_cm primary index check failed".to_string());
        }
        return Ok(out);
    }

    let mut starts = [0usize; CKPT_LARGE + 1];
    let mut cur = [0usize; CKPT_LARGE];
    let mut end_r = [0usize; CKPT_LARGE];
    let mut pos = [0usize; CKPT_LARGE];
    for (k, s) in starts.iter_mut().enumerate() {
        *s = (k * n) / CKPT_LARGE;
    }
    end_r[0] = pid_u;
    for k in 1..CKPT_LARGE {
        end_r[k] = ckpts[k - 1] as usize;
    }
    for k in 0..CKPT_LARGE - 1 {
        cur[k] = ckpts[k] as usize;
        pos[k] = starts[k + 1];
    }
    cur[CKPT_LARGE - 1] = 0;
    pos[CKPT_LARGE - 1] = n;

    let min_steps = (0..CKPT_LARGE)
        .map(|k| starts[k + 1] - starts[k])
        .min()
        .unwrap();
    for _ in 0..min_steps {
        for base_k in (0..CKPT_LARGE).step_by(8) {
            let e0 = lf[cur[base_k]];
            let e1 = lf[cur[base_k + 1]];
            let e2 = lf[cur[base_k + 2]];
            let e3 = lf[cur[base_k + 3]];
            let e4 = lf[cur[base_k + 4]];
            let e5 = lf[cur[base_k + 5]];
            let e6 = lf[cur[base_k + 6]];
            let e7 = lf[cur[base_k + 7]];
            pos[base_k] -= 1; out[pos[base_k]] = e0 as u8; cur[base_k] = (e0 >> 8) as usize;
            pos[base_k + 1] -= 1; out[pos[base_k + 1]] = e1 as u8; cur[base_k + 1] = (e1 >> 8) as usize;
            pos[base_k + 2] -= 1; out[pos[base_k + 2]] = e2 as u8; cur[base_k + 2] = (e2 >> 8) as usize;
            pos[base_k + 3] -= 1; out[pos[base_k + 3]] = e3 as u8; cur[base_k + 3] = (e3 >> 8) as usize;
            pos[base_k + 4] -= 1; out[pos[base_k + 4]] = e4 as u8; cur[base_k + 4] = (e4 >> 8) as usize;
            pos[base_k + 5] -= 1; out[pos[base_k + 5]] = e5 as u8; cur[base_k + 5] = (e5 >> 8) as usize;
            pos[base_k + 6] -= 1; out[pos[base_k + 6]] = e6 as u8; cur[base_k + 6] = (e6 >> 8) as usize;
            pos[base_k + 7] -= 1; out[pos[base_k + 7]] = e7 as u8; cur[base_k + 7] = (e7 >> 8) as usize;
        }
    }
    for k in 0..CKPT_LARGE {
        while pos[k] > starts[k] {
            let e = lf[cur[k]];
            pos[k] -= 1;
            out[pos[k]] = e as u8;
            cur[k] = (e >> 8) as usize;
        }
        if cur[k] != end_r[k] {
            return Err("bwt_cm checkpoint integrity check failed".to_string());
        }
    }
    Ok(out)
}

// ---------- Division-free 4096-sum EMA16 RLE0/MTF-0 Range Coder ----------

#[inline(always)]
fn rank_to_cls(r: usize) -> usize {
    match r {
        1..=8 => r + 1,
        9..=11 => 9,
        12..=15 => 10,
        16..=23 => 11,
        24..=31 => 12,
        32..=63 => 13,
        64..=127 => 14,
        _ => 15,
    }
}

/// Exact power-of-2 sum (`4096`) adaptive 16-symbol probability row with fast warmup.
/// Every element stays `>= 1` forever with zero integer divisions.
#[derive(Clone, Copy)]
struct Ema16 {
    p: [u16; NCLS],
    cnt: u8,
}

impl Ema16 {
    const fn new() -> Self {
        Self {
            p: PRIOR_EMA,
            cnt: 0,
        }
    }

    #[inline(always)]
    fn update(&mut self, sym: usize, max_sh: u32) {
        let sh = (self.cnt as u32 + 1).min(max_sh);
        if self.cnt < 15 {
            self.cnt += 1;
        }
        let mut removed = 0u16;
        for v in &mut self.p {
            let d = (*v - 1) >> sh;
            *v -= d;
            removed += d;
        }
        self.p[sym] += removed;
    }
}

struct EmaModel {
    e_bf: Box<[Ema16; 256 * 4]>,
    e_bs: Box<[Ema16; 256]>,
    e_pr: Box<[Ema16; NCLS * 8]>,
    e_pa: Box<[Ema16; 256 * 2]>,
    e_o2: Box<[Ema16; 1024]>,
    e_ru: [Ema16; 8],
    e_bpr: Box<[Ema16; 256 * 8]>,
    off_p: Box<[u16; NCLS * 128]>,
    off_bp: Box<[u16; 256 * 128]>,
    prev_c: usize,
    prev_b: usize,
    prev_nz_rc: usize,
    run_pos: usize,
    pair_ctx: usize,
    tri_ctx: usize,
}

impl EmaModel {
    fn new() -> Box<Self> {
        Box::new(Self {
            e_bf: Box::new([Ema16::new(); 256 * 4]),
            e_bs: Box::new([Ema16::new(); 256]),
            e_pr: Box::new([Ema16::new(); NCLS * 8]),
            e_pa: Box::new([Ema16::new(); 256 * 2]),
            e_o2: Box::new([Ema16::new(); 1024]),
            e_ru: [Ema16::new(); 8],
            e_bpr: Box::new([Ema16::new(); 256 * 8]),
            off_p: Box::new([2048; NCLS * 128]),
            off_bp: Box::new([2048; 256 * 128]),
            prev_c: 0,
            prev_b: 0,
            prev_nz_rc: 1,
            run_pos: 0,
            pair_ctx: 0,
            tri_ctx: 0,
        })
    }

    #[inline(always)]
    fn mix(&self, out: &mut [u16; NCLS]) -> (usize, usize, usize, usize, usize) {
        let ir = self.run_pos.min(7);
        let ir4 = self.run_pos.min(3);
        let ibf = (self.prev_b << 2) | ir4;
        let ipr = (self.prev_c << 3) | ir;
        let ipa = (self.pair_ctx << 1) | usize::from(self.run_pos > 0);
        let ibp = (self.prev_b << 3) | self.prev_nz_rc;
        let bf = &self.e_bf[ibf].p;
        let bs = &self.e_bs[self.prev_b].p;
        let pr = &self.e_pr[ipr].p;
        let pa = &self.e_pa[ipa].p;
        let o2 = &self.e_o2[self.tri_ctx].p;
        let ru = &self.e_ru[ir].p;
        let bp = &self.e_bpr[ibp].p;
        // Weight sum = 2+1+1+1+1+1+1 = 8 -> total = 8 * 4096 = 32768 = 1 << 15.
        for c in 0..NCLS {
            out[c] = (bf[c] * 2) + bs[c] + pr[c] + pa[c] + o2[c] + ru[c] + bp[c];
        }
        (ibf, ipr, ipa, ibp, ir)
    }

    #[inline(always)]
    fn update_tok(&mut self, tok: usize, ibf: usize, ipr: usize, ipa: usize, ibp: usize, ir: usize) {
        self.e_bf[ibf].update(tok, 3);
        self.e_bs[self.prev_b].update(tok, 5);
        self.e_pr[ipr].update(tok, 3);
        self.e_pa[ipa].update(tok, 3);
        self.e_o2[self.tri_ctx].update(tok, 3);
        self.e_ru[ir].update(tok, 5);
        self.e_bpr[ibp].update(tok, 5);
        self.prev_c = tok;
    }

    #[inline(always)]
    fn step_nonzero(&mut self, b: u8, r: usize, mtf: &[u8; 256]) {
        let m0 = mtf[0] as usize;
        let m1 = mtf[1] as usize;
        let m2 = mtf[2] as usize;
        self.pair_ctx = (m0.wrapping_mul(31) ^ m1) & 255;
        self.tri_ctx = (m0.wrapping_mul(131) ^ m1.wrapping_mul(31) ^ m2) & 1023;
        self.prev_b = b as usize;
        self.prev_nz_rc = r.min(7);
        self.run_pos = 0;
    }

    #[inline(always)]
    fn update_off_prob(&mut self, i0: usize, i1: usize, bit: bool) {
        let p0 = self.off_p[i0] as i32;
        self.off_p[i0] = (p0 + if bit { (PROB_SCALE - p0) >> 4 } else { -(p0 >> 4) })
            .clamp(1, PROB_SCALE - 1) as u16;
        let p1 = self.off_bp[i1] as i32;
        self.off_bp[i1] = (p1 + if bit { (PROB_SCALE - p1) >> 4 } else { -(p1 >> 4) })
            .clamp(1, PROB_SCALE - 1) as u16;
    }
}

fn init_mtf(present: &[u8; 32], alpha: usize) -> Result<[u8; 256], String> {
    let mut mtf = [0u8; 256];
    let mut len = 0usize;
    for b in 0..256 {
        if (present[b >> 3] >> (b & 7)) & 1 != 0 {
            mtf[len] = b as u8;
            len += 1;
        }
    }
    if len != alpha {
        return Err("bwt_cm alphabet bitmap mismatch".to_string());
    }
    Ok(mtf)
}

fn ema_encode_bwt(bwt: &[u8], present: &[u8; 32], alpha: usize) -> Vec<u8> {
    let mut mtf = init_mtf(present, alpha).expect("valid present bitmap");
    let mut pos = [0u8; 256];
    for (idx, &b) in mtf[..alpha].iter().enumerate() {
        pos[b as usize] = idx as u8;
    }

    let mut rc = RcEnc::with_capacity(bwt.len() / 2 + 64);
    let mut model = EmaModel::new();
    let mut mix_buf = [0u16; NCLS];
    let mut zrun = 0usize;

    let flush_zrun = |zrun: &mut usize, model: &mut EmaModel, rc: &mut RcEnc, mix_buf: &mut [u16; NCLS]| {
        let mut n = *zrun;
        *zrun = 0;
        while n > 0 {
            n -= 1;
            let tok = n & 1; // bijective RUNA=0, RUNB=1
            n >>= 1;
            let (ibf, ipr, ipa, ibp, ir) = model.mix(mix_buf);
            let mut cum = 0u32;
            for &w in &mix_buf[..tok] {
                cum += w as u32;
            }
            rc.encode_sym_p2(cum, mix_buf[tok] as u32, 15);
            model.update_tok(tok, ibf, ipr, ipa, ibp, ir);
            model.run_pos = (model.run_pos + 1).min(7);
        }
    };

    for &b in bwt {
        let r = pos[b as usize] as usize;
        if r == 0 {
            zrun += 1;
            continue;
        }
        if zrun > 0 {
            flush_zrun(&mut zrun, &mut model, &mut rc, &mut mix_buf);
        }
        let tok = rank_to_cls(r);
        let (ibf, ipr, ipa, ibp, ir) = model.mix(&mut mix_buf);
        let mut cum = 0u32;
        for &w in &mix_buf[..tok] {
            cum += w as u32;
        }
        rc.encode_sym_p2(cum, mix_buf[tok] as u32, 15);
        model.update_tok(tok, ibf, ipr, ipa, ibp, ir);

        let bits = CLS_BITS[tok];
        if bits > 0 {
            let off = r - CLS_BASE[tok];
            let mut node = 1usize;
            for bi in (0..bits).rev() {
                let bit = ((off >> bi) & 1) != 0;
                let i0 = (tok << 7) | node;
                let i1 = (model.prev_b << 7) | node;
                let p = ((model.off_p[i0] as u32 + model.off_bp[i1] as u32) >> 1)
                    .clamp(1, (PROB_SCALE - 1) as u32);
                rc.encode_bit(bit, p);
                model.update_off_prob(i0, i1, bit);
                node = (node << 1) | bit as usize;
            }
        }
        for j in (0..r).rev() {
            let sym = mtf[j];
            mtf[j + 1] = sym;
            pos[sym as usize] = (j + 1) as u8;
        }
        mtf[0] = b;
        pos[b as usize] = 0;
        model.step_nonzero(b, r, &mtf);
    }
    if zrun > 0 {
        flush_zrun(&mut zrun, &mut model, &mut rc, &mut mix_buf);
    }

    rc.finish()
}

fn ema_decode_bwt(src: &[u8], out_len: usize, present: &[u8; 32], alpha: usize) -> Result<Vec<u8>, String> {
    if !(2..=256).contains(&alpha) {
        return Err("bwt_cm invalid alphabet size".to_string());
    }
    let mut mtf = init_mtf(present, alpha)?;
    let mut rc = RcDec::new(src)?;
    let mut model = EmaModel::new();
    let mut mix_buf = [0u16; NCLS];
    let mut bwt = Vec::with_capacity(out_len.min(src.len().saturating_mul(64).max(64 * 1024)));

    let mut run_pow = 0u32;
    let mut run_acc = 0usize;

    while bwt.len() + run_acc < out_len {
        let (ibf, ipr, ipa, ibp, ir) = model.mix(&mut mix_buf);
        let (r_step, tgt) = rc.target_p2(15);
        let mut cum = 0u32;
        let mut tok = NCLS - 1;
        for (c, &w) in mix_buf.iter().enumerate() {
            let next = cum + w as u32;
            if tgt < next {
                tok = c;
                break;
            }
            cum = next;
        }
        rc.consume(r_step, cum, mix_buf[tok] as u32);
        if rc.overread > 4 {
            return Err("bwt_cm range stream truncated".to_string());
        }
        model.update_tok(tok, ibf, ipr, ipa, ibp, ir);

        if tok < 2 {
            if run_pow >= 24 {
                return Err("bwt_cm zero-run exponent overflow".to_string());
            }
            let inc = (tok + 1) << run_pow;
            run_acc = run_acc
                .checked_add(inc)
                .filter(|&s| bwt.len() + s <= out_len)
                .ok_or_else(|| "bwt_cm zero-run exceeds block length".to_string())?;
            run_pow += 1;
            model.run_pos = (model.run_pos + 1).min(7);
            continue;
        }

        if run_acc > 0 {
            bwt.resize(bwt.len() + run_acc, mtf[0]);
            run_acc = 0;
            run_pow = 0;
        }
        let bits = CLS_BITS[tok];
        let mut off = 0usize;
        if bits > 0 {
            let mut node = 1usize;
            for _ in 0..bits {
                let i0 = (tok << 7) | node;
                let i1 = (model.prev_b << 7) | node;
                let p = ((model.off_p[i0] as u32 + model.off_bp[i1] as u32) >> 1)
                    .clamp(1, (PROB_SCALE - 1) as u32);
                let bit = rc.decode_bit(p);
                model.update_off_prob(i0, i1, bit);
                node = (node << 1) | bit as usize;
                off = (off << 1) | bit as usize;
            }
            if rc.overread > 4 {
                return Err("bwt_cm range stream truncated".to_string());
            }
        }
        let r = CLS_BASE[tok] + off;
        if r >= alpha {
            return Err("bwt_cm decoded rank out of alphabet bounds".to_string());
        }
        let b = mtf[r];
        mtf.copy_within(0..r, 1);
        mtf[0] = b;
        bwt.push(b);
        model.step_nonzero(b, r, &mtf);
    }

    if run_acc > 0 {
        bwt.resize(bwt.len() + run_acc, mtf[0]);
    }
    if bwt.len() != out_len {
        return Err("bwt_cm decoded BWT length mismatch".to_string());
    }
    rc.finish()?;
    Ok(bwt)
}

// ---------- block codec & public API ----------

#[inline]
fn hist256(data: &[u8]) -> [u32; 256] {
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        h0[c[0] as usize] += 1;
        h1[c[1] as usize] += 1;
        h2[c[2] as usize] += 1;
        h3[c[3] as usize] += 1;
    }
    for &b in chunks.remainder() {
        h0[b as usize] += 1;
    }
    let mut out = [0u32; 256];
    for i in 0..256 {
        out[i] = h0[i] + h1[i] + h2[i] + h3[i];
    }
    out
}

fn encode_bwt_stage(
    raw_len: usize,
    use_lzp: bool,
    esc: u8,
    stage: &[u8],
    stage_hist: &[u32; 256],
) -> Vec<u8> {
    let mut present = [0u8; 32];
    let mut alpha = 0usize;
    for (b, &cnt) in stage_hist.iter().enumerate() {
        if cnt > 0 {
            present[b >> 3] |= 1u8 << (b & 7);
            alpha += 1;
        }
    }
    let mut blk = Vec::with_capacity(stage.len() / 2 + 128);
    if alpha == 1 {
        blk.push(BLK_RLE | if use_lzp { FLAG_LZP } else { 0 });
        write_varint(&mut blk, raw_len as u64);
        if use_lzp {
            blk.push(esc);
            write_varint(&mut blk, stage.len() as u64);
        }
        blk.push(stage[0]);
        return blk;
    }

    let (bwt, pid, ckpts) = bwt_forward(stage);
    let rc_bytes = ema_encode_bwt(&bwt, &present, alpha);
    blk.push(BLK_BWT_EMA | if use_lzp { FLAG_LZP } else { 0 });
    write_varint(&mut blk, raw_len as u64);
    if use_lzp {
        blk.push(esc);
        write_varint(&mut blk, stage.len() as u64);
    }
    write_varint(&mut blk, pid as u64);
    for &c in &ckpts {
        write_varint(&mut blk, c as u64);
    }
    blk.extend_from_slice(&present);
    write_varint(&mut blk, rc_bytes.len() as u64);
    blk.extend_from_slice(&rc_bytes);
    blk
}

fn encode_block(block: &[u8], out: &mut Vec<u8>) {
    if block.len() <= 64 {
        out.push(BLK_RAW);
        write_varint(out, block.len() as u64);
        out.extend_from_slice(block);
        return;
    }
    let hist = hist256(block);
    if hist.iter().filter(|&&c| c > 0).count() == 1 {
        out.push(BLK_RLE);
        write_varint(out, block.len() as u64);
        out.push(block[0]);
        return;
    }

    let lzp_res = lzp_encode(block, &hist, LZP_MIN_MATCH);
    let mut best = match &lzp_res {
        Some((esc, buf)) => {
            let sh = hist256(buf);
            let cand = encode_bwt_stage(block.len(), true, *esc, buf, &sh);
            // Extreme LZP collapse (>90%) can hurt BWT RUNA/RUNB on highly repetitive structured files.
            if buf.len() * 10 < block.len() {
                let raw_cand = encode_bwt_stage(block.len(), false, 0, block, &hist);
                if raw_cand.len() < cand.len() { raw_cand } else { cand }
            } else {
                cand
            }
        }
        None => encode_bwt_stage(block.len(), false, 0, block, &hist),
    };

    if best.len() < block.len() {
        out.append(&mut best);
    } else {
        out.push(BLK_RAW);
        write_varint(out, block.len() as u64);
        out.extend_from_slice(block);
    }
}

fn block_size_for_level(level: u8) -> usize {
    match level {
        0..=6 => 1024 * 1024,
        7..=8 => 2 * 1024 * 1024,
        _ => MAX_BLOCK_SIZE,
    }
}

/// Compresses `input` into a standalone `bwt_cm` payload (without outer frame `raw_len` varint).
/// Returns `None` if `input` is empty or does not shrink strictly below `input.len()`.
pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    if input.is_empty() {
        return None;
    }
    let bsize = block_size_for_level(level);
    let mut out = Vec::with_capacity(input.len() / 2 + 64);
    out.push(VERSION);
    write_varint(&mut out, input.len().div_ceil(bsize) as u64);

    for chunk in input.chunks(bsize) {
        encode_block(chunk, &mut out);
    }

    if out.len() < input.len() {
        Some(out)
    } else {
        None
    }
}

/// Decompresses a `bwt_cm` payload with strict bounds, canonical-varint, and checkpoint checks.
pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if payload.is_empty() {
        return Err("empty bwt_cm payload".to_string());
    }
    if payload[0] != VERSION {
        return Err(format!("unsupported bwt_cm version {}", payload[0]));
    }
    let mut pos = 1usize;
    let nblocks = read_len(payload, &mut pos)?;
    if nblocks == 0 || nblocks > expected_len.max(1) {
        return Err("invalid bwt_cm block count".to_string());
    }

    let mut out = Vec::with_capacity(expected_len.min(payload.len().saturating_mul(32).max(64 * 1024)));
    for _ in 0..nblocks {
        let tag = *payload
            .get(pos)
            .ok_or_else(|| "truncated bwt_cm block tag".to_string())?;
        pos += 1;
        let kind = tag & 0x03;
        let use_lzp = (tag & FLAG_LZP) != 0;
        if tag & !0x07 != 0 {
            return Err(format!("unknown bwt_cm block flags 0x{tag:02x}"));
        }

        let raw_len = read_len(payload, &mut pos)?;
        if raw_len > MAX_BLOCK_SIZE {
            return Err("bwt_cm block exceeds MAX_BLOCK_SIZE".to_string());
        }
        let rem = expected_len.saturating_sub(out.len());
        if raw_len > rem {
            return Err("bwt_cm block exceeds expected output length".to_string());
        }

        match kind {
            BLK_RAW => {
                if use_lzp {
                    return Err("invalid lzp flag on raw bwt_cm block".to_string());
                }
                let end = pos
                    .checked_add(raw_len)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated raw bwt_cm block".to_string())?;
                out.extend_from_slice(&payload[pos..end]);
                pos = end;
            }
            BLK_RLE => {
                let (esc, stage_len) = if use_lzp {
                    let e = *payload
                        .get(pos)
                        .ok_or_else(|| "truncated bwt_cm rle lzp esc".to_string())?;
                    pos += 1;
                    let sl = read_len(payload, &mut pos)?;
                    if sl > MAX_BLOCK_SIZE {
                        return Err("bwt_cm rle lzp stage exceeds MAX_BLOCK_SIZE".to_string());
                    }
                    (e, sl)
                } else {
                    (0u8, raw_len)
                };
                let byte = *payload
                    .get(pos)
                    .ok_or_else(|| "truncated bwt_cm rle byte".to_string())?;
                pos += 1;
                if use_lzp {
                    let stage = vec![byte; stage_len];
                    let decoded = lzp_decode(&stage, esc, raw_len, LZP_MIN_MATCH)?;
                    out.extend_from_slice(&decoded);
                } else {
                    out.resize(out.len() + raw_len, byte);
                }
            }
            BLK_BWT_EMA => {
                let (esc, stage_len) = if use_lzp {
                    let e = *payload
                        .get(pos)
                        .ok_or_else(|| "truncated bwt_cm lzp esc".to_string())?;
                    pos += 1;
                    let sl = read_len(payload, &mut pos)?;
                    if sl == 0 || sl > MAX_BLOCK_SIZE {
                        return Err("bwt_cm lzp stage length out of range".to_string());
                    }
                    (e, sl)
                } else {
                    (0u8, raw_len)
                };
                if stage_len == 0 {
                    return Err("empty bwt_cm block".to_string());
                }
                let pid = u32::try_from(read_varint(payload, &mut pos)?)
                    .map_err(|_| "bwt_cm pid overflow".to_string())?;
                let n_ckpts = if stage_len >= CKPT_THRESH { CKPT_LARGE - 1 } else { 0 };
                let mut ckpts = Vec::with_capacity(n_ckpts);
                for _ in 0..n_ckpts {
                    let c = u32::try_from(read_varint(payload, &mut pos)?)
                        .map_err(|_| "bwt_cm checkpoint overflow".to_string())?;
                    ckpts.push(c);
                }
                let p_end = pos
                    .checked_add(32)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated bwt_cm alphabet bitmap".to_string())?;
                let mut present = [0u8; 32];
                present.copy_from_slice(&payload[pos..p_end]);
                pos = p_end;
                let alpha: usize = present.iter().map(|b| b.count_ones() as usize).sum();
                let rc_len = read_len(payload, &mut pos)?;
                let rc_end = pos
                    .checked_add(rc_len)
                    .filter(|&e| e <= payload.len())
                    .ok_or_else(|| "truncated bwt_cm range payload".to_string())?;
                let rc_slice = &payload[pos..rc_end];
                pos = rc_end;

                let bwt = ema_decode_bwt(rc_slice, stage_len, &present, alpha)?;
                let stage = bwt_inverse(&bwt, pid, &ckpts)?;
                if use_lzp {
                    let decoded = lzp_decode(&stage, esc, raw_len, LZP_MIN_MATCH)?;
                    out.extend_from_slice(&decoded);
                } else {
                    out.extend_from_slice(&stage);
                }
            }
            _ => return Err(format!("unknown bwt_cm block kind {kind}")),
        }
    }

    if pos != payload.len() {
        return Err("trailing bytes in bwt_cm payload".to_string());
    }
    if out.len() != expected_len {
        return Err("bwt_cm decoded length mismatch".to_string());
    }
    Ok(out)
}
