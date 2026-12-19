// ---------------------------------------------------------------------------
// Pure #![no_std] #![forbid(unsafe_code)] BLAKE2b (RFC 7693) & Argon2id (RFC 9106)
// ---------------------------------------------------------------------------
//
// Argon2id is the memory-hard password hash recommended by RFC 9106 and
// OWASP. Prism uses it (format 1.2, header flag `PZM_FLAG_KDF_ARGON2ID`) to
// turn a passphrase into the archive's ChaCha20-Poly1305 key, replacing
// PBKDF2-HMAC-SHA256 for new encrypted archives. Version 0x13 only.

use alloc::vec;
use alloc::vec::Vec;

use crate::IsaError;

const B2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

/// Incremental unkeyed BLAKE2b with an output length of 1..=64 bytes.
pub struct Blake2b {
    h: [u64; 8],
    t: u128,
    buf: [u8; 128],
    buf_len: usize,
    out_len: usize,
}

impl Blake2b {
    pub fn new(out_len: usize) -> Self {
        assert!((1..=64).contains(&out_len), "BLAKE2b output length must be 1..=64");
        let mut h = B2B_IV;
        h[0] ^= 0x0101_0000 ^ out_len as u64;
        Blake2b { h, t: 0, buf: [0; 128], buf_len: 0, out_len }
    }

    fn compress(&mut self, block: &[u8; 128], last: bool) {
        let mut m = [0u64; 16];
        for (i, w) in m.iter_mut().enumerate() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&block[i * 8..i * 8 + 8]);
            *w = u64::from_le_bytes(b);
        }
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&self.h);
        v[8..].copy_from_slice(&B2B_IV);
        v[12] ^= self.t as u64;
        v[13] ^= (self.t >> 64) as u64;
        if last {
            v[14] = !v[14];
        }
        #[inline(always)]
        fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
            v[d] = (v[d] ^ v[a]).rotate_right(32);
            v[c] = v[c].wrapping_add(v[d]);
            v[b] = (v[b] ^ v[c]).rotate_right(24);
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
            v[d] = (v[d] ^ v[a]).rotate_right(16);
            v[c] = v[c].wrapping_add(v[d]);
            v[b] = (v[b] ^ v[c]).rotate_right(63);
        }
        for s in SIGMA.iter() {
            g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for i in 0..8 {
            self.h[i] ^= v[i] ^ v[i + 8];
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            if self.buf_len == 128 {
                // Only compress a full buffer once more input arrives, so the
                // final block is always compressed with the `last` flag.
                self.t += 128;
                let block = self.buf;
                self.compress(&block, false);
                self.buf_len = 0;
            }
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
        }
    }

    pub fn finalize(mut self, out: &mut [u8]) {
        assert_eq!(out.len(), self.out_len);
        self.t += self.buf_len as u128;
        for b in &mut self.buf[self.buf_len..] {
            *b = 0;
        }
        let block = self.buf;
        self.compress(&block, true);
        let mut full = [0u8; 64];
        for (i, w) in self.h.iter().enumerate() {
            full[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        out.copy_from_slice(&full[..self.out_len]);
    }
}

/// One-shot BLAKE2b of `data` into `out` (1..=64 bytes).
pub fn blake2b(out: &mut [u8], data: &[u8]) {
    let mut h = Blake2b::new(out.len());
    h.update(data);
    h.finalize(out);
}

/// Argon2's variable-length hash H' (RFC 9106 section 3.3).
fn blake2b_long(out: &mut [u8], parts: &[&[u8]]) {
    let len = out.len() as u32;
    if out.len() <= 64 {
        let mut h = Blake2b::new(out.len());
        h.update(&len.to_le_bytes());
        for p in parts {
            h.update(p);
        }
        h.finalize(out);
        return;
    }
    let mut v = [0u8; 64];
    let mut h = Blake2b::new(64);
    h.update(&len.to_le_bytes());
    for p in parts {
        h.update(p);
    }
    h.finalize(&mut v);
    out[..32].copy_from_slice(&v[..32]);
    let mut pos = 32;
    while out.len() - pos > 64 {
        let prev = v;
        blake2b(&mut v, &prev);
        out[pos..pos + 32].copy_from_slice(&v[..32]);
        pos += 32;
    }
    let prev = v;
    blake2b(&mut out[pos..], &prev);
}

const BLOCK_WORDS: usize = 128;
type Block = [u64; BLOCK_WORDS];
const SYNC_POINTS: u32 = 4;
const ARGON2_VERSION: u32 = 0x13;
const ARGON2ID: u32 = 2;

#[inline(always)]
fn fblamka(x: u64, y: u64) -> u64 {
    let m = 0xFFFF_FFFFu64;
    x.wrapping_add(y).wrapping_add(2u64.wrapping_mul(x & m).wrapping_mul(y & m))
}

#[inline(always)]
fn gb(v: &mut Block, a: usize, b: usize, c: usize, d: usize) {
    v[a] = fblamka(v[a], v[b]);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = fblamka(v[c], v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = fblamka(v[a], v[b]);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = fblamka(v[c], v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

/// The permutation P applied to 16 words given by index.
#[inline(always)]
fn perm(v: &mut Block, i: [usize; 16]) {
    gb(v, i[0], i[4], i[8], i[12]);
    gb(v, i[1], i[5], i[9], i[13]);
    gb(v, i[2], i[6], i[10], i[14]);
    gb(v, i[3], i[7], i[11], i[15]);
    gb(v, i[0], i[5], i[10], i[15]);
    gb(v, i[1], i[6], i[11], i[12]);
    gb(v, i[2], i[7], i[8], i[13]);
    gb(v, i[3], i[4], i[9], i[14]);
}

/// Compression G: `next = P(prev ^ refb) ^ prev ^ refb` (xored into `next`
/// on passes after the first, as in version 0x13).
fn fill_block(prev: &Block, refb: &Block, next: &mut Block, with_xor: bool) {
    let mut r = [0u64; BLOCK_WORDS];
    for i in 0..BLOCK_WORDS {
        r[i] = prev[i] ^ refb[i];
    }
    let mut tmp = r;
    if with_xor {
        for i in 0..BLOCK_WORDS {
            tmp[i] ^= next[i];
        }
    }
    for row in 0..8 {
        let b = 16 * row;
        perm(&mut r, [b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7, b + 8, b + 9, b + 10, b + 11, b + 12, b + 13, b + 14, b + 15]);
    }
    for col in 0..8 {
        let b = 2 * col;
        perm(
            &mut r,
            [b, b + 1, b + 16, b + 17, b + 32, b + 33, b + 48, b + 49, b + 64, b + 65, b + 80, b + 81, b + 96, b + 97, b + 112, b + 113],
        );
    }
    for i in 0..BLOCK_WORDS {
        next[i] = tmp[i] ^ r[i];
    }
}

fn block_from_bytes(b: &[u8]) -> Block {
    let mut out = [0u64; BLOCK_WORDS];
    for (i, w) in out.iter_mut().enumerate() {
        let mut x = [0u8; 8];
        x.copy_from_slice(&b[i * 8..i * 8 + 8]);
        *w = u64::from_le_bytes(x);
    }
    out
}

/// Argon2id parameters. `m_kib` is memory in KiB (at least `8 * lanes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Argon2Params {
    pub m_kib: u32,
    pub t_cost: u32,
    pub lanes: u32,
}

impl Argon2Params {
    /// Upper bounds a reader accepts from an archive header, so a crafted
    /// header cannot demand unbounded memory or time (the decoder default caps
    /// of `docs/V2-SPEC.md` section 4.1). They are checked before any memory
    /// is allocated or any hashing is done.
    pub const MAX_M_KIB: u32 = 1 << 20; // 1 GiB
    pub const MAX_T_COST: u32 = 16;
    pub const MAX_LANES: u32 = 16;

    pub fn validate(&self) -> Result<(), IsaError> {
        if self.lanes == 0
            || self.lanes > Self::MAX_LANES
            || self.t_cost == 0
            || self.t_cost > Self::MAX_T_COST
            || self.m_kib < 8 * self.lanes
            || self.m_kib > Self::MAX_M_KIB
        {
            return Err(IsaError::CorruptStream("Argon2id parameters out of range"));
        }
        Ok(())
    }
}

/// Argon2id (version 0x13) with optional secret `key` and associated data `ad`.
pub fn argon2id(
    password: &[u8],
    salt: &[u8],
    key: &[u8],
    ad: &[u8],
    params: Argon2Params,
    out: &mut [u8],
) -> Result<(), IsaError> {
    params.validate()?;
    if out.len() < 4 || salt.len() < 8 {
        return Err(IsaError::CorruptStream("Argon2id output or salt too short"));
    }
    let lanes = params.lanes;
    let t_cost = params.t_cost;
    let m_prime = 4 * lanes * (params.m_kib / (4 * lanes));
    let lane_len = (m_prime / lanes) as usize;
    let seg_len = lane_len / SYNC_POINTS as usize;

    let mut h0 = [0u8; 72];
    {
        let mut h = Blake2b::new(64);
        for x in [lanes, out.len() as u32, params.m_kib, t_cost, ARGON2_VERSION, ARGON2ID] {
            h.update(&x.to_le_bytes());
        }
        for part in [password, salt, key, ad] {
            h.update(&(part.len() as u32).to_le_bytes());
            h.update(part);
        }
        h.finalize(&mut h0[..64]);
    }

    let mut mem: Vec<Block> = vec![[0u64; BLOCK_WORDS]; m_prime as usize];
    let mut tmp = [0u8; 1024];
    for l in 0..lanes {
        for j in 0..2u32 {
            h0[64..68].copy_from_slice(&j.to_le_bytes());
            h0[68..72].copy_from_slice(&l.to_le_bytes());
            blake2b_long(&mut tmp, &[&h0]);
            mem[l as usize * lane_len + j as usize] = block_from_bytes(&tmp);
        }
    }

    let zero: Block = [0u64; BLOCK_WORDS];
    for pass in 0..t_cost {
        for slice in 0..SYNC_POINTS {
            for lane in 0..lanes {
                let independent = pass == 0 && slice < SYNC_POINTS / 2;
                let mut input: Block = [0u64; BLOCK_WORDS];
                let mut addresses: Block = [0u64; BLOCK_WORDS];
                if independent {
                    input[0] = pass as u64;
                    input[1] = lane as u64;
                    input[2] = slice as u64;
                    input[3] = m_prime as u64;
                    input[4] = t_cost as u64;
                    input[5] = ARGON2ID as u64;
                }
                let next_addresses = |input: &mut Block, addresses: &mut Block| {
                    input[6] += 1;
                    let mut a = [0u64; BLOCK_WORDS];
                    fill_block(&zero, input, &mut a, false);
                    let a2 = a;
                    fill_block(&zero, &a2, &mut a, false);
                    *addresses = a;
                };
                let mut start = 0usize;
                if pass == 0 && slice == 0 {
                    start = 2;
                    if independent {
                        next_addresses(&mut input, &mut addresses);
                    }
                }
                let lane_base = lane as usize * lane_len;
                for i in start..seg_len {
                    let col = slice as usize * seg_len + i;
                    let cur = lane_base + col;
                    let prev = if col == 0 { lane_base + lane_len - 1 } else { cur - 1 };
                    let rand = if independent {
                        if i % BLOCK_WORDS == 0 {
                            next_addresses(&mut input, &mut addresses);
                        }
                        addresses[i % BLOCK_WORDS]
                    } else {
                        mem[prev][0]
                    };
                    let mut ref_lane = ((rand >> 32) % lanes as u64) as u32;
                    if pass == 0 && slice == 0 {
                        ref_lane = lane;
                    }
                    let same_lane = ref_lane == lane;
                    let j1 = rand & 0xFFFF_FFFF;
                    let area: u64 = if pass == 0 {
                        if slice == 0 {
                            (i - 1) as u64
                        } else if same_lane {
                            (slice as usize * seg_len + i - 1) as u64
                        } else {
                            (slice as usize * seg_len) as u64 - if i == 0 { 1 } else { 0 }
                        }
                    } else if same_lane {
                        (lane_len - seg_len + i - 1) as u64
                    } else {
                        (lane_len - seg_len) as u64 - if i == 0 { 1 } else { 0 }
                    };
                    let rel = (j1 * j1) >> 32;
                    let rel = area - 1 - ((area * rel) >> 32);
                    let start_pos = if pass != 0 && slice != SYNC_POINTS - 1 {
                        (slice as usize + 1) * seg_len
                    } else {
                        0
                    };
                    let abs = (start_pos + rel as usize) % lane_len;
                    let ref_idx = ref_lane as usize * lane_len + abs;
                    let prev_b = mem[prev];
                    let ref_b = mem[ref_idx];
                    fill_block(&prev_b, &ref_b, &mut mem[cur], pass != 0);
                }
            }
        }
    }

    let mut c = mem[lane_len - 1];
    for l in 1..lanes as usize {
        let last = &mem[l * lane_len + lane_len - 1];
        for k in 0..BLOCK_WORDS {
            c[k] ^= last[k];
        }
    }
    let mut cb = [0u8; 1024];
    for (k, w) in c.iter().enumerate() {
        cb[k * 8..k * 8 + 8].copy_from_slice(&w.to_le_bytes());
    }
    blake2b_long(out, &[&cb]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hx(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn blake2b_rfc7693_abc() {
        let mut out = [0u8; 64];
        blake2b(&mut out, b"abc");
        assert_eq!(
            out.to_vec(),
            hx("ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923")
        );
        let mut e = [0u8; 64];
        blake2b(&mut e, b"");
        assert_eq!(
            e.to_vec(),
            hx("786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce")
        );
    }

    #[test]
    fn argon2id_rfc9106_vector() {
        // RFC 9106 section 5.3.
        let mut out = [0u8; 32];
        argon2id(&[1u8; 32], &[2u8; 16], &[3u8; 8], &[4u8; 12], Argon2Params { m_kib: 32, t_cost: 3, lanes: 4 }, &mut out).unwrap();
        assert_eq!(out.to_vec(), hx("0d640df58d78766c08c037a34a8b53c9d01ef0452d75b65eb52520e96b01e659"));
    }

    #[test]
    fn argon2id_rejects_bad_params() {
        let mut out = [0u8; 32];
        for p in [
            Argon2Params { m_kib: 7, t_cost: 1, lanes: 1 },
            Argon2Params { m_kib: 64, t_cost: 0, lanes: 1 },
            Argon2Params { m_kib: 64, t_cost: 1, lanes: 0 },
            Argon2Params { m_kib: Argon2Params::MAX_M_KIB + 1, t_cost: 1, lanes: 1 },
        ] {
            assert!(argon2id(b"pw", &[0u8; 16], &[], &[], p, &mut out).is_err());
        }
    }
}
