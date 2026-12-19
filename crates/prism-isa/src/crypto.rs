#![forbid(unsafe_code)]

use alloc::vec::Vec;
use crate::{IsaError, Sha256};

// ---------------------------------------------------------------------------
// Pure #![no_std] #![forbid(unsafe_code)] HMAC-SHA256 & PBKDF2-HMAC-SHA256
// ---------------------------------------------------------------------------

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let kh = crate::sha256(key);
        k_block[..32].copy_from_slice(&kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    outer.finalize()
}

/// Derive a 256-bit AEAD master key from `passphrase` and a 16-byte archive `salt`
/// using RFC 8018 PBKDF2-HMAC-SHA256 (`iterations = 32_768` by default; see
/// [`crate::PZM_PBKDF2_ITERS`]).
///
/// WARNING: `iterations == 0` is silently coerced to 1 for compatibility. Callers must
/// never rely on that coercion for security — pass an explicit, vetted count.
pub fn pbkdf2_hmac_sha256(passphrase: &[u8], salt: &[u8; 16], iterations: u32) -> [u8; 32] {
    pbkdf2_hmac_sha256_salt(passphrase, salt, iterations)
}

/// [`pbkdf2_hmac_sha256`] generalized to an arbitrary-length salt (RFC 8018 block index 1,
/// `INT_32_BE(1)`). The v1 archive format stores exactly 16 salt bytes, so production
/// callers should keep using the 16-byte wrapper; this form exists so the construction
/// can be verified against published PBKDF2-HMAC-SHA256 vectors with other salt lengths
/// and so a future format version can adopt a longer salt without changing the KDF.
pub fn pbkdf2_hmac_sha256_salt(passphrase: &[u8], salt: &[u8], iterations: u32) -> [u8; 32] {
    let iters = iterations.max(1);
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1u32.to_be_bytes());

    let mut u = hmac_sha256(passphrase, &salt_block);
    let mut out = u;
    for _ in 1..iters {
        u = hmac_sha256(passphrase, &u);
        for k in 0..32 {
            out[k] ^= u[k];
        }
    }
    out
}

/// **TEST-ONLY / deprecated for production use.** Deterministic 16-byte "salt" derived
/// by HMAC-SHA256 under a public, hardcoded label key over caller-supplied seed material.
///
/// This provides *no* salt uniqueness unless the caller supplies unique, secret,
/// high-entropy seed material — which archive paths and file counts are not. Reusing a
/// salt with the same passphrase reproduces the same PBKDF2 key, and because AEAD nonces
/// are derived deterministically from the frame id (see [`frame_nonce`]), the same key +
/// nonce pair then repeats across archives: ChaCha20 keystream reuse and Poly1305
/// one-time-key reuse (see `SECURITY.md`, finding C-1).
///
/// Retained only so archives/tests built with it remain readable and deterministic.
/// Production packing must use [`generate_salt_from_entropy`] supplied by an OS CSPRNG.
/// A random salt is fully compatible with existing readers: the salt is stored verbatim
/// in the archive header (offset 8..24) and need not be re-derivable.
#[deprecated(
    note = "test-only: deterministic salt reuses the PBKDF2 key across archives             (ChaCha20 keystream reuse); production code must use OS entropy"
)]
pub fn derive_deterministic_salt(seed_material: &[u8]) -> [u8; 16] {
    let h = hmac_sha256(b"PZM-v1.0-AEAD-SALT", seed_material);
    let mut salt = [0u8; 16];
    salt.copy_from_slice(&h[..16]);
    salt
}

/// Generate a 16-byte PBKDF2 salt from a caller-supplied entropy source.
///
/// `prism-isa` is `#![no_std]` and has zero external dependencies, so it cannot read OS
/// entropy itself. The production caller (a `std` crate) must supply a closure that fills
/// the buffer from an OS CSPRNG — e.g. a single `read_exact` from `/dev/urandom` on Unix,
/// `BCryptGenRandom` on Windows, or `getrandom(2)` — and return `Err` on any failure.
/// This helper fails closed: an entropy-source error is propagated, never replaced with a
/// deterministic fallback.
///
/// The closure must fill all 16 bytes with cryptographically secure randomness on `Ok(())`.
/// Randomness quality cannot be verified here; a closure returning zeros or time/pid-derived
/// bytes silently defeats the salt's purpose. See `SECURITY.md` finding C-1.
pub fn generate_salt_from_entropy<F>(mut fill: F) -> Result<[u8; 16], IsaError>
where
    F: FnMut(&mut [u8; 16]) -> Result<(), IsaError>,
{
    let mut salt = [0u8; 16];
    fill(&mut salt)?;
    Ok(salt)
}

/// Reserved AEAD frame id for the Directory Index frame.
///
/// `frame_nonce(0xFFFF_FFFF)` must never also be used for a cluster frame under the same
/// key: the nonce determines the ChaCha20 keystream and the Poly1305 one-time key, so a
/// cluster numbered `0xFFFF_FFFF` would reuse the index frame's keystream (the differing
/// AAD only changes the tag, not the encryption). Encoders must fail before assigning
/// this id to any cluster (i.e. at most `0xFFFF_FFFE` cluster frames).
pub const INDEX_FRAME_ID: u32 = crate::PZM_INDEX_FRAME_ID;

// ---------------------------------------------------------------------------
// RFC 8439 ChaCha20 Stream Cipher & Poly1305 One-Time Authenticator
// ---------------------------------------------------------------------------

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut st = [0u32; 16];
    st[0] = 0x6170_7865;
    st[1] = 0x3320_646e;
    st[2] = 0x7962_2d32;
    st[3] = 0x6b20_6574;
    for i in 0..8 {
        st[4 + i] = u32::from_le_bytes([
            key[i * 4],
            key[i * 4 + 1],
            key[i * 4 + 2],
            key[i * 4 + 3],
        ]);
    }
    st[12] = counter;
    for i in 0..3 {
        st[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }

    let mut working = st;
    for _ in 0..10 {
        quarter_round(&mut working, 0, 4, 8, 12);
        quarter_round(&mut working, 1, 5, 9, 13);
        quarter_round(&mut working, 2, 6, 10, 14);
        quarter_round(&mut working, 3, 7, 11, 15);

        quarter_round(&mut working, 0, 5, 10, 15);
        quarter_round(&mut working, 1, 6, 11, 12);
        quarter_round(&mut working, 2, 7, 8, 13);
        quarter_round(&mut working, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = working[i].wrapping_add(st[i]).to_le_bytes();
        out[i * 4..(i + 1) * 4].copy_from_slice(&word);
    }
    out
}

pub fn chacha20_xor(key: &[u8; 32], initial_counter: u32, nonce: &[u8; 12], buf: &mut [u8]) {
    let mut ctr = initial_counter;
    for chunk in buf.chunks_mut(64) {
        let ks = chacha20_block(key, ctr, nonce);
        for (b, &k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= k;
        }
        ctr = ctr.wrapping_add(1);
    }
}

/// Pure safe-Rust 26-bit limb Poly1305 (`2^130 - 5`) MAC per RFC 8439.
pub fn poly1305_mac(one_time_key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let t0 = u32::from_le_bytes([one_time_key[0], one_time_key[1], one_time_key[2], one_time_key[3]]);
    let t1 = u32::from_le_bytes([one_time_key[4], one_time_key[5], one_time_key[6], one_time_key[7]]);
    let t2 = u32::from_le_bytes([one_time_key[8], one_time_key[9], one_time_key[10], one_time_key[11]]);
    let t3 = u32::from_le_bytes([one_time_key[12], one_time_key[13], one_time_key[14], one_time_key[15]]);

    let r0 = (t0 & 0x03ff_ffff) as u64;
    let r1 = (((t0 >> 26) | (t1 << 6)) & 0x03ff_ff03) as u64;
    let r2 = (((t1 >> 20) | (t2 << 12)) & 0x03ff_c0ff) as u64;
    let r3 = (((t2 >> 14) | (t3 << 18)) & 0x03f0_3fff) as u64;
    let r4 = ((t3 >> 8) & 0x000f_ffff) as u64;

    let s1 = r1 * 5;
    let s2 = r2 * 5;
    let s3 = r3 * 5;
    let s4 = r4 * 5;

    let mut h0 = 0u64;
    let mut h1 = 0u64;
    let mut h2 = 0u64;
    let mut h3 = 0u64;
    let mut h4 = 0u64;

    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        let hibit = if chunk.len() == 16 { 1u64 << 24 } else { 0u64 };

        let m0 = u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let m1 = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let m2 = u32::from_le_bytes([blk[8], blk[9], blk[10], blk[11]]);
        let m3 = u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]);

        h0 += (m0 & 0x03ff_ffff) as u64;
        h1 += (((m0 >> 26) | (m1 << 6)) & 0x03ff_ffff) as u64;
        h2 += (((m1 >> 20) | (m2 << 12)) & 0x03ff_ffff) as u64;
        h3 += (((m2 >> 14) | (m3 << 18)) & 0x03ff_ffff) as u64;
        h4 += ((m3 >> 8) as u64) | hibit;

        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;

        let mut c = d0 >> 26;
        h0 = d0 & 0x03ff_ffff;
        d1 += c;
        c = d1 >> 26;
        h1 = d1 & 0x03ff_ffff;
        d2 += c;
        c = d2 >> 26;
        h2 = d2 & 0x03ff_ffff;
        d3 += c;
        c = d3 >> 26;
        h3 = d3 & 0x03ff_ffff;
        d4 += c;
        c = d4 >> 26;
        h4 = d4 & 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;
    }

    let mut c = h1 >> 26;
    h1 &= 0x03ff_ffff;
    h2 += c;
    c = h2 >> 26;
    h2 &= 0x03ff_ffff;
    h3 += c;
    c = h3 >> 26;
    h3 &= 0x03ff_ffff;
    h4 += c;
    c = h4 >> 26;
    h4 &= 0x03ff_ffff;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= 0x03ff_ffff;
    h1 += c;

    // Compute h - p = h + 5 - 2^130
    let mut g0 = h0.wrapping_add(5);
    c = g0 >> 26;
    g0 &= 0x03ff_ffff;
    let mut g1 = h1.wrapping_add(c);
    c = g1 >> 26;
    g1 &= 0x03ff_ffff;
    let mut g2 = h2.wrapping_add(c);
    c = g2 >> 26;
    g2 &= 0x03ff_ffff;
    let mut g3 = h3.wrapping_add(c);
    c = g3 >> 26;
    g3 &= 0x03ff_ffff;
    let mut g4 = h4.wrapping_add(c).wrapping_sub(1u64 << 26);

    let mask = (g4 >> 63).wrapping_sub(1);
    g0 &= mask;
    g1 &= mask;
    g2 &= mask;
    g3 &= mask;
    g4 &= mask;
    let nmask = !mask;
    h0 = (h0 & nmask) | g0;
    h1 = (h1 & nmask) | g1;
    h2 = (h2 & nmask) | g2;
    h3 = (h3 & nmask) | g3;
    h4 = (h4 & nmask) | g4;

    let f0 = ((h0) | (h1 << 26)) & 0xffff_ffff;
    let f1 = ((h1 >> 6) | (h2 << 20)) & 0xffff_ffff;
    let f2 = ((h2 >> 12) | (h3 << 14)) & 0xffff_ffff;
    let f3 = ((h3 >> 18) | (h4 << 8)) & 0xffff_ffff;

    let pad0 = u32::from_le_bytes([one_time_key[16], one_time_key[17], one_time_key[18], one_time_key[19]]) as u64;
    let pad1 = u32::from_le_bytes([one_time_key[20], one_time_key[21], one_time_key[22], one_time_key[23]]) as u64;
    let pad2 = u32::from_le_bytes([one_time_key[24], one_time_key[25], one_time_key[26], one_time_key[27]]) as u64;
    let pad3 = u32::from_le_bytes([one_time_key[28], one_time_key[29], one_time_key[30], one_time_key[31]]) as u64;

    let mut acc = f0 + pad0;
    let w0 = (acc as u32).to_le_bytes();
    acc = (acc >> 32) + f1 + pad1;
    let w1 = (acc as u32).to_le_bytes();
    acc = (acc >> 32) + f2 + pad2;
    let w2 = (acc as u32).to_le_bytes();
    acc = (acc >> 32) + f3 + pad3;
    let w3 = (acc as u32).to_le_bytes();

    let mut tag = [0u8; 16];
    tag[0..4].copy_from_slice(&w0);
    tag[4..8].copy_from_slice(&w1);
    tag[8..12].copy_from_slice(&w2);
    tag[12..16].copy_from_slice(&w3);
    tag
}

/// Deterministic per-frame nonce: `"PZM1" || LE(frame_id) || LE(!frame_id)`.
///
/// Distinct frame ids give distinct nonces, but nothing here provides uniqueness across
/// keys: two archives sealed under the same key (same passphrase + same PBKDF2 salt) reuse
/// every nonce. See `SECURITY.md` C-1.
#[inline]
pub fn frame_nonce(frame_id: u32) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[0..4].copy_from_slice(b"PZM1");
    n[4..8].copy_from_slice(&frame_id.to_le_bytes());
    n[8..12].copy_from_slice(&(!frame_id).to_le_bytes());
    n
}

fn build_poly_input(aad: &[u8], ciphertext: &[u8]) -> Vec<u8> {
    let pad_aad = (16 - (aad.len() % 16)) % 16;
    let pad_ct = (16 - (ciphertext.len() % 16)) % 16;
    let mut mac_data = Vec::with_capacity(aad.len() + pad_aad + ciphertext.len() + pad_ct + 16);
    mac_data.extend_from_slice(aad);
    mac_data.resize(mac_data.len() + pad_aad, 0);
    mac_data.extend_from_slice(ciphertext);
    mac_data.resize(mac_data.len() + pad_ct, 0);
    mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_data.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    mac_data
}

/// Seal with an explicit RFC 8439 nonce (`[ciphertext][16-byte tag]`).
///
/// This is the raw RFC 8439 Sec. 2.8 construction (counter 0 block yields the Poly1305
/// one-time key; counter 1 encrypts). Production archive code should use
/// [`aead_seal_frame`], which derives the nonce from the frame id; this form exists so
/// third parties and tests can drive the exact RFC 8439 Appendix A.5 vectors. Callers are
/// responsible for never reusing a (key, nonce) pair.
pub fn aead_seal_with_nonce(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Vec<u8> {
    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);

    let mut out = Vec::with_capacity(plaintext.len() + 16);
    out.extend_from_slice(plaintext);
    chacha20_xor(key, 1, nonce, &mut out);

    let mac_input = build_poly_input(aad, &out);
    let tag = poly1305_mac(&otk, &mac_input);
    out.extend_from_slice(&tag);
    out
}

/// Open with an explicit RFC 8439 nonce; see [`aead_seal_with_nonce`].
pub fn aead_open_with_nonce(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    sealed: &[u8],
) -> Result<Vec<u8>, IsaError> {
    if sealed.len() < 16 {
        return Err(IsaError::UnexpectedEof);
    }
    let ct_len = sealed.len() - 16;
    let ciphertext = &sealed[..ct_len];
    let recv_tag = &sealed[ct_len..];

    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);

    let mac_input = build_poly_input(aad, ciphertext);
    let calc_tag = poly1305_mac(&otk, &mac_input);

    let mut diff = 0u8;
    for i in 0..16 {
        diff |= recv_tag[i] ^ calc_tag[i];
    }
    if diff != 0 {
        return Err(IsaError::AuthFailed);
    }

    let mut plain = ciphertext.to_vec();
    chacha20_xor(key, 1, nonce, &mut plain);
    Ok(plain)
}

/// Seal a cluster or index frame with RFC 8439 ChaCha20-Poly1305 AEAD (`[ciphertext][16-byte tag]`).
///
/// The nonce is [`frame_nonce`]`(frame_id)`: unique per frame id *within one archive under
/// one key*. It is not unique across archives that share a key (e.g. same passphrase +
/// same salt), which is why production salt generation must be random per archive
/// (see [`generate_salt_from_entropy`] and `SECURITY.md` C-1). `frame_id` must never be
/// [`INDEX_FRAME_ID`] for a cluster frame.
pub fn aead_seal_frame(key: &[u8; 32], frame_id: u32, aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    aead_seal_with_nonce(key, &frame_nonce(frame_id), aad, plaintext)
}

/// Open and authenticate an RFC 8439 ChaCha20-Poly1305 AEAD frame in constant-time MAC check.
pub fn aead_open_frame(
    key: &[u8; 32],
    frame_id: u32,
    aad: &[u8],
    sealed: &[u8],
) -> Result<Vec<u8>, IsaError> {
    aead_open_with_nonce(key, &frame_nonce(frame_id), aad, sealed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn test_rfc8439_aead_roundtrip_and_tamper_reject() {
        let salt = [7u8; 16];
        let key = pbkdf2_hmac_sha256(b"correct horse battery staple", &salt, 1024);
        let plain = b"Prism v1.0 Zero-Wasm AEAD Frame Verification Payload!";
        let aad = b"PZM1-CLUSTER-0";
        let sealed = aead_seal_frame(&key, 0, aad, plain);
        assert_eq!(sealed.len(), plain.len() + 16);

        let opened = aead_open_frame(&key, 0, aad, &sealed).expect("valid open");
        assert_eq!(&opened, plain);

        let mut tampered = sealed.clone();
        tampered[3] ^= 0x01;
        assert_eq!(aead_open_frame(&key, 0, aad, &tampered), Err(IsaError::AuthFailed));
    }
    fn hx(s: &str) -> alloc::vec::Vec<u8> {
        let b = s.as_bytes();
        (0..b.len()/2).map(|i| u8::from_str_radix(core::str::from_utf8(&b[i*2..i*2+2]).unwrap(), 16).unwrap()).collect()
    }
    fn key32(s: &str) -> [u8;32] { let v=hx(s); let mut k=[0u8;32]; k.copy_from_slice(&v); k }
    fn key16(s: &str) -> [u8;16] { let v=hx(s); let mut k=[0u8;16]; k.copy_from_slice(&v); k }
    fn nonce12(s: &str) -> [u8;12] { let v=hx(s); let mut k=[0u8;12]; k.copy_from_slice(&v); k }

    #[test]
    fn rfc8439_chacha20_block_vector() {
        // RFC 8439 Sec 2.3.2: key 00..1f, nonce 00000009:0000004a:00000000, counter 1.
        let key = key32("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
        let nonce = nonce12("000000090000004a00000000");
        let block = chacha20_block(&key, 1, &nonce);
        assert_eq!(block.to_vec(), hx("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4ed2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"));
    }

    #[test]
    fn rfc8439_poly1305_vector_and_edges() {
        // RFC 8439 Sec 2.5.2.
        let k = key32("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b");
        assert_eq!(poly1305_mac(&k, b"Cryptographic Forum Research Group").to_vec(), hx("a8061dc1305136c6c22b8baf0c0127a9"));
        // Edge lengths (differential vs reference Poly1305 implementation, same key).
        assert_eq!(poly1305_mac(&k, b"").to_vec(), hx("0103808afb0db2fd4abff6af4149f51b"));
        assert_eq!(poly1305_mac(&k, &[0u8]).to_vec(), hx("0b8856490462076b4e3b3b025089ca22"));
        assert_eq!(poly1305_mac(&k, b"aaaaaaaaaaaaaaa").to_vec(), hx("69b377630380ad1fb5b67c8adbf168ac")); // 15
        assert_eq!(poly1305_mac(&k, b"aaaaaaaaaaaaaaaa").to_vec(), hx("1ab47fd2ab6a91456a1c1aa361b0349a")); // 16
        assert_eq!(poly1305_mac(&k, b"aaaaaaaaaaaaaaaaa").to_vec(), hx("60ed161043ec4a47dacf3b7a487fa420")); // 17
    }

    #[test]
    fn sha256_vectors() {
        assert_eq!(crate::sha256(b"").to_vec(), hx("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
        assert_eq!(crate::sha256(b"abc").to_vec(), hx("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        // 56-byte FIPS vector (padding-boundary).
        assert_eq!(crate::sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").to_vec(), hx("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
        // Streaming in odd splits equals one-shot.
        let mut h = Sha256::new(); h.update(b"a"); h.update(b"b"); h.update(b"c");
        assert_eq!(h.finalize().to_vec(), hx("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        // 1,000,000 x 'a'.
        let big = alloc::vec![b'a'; 1_000_000];
        assert_eq!(crate::sha256(&big).to_vec(), hx("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    }

    #[test]
    fn hmac_sha256_rfc4231_vectors() {
        // RFC 4231 Test Case 1.
        assert_eq!(hmac_sha256(&[0x0bu8; 20], b"Hi There").to_vec(), hx("b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"));
        // RFC 4231 Test Case 6 (key longer than block size -> hashed first).
        assert_eq!(hmac_sha256(&[0xaau8; 131], b"Test Using Larger Than Block-Size Key - Hash Key First").to_vec(), hx("60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"));
        // Empty key/data differential.
        assert_eq!(hmac_sha256(b"", b"").to_vec(), hx("b613679a0814d9ec772f95d778c35fc5ff1697c493715653c6c712144292c5ad"));
    }

    #[test]
    fn pbkdf2_hmac_sha256_vectors_16byte_salt() {
        // Salt is fixed [u8;16] by the existing API; use published-style vectors for the 16-byte salt "saltsaltsaltsalt" (differential vs reference PBKDF2-HMAC-SHA256).
        let salt: [u8;16] = *b"saltsaltsaltsalt";
        assert_eq!(pbkdf2_hmac_sha256(b"password", &salt, 1).to_vec(), hx("b13d6697e99cd6d1745da097ee03e4be501341e76fe9161a788de3d4cd0be219"));
        assert_eq!(pbkdf2_hmac_sha256(b"password", &salt, 2).to_vec(), hx("b3a65a254dd590fab9aacfabd5695a0bd79727d2899a6a519d26f13b52d8e6f4"));
    }

    #[test]
    fn crc32_adler_vectors_and_chaining() {
        assert_eq!(crate::crc32_ieee(b""), 0);
        assert_eq!(crate::crc32_ieee(b"123456789"), 0xcbf4_3926);
        assert_eq!(crate::crc32_ieee(b"Wikipedia"), 0xadaa_c02e);
        let chained = crate::crc32_update(crate::crc32_ieee(b"1234"), b"56789");
        assert_eq!(chained, 0xcbf4_3926);
        // The slice-by-16 path must agree with a plain bytewise CRC at every
        // length and split point.
        let data: alloc::vec::Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let bytewise = |init: u32, d: &[u8]| {
            let mut crc = !init;
            for &b in d {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if crc & 1 != 0 { 0xEDB8_8320 ^ (crc >> 1) } else { crc >> 1 };
                }
            }
            !crc
        };
        for len in 0..data.len() {
            assert_eq!(crate::crc32_ieee(&data[..len]), bytewise(0, &data[..len]));
        }
        for split in [0usize, 1, 15, 16, 17, 100, 299] {
            let a = crate::crc32_ieee(&data[..split]);
            assert_eq!(crate::crc32_update(a, &data[split..]), bytewise(0, &data));
        }
        assert_eq!(crate::adler32(b""), 1);
        assert_eq!(crate::adler32(b"123456789"), 0x091e_01de);
        assert_eq!(crate::adler32(b"Wikipedia"), 0x11e6_0398);
    }

    #[test]
    #[allow(deprecated)]
    fn aead_frame_edges_tamper_aad_frameid() {
        let key = [9u8; 32];
        // Empty plaintext roundtrip (tag only).
        let sealed = aead_seal_frame(&key, 7, b"aad", b"");
        assert_eq!(sealed.len(), 16);
        assert_eq!(aead_open_frame(&key, 7, b"aad", &sealed).unwrap(), Vec::new());
        // Truncated.
        assert_eq!(aead_open_frame(&key, 7, b"aad", &sealed[..15]), Err(IsaError::UnexpectedEof));
        // Wrong AAD / frame_id.
        let s2 = aead_seal_frame(&key, 7, b"aad", b"hello world hello world");
        assert_eq!(aead_open_frame(&key, 7, b"aad!", &s2), Err(IsaError::AuthFailed));
        assert_eq!(aead_open_frame(&key, 8, b"aad", &s2), Err(IsaError::AuthFailed));
        // Every tag byte tamper rejected.
        for i in 0..16 {
            let mut t = s2.clone(); let idx = t.len()-16+i; t[idx] ^= 1;
            assert_eq!(aead_open_frame(&key, 7, b"aad", &t), Err(IsaError::AuthFailed), "tag byte {i}");
        }
        // Deterministic salt: same seed -> same salt (documented footgun, see SECURITY.md).
        assert_eq!(derive_deterministic_salt(b"seed"), derive_deterministic_salt(b"seed"));
        assert_ne!(derive_deterministic_salt(b"seed"), derive_deterministic_salt(b"seed2"));
        let _ = key16("00000000000000000000000000000000");
    }

    #[test]
    fn rfc8439_aead_appendix_a5_vector1() {
        // RFC 8439 Appendix A.5, test vector #1.
        let key = key32("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
        let nonce = nonce12("070000004041424344454647");
        let aad = hx("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let sealed = aead_seal_with_nonce(&key, &nonce, &aad, pt);
        let expect_ct = hx("d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116");
        assert_eq!(&sealed[..sealed.len()-16], expect_ct.as_slice());
        assert_eq!(&sealed[sealed.len()-16..], hx("1ae10b594f09e26a7e902ecbd0600691").as_slice());
        assert_eq!(aead_open_with_nonce(&key, &nonce, &aad, &sealed).unwrap(), pt);
        let mut bad = sealed.clone(); let i = bad.len()-1; bad[i] ^= 1;
        assert_eq!(aead_open_with_nonce(&key, &nonce, &aad, &bad), Err(IsaError::AuthFailed));
    }

    #[test]
    fn pbkdf2_published_salt_vectors() {
        // Widely published PBKDF2-HMAC-SHA256 vectors: password="password", salt="salt", dkLen=32.
        assert_eq!(pbkdf2_hmac_sha256_salt(b"password", b"salt", 1).to_vec(), hx("120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"));
        assert_eq!(pbkdf2_hmac_sha256_salt(b"password", b"salt", 2).to_vec(), hx("ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"));
        assert_eq!(pbkdf2_hmac_sha256_salt(b"password", b"salt", 4096).to_vec(), hx("c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"));
    }

    #[test]
    fn salt_from_entropy_propagates_failure_and_fills() {
        let s = generate_salt_from_entropy(|buf: &mut [u8; 16]| { buf.copy_from_slice(&[7u8; 16]); Ok(()) }).unwrap();
        assert_eq!(s, [7u8; 16]);
        assert_eq!(generate_salt_from_entropy(|_: &mut [u8; 16]| Err(IsaError::CorruptStream("no entropy"))), Err(IsaError::CorruptStream("no entropy")));
    }

}
