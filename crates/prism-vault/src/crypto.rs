#![forbid(unsafe_code)]

//! Optional authenticated encryption for Prism Vault packs & manifests
//! (`PVAE\x01\0\0\0`), reusing `prism_isa::crypto`'s pure-safe RFC 8439
//! ChaCha20-Poly1305 AEAD and PBKDF2-HMAC-SHA256 primitives.
//!
//! Format (little-endian):
//! ```text
//! [0..8]   magic         b"PVAE\x01\0\0\0"
//! [8]      kdf_id        0 = raw 32-byte key | 1 = PBKDF2-HMAC-SHA256
//! [9]      flags         0 (reserved; must be 0)
//! [10..12] reserved      [0, 0]
//! [12..24] nonce         [u8; 12] (96-bit OS CSPRNG nonce, unique per record)
//! [24..28] ct_len        u32 LE (ciphertext + 16-byte Poly1305 tag length)
//! [28..]   ciphertext || poly1305_tag[16]
//! ```
//!
//! Every sealed object binds its content identity in Additional Authenticated
//! Data (AAD):
//! - Packs: `b"PV-PACK-V1\0" || pack_id_hex_bytes`
//! - Manifests: `b"PV-MAN-V1\0" || snapshot_id_hex_bytes`
//!
//! Swapping ciphertexts across packs/snapshots, flipping any byte in the header,
//! nonce, ciphertext, or tag, or presenting the wrong key fails loudly before
//! returning any plaintext.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use prism_isa::crypto::{
    aead_open_with_nonce, aead_seal_with_nonce, hmac_sha256, pbkdf2_hmac_sha256,
};

use crate::{Result, VaultError};

pub const PVAE_MAGIC: &[u8; 8] = b"PVAE\x01\0\0\0";
pub(crate) const PVAE_HEADER_LEN: usize = 28;
pub(crate) const KDF_RAW: u8 = 0;
pub(crate) const KDF_PBKDF2: u8 = 1;
pub const DEFAULT_PBKDF2_ITERS: u32 = 100_000;
/// Hard ceiling on encrypted payload size to guard against hostile headers.
const MAX_ENCRYPTED_LEN: usize = 1 << 30;

/// 256-bit vault encryption key with best-effort clear on drop.
#[derive(Clone)]
pub struct VaultKey {
    bytes: [u8; 32],
    kdf_id: u8,
}

impl std::fmt::Debug for VaultKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaultKey")
            .field("kdf_id", &self.kdf_id)
            .field("bytes", &"<redacted>")
            .finish()
    }
}

impl Drop for VaultKey {
    fn drop(&mut self) {
        for b in &mut self.bytes {
            *b = 0;
        }
        std::hint::black_box(&self.bytes);
    }
}

impl PartialEq for VaultKey {
    fn eq(&self, other: &Self) -> bool {
        let mut diff = self.kdf_id ^ other.kdf_id;
        for i in 0..32 {
            diff |= self.bytes[i] ^ other.bytes[i];
        }
        diff == 0
    }
}

impl Eq for VaultKey {}

impl VaultKey {
    /// Construct from a raw 256-bit key.
    pub fn from_raw(bytes: [u8; 32]) -> Self {
        Self {
            bytes,
            kdf_id: KDF_RAW,
        }
    }

    /// Derive a 256-bit key from a passphrase and 16-byte salt via
    /// RFC 8018 PBKDF2-HMAC-SHA256 (`iterations >= 10_000` recommended for
    /// production; caller explicitly supplies the iteration count).
    pub fn derive_passphrase(passphrase: &[u8], salt: &[u8; 16], iterations: u32) -> Result<Self> {
        if iterations == 0 {
            return Err(VaultError::Unsupported(
                "PBKDF2 iteration count must be > 0".to_string(),
            ));
        }
        let bytes = pbkdf2_hmac_sha256(passphrase, salt, iterations);
        Ok(Self {
            bytes,
            kdf_id: KDF_PBKDF2,
        })
    }

    /// Load a raw 32-byte key file (accepts either 32 raw bytes or 64 hex chars
    /// with optional trailing newline).
    pub fn from_key_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)?;
        if raw.len() == 32 {
            let mut key = [0u8; 32];
            key.copy_from_slice(&raw);
            return Ok(Self::from_raw(key));
        }
        if let Ok(text) = std::str::from_utf8(&raw) {
            let t = text.trim();
            if t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
                let mut key = [0u8; 32];
                for i in 0..32 {
                    key[i] = u8::from_str_radix(&t[2 * i..2 * i + 2], 16)
                        .map_err(|_| VaultError::Unsupported("invalid hex key file".to_string()))?;
                }
                return Ok(Self::from_raw(key));
            }
        }
        Err(VaultError::Unsupported(format!(
            "key file {} must contain 32 raw bytes or 64 hex characters",
            path.display()
        )))
    }

    /// Compute a keyed verification tag for `vault.keymeta` so a wrong key fails
    /// immediately on vault open.
    pub fn key_check_tag(&self, salt: &[u8; 16]) -> [u8; 32] {
        let mut msg = Vec::with_capacity(32);
        msg.extend_from_slice(b"PRISM-VAULT-KEYCHECK-V1\0");
        msg.extend_from_slice(salt);
        hmac_sha256(&self.bytes, &msg)
    }

    pub fn kdf_id(&self) -> u8 {
        self.kdf_id
    }
}

/// Fill `out` strictly from the OS CSPRNG. Fails closed on any error — never
/// falls back to timestamps, PIDs, or deterministic seeds.
pub(crate) fn fill_csprng(out: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        let mut f = File::open("/dev/urandom")?;
        f.read_exact(out)?;
        return Ok(());
    }
    #[cfg(not(unix))]
    {
        let _ = out;
        Err(VaultError::Unsupported(
            "OS CSPRNG not implemented on this platform".to_string(),
        ))
    }
}

pub(crate) fn is_encrypted(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == PVAE_MAGIC
}

pub(crate) fn pack_aad(pack_id: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(11 + pack_id.len());
    aad.extend_from_slice(b"PV-PACK-V1\0");
    aad.extend_from_slice(pack_id.as_bytes());
    aad
}

pub(crate) fn manifest_aad(snapshot_id: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(10 + snapshot_id.len());
    aad.extend_from_slice(b"PV-MAN-V1\0");
    aad.extend_from_slice(snapshot_id.as_bytes());
    aad
}

/// Seal `plaintext` with RFC 8439 ChaCha20-Poly1305 using a fresh 96-bit OS
/// CSPRNG nonce and binding header fields + caller `aad`.
pub fn seal(key: &VaultKey, aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>> {
    let mut nonce = [0u8; 12];
    fill_csprng(&mut nonce)?;
    seal_with_nonce(key, &nonce, aad, plaintext)
}

/// Deterministic nonce variant (publicly callable only via crate/tests so RFC
/// 8439 vectors can be verified bit-for-bit; production always calls [`seal`]).
pub(crate) fn seal_with_nonce(
    key: &VaultKey,
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>> {
    if plaintext.len() > MAX_ENCRYPTED_LEN {
        return Err(VaultError::Pack("plaintext exceeds encryption limit".to_string()));
    }
    let ct_len = plaintext
        .len()
        .checked_add(16)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| VaultError::Pack("ciphertext length overflow".to_string()))?;
    let mut header = [0u8; PVAE_HEADER_LEN];
    header[..8].copy_from_slice(PVAE_MAGIC);
    header[8] = key.kdf_id;
    header[9] = 0; // flags
    header[10] = 0;
    header[11] = 0;
    header[12..24].copy_from_slice(nonce);
    header[24..28].copy_from_slice(&ct_len.to_le_bytes());

    let mut full_aad = Vec::with_capacity(PVAE_HEADER_LEN + aad.len());
    full_aad.extend_from_slice(&header);
    full_aad.extend_from_slice(aad);

    let sealed = aead_seal_with_nonce(&key.bytes, nonce, &full_aad, plaintext);
    let mut out = Vec::with_capacity(PVAE_HEADER_LEN + sealed.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&sealed);
    Ok(out)
}

/// Open and authenticate a `PVAE\x01` blob. Verifies header magic, reserved
/// bytes, exact length, and Poly1305 tag in constant time (via `prism_isa`)
/// before returning plaintext.
pub fn open(key: &VaultKey, aad: &[u8], blob: &[u8]) -> Result<Vec<u8>> {
    if blob.len() < PVAE_HEADER_LEN + 16 || &blob[..8] != PVAE_MAGIC {
        return Err(VaultError::ChecksumMismatch(
            "invalid or truncated PVAE encrypted blob".to_string(),
        ));
    }
    let header = &blob[..PVAE_HEADER_LEN];
    if header[8] != KDF_RAW && header[8] != KDF_PBKDF2 {
        return Err(VaultError::ChecksumMismatch(format!(
            "unsupported PVAE kdf_id {}",
            header[8]
        )));
    }
    if header[9] != 0 || header[10] != 0 || header[11] != 0 {
        return Err(VaultError::ChecksumMismatch(
            "non-zero reserved bytes in PVAE header".to_string(),
        ));
    }
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&header[12..24]);
    let ct_len = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
    if ct_len < 16 || ct_len > MAX_ENCRYPTED_LEN + 16 {
        return Err(VaultError::ChecksumMismatch(
            "invalid PVAE ciphertext length".to_string(),
        ));
    }
    if PVAE_HEADER_LEN + ct_len != blob.len() {
        return Err(VaultError::ChecksumMismatch(
            "PVAE blob size does not match header ct_len".to_string(),
        ));
    }
    let mut full_aad = Vec::with_capacity(PVAE_HEADER_LEN + aad.len());
    full_aad.extend_from_slice(header);
    full_aad.extend_from_slice(aad);

    aead_open_with_nonce(&key.bytes, &nonce, &full_aad, &blob[PVAE_HEADER_LEN..]).map_err(|e| {
        VaultError::ChecksumMismatch(format!("PVAE authentication failed: {e:?}"))
    })
}

/// Optional durability barrier for `commit.wal` and metadata commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DurabilityMode {
    /// Hardware write-cache flush via `File::sync_all()` (`F_FULLFSYNC` on macOS).
    #[default]
    FullFsync,
    /// Data-barrier flush via `File::sync_data()` (OS crash durable; uses
    /// `fdatasync` on Linux, while Rust std on macOS still calls `F_FULLFSYNC`).
    SyncData,
    /// Buffered WAL append with **no** `fsync`/`F_FULLFSYNC` per snapshot.
    /// **NOT crash-durable until [`crate::VaultSession::flush`] or
    /// [`crate::Vault::flush`] completes.** Intended for IDE/FSEvents/Drive
    /// save bursts that amortize one hardware flush barrier across many edits.
    DeferredFlush,
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_isa::crypto::{chacha20_block, poly1305_mac};
    use std::collections::HashSet;

    fn hx(s: &str) -> Vec<u8> {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn hx32(s: &str) -> [u8; 32] {
        hx(s).try_into().unwrap()
    }

    fn hx12(s: &str) -> [u8; 12] {
        hx(s).try_into().unwrap()
    }

    /// Official RFC 8439 Section 2.3.2 ChaCha20 block test vector.
    #[test]
    fn rfc8439_sec_2_3_2_chacha20_block() {
        let key = hx32(
            "000102030405060708090a0b0c0d0e0f\
             101112131415161718191a1b1c1d1e1f",
        );
        let nonce = hx12("000000090000004a00000000");
        let got = chacha20_block(&key, 1, &nonce);
        let want = hx(
            "10f1e7e4d13b5915500fdd1fa32071c4\
             c7d1f4c733c068030422aa9ac3d46c4e\
             d2826446079faa0914c2d705d98b02a2\
             b5129cd1de164eb9cbd083e8a2503c4e",
        );
        assert_eq!(got.as_slice(), want.as_slice());
    }

    /// Official RFC 8439 Section 2.5.2 Poly1305 test vector.
    #[test]
    fn rfc8439_sec_2_5_2_poly1305() {
        let otk = hx32(
            "85d6be7857556d337f4452fe42d506a8\
             0103808afb0db2fd4abff6af4149f51b",
        );
        let tag = poly1305_mac(&otk, b"Cryptographic Forum Research Group");
        assert_eq!(tag.as_slice(), hx("a8061dc1305136c6c22b8baf0c0127a9").as_slice());
    }

    /// Official RFC 8439 Section 2.8.2 AEAD ChaCha20-Poly1305 test vector.
    #[test]
    fn rfc8439_sec_2_8_2_aead_vector() {
        let key = hx32(
            "808182838485868788898a8b8c8d8e8f\
             909192939495969798999a9b9c9d9e9f",
        );
        let nonce = hx12("070000004041424344454647");
        let aad = hx("50515253c0c1c2c3c4c5c6c7");
        let plaintext = b"Ladies and Gentlemen of the class of '99: \
If I could offer you only one tip for the future, sunscreen would be it.";
        let want_ct = hx(
            "d31a8d34648e60db7b86afbc53ef7ec2\
             a4aded51296e08fea9e2b5a736ee62d6\
             3dbea45e8ca9671282fafb69da92728b\
             1a71de0a9e060b2905d6a5b67ecd3b36\
             92ddbd7f2d778b8c9803aee328091b58\
             fab324e4fad675945585808b4831d7bc\
             3ff4def08e4b7a9de576d26586cec64b\
             6116",
        );
        let want_tag = hx("1ae10b594f09e26a7e902ecbd0600691");
        let sealed = aead_seal_with_nonce(&key, &nonce, &aad, plaintext);
        assert_eq!(&sealed[..want_ct.len()], want_ct.as_slice());
        assert_eq!(&sealed[want_ct.len()..], want_tag.as_slice());
        let opened = aead_open_with_nonce(&key, &nonce, &aad, &sealed).unwrap();
        assert_eq!(opened.as_slice(), plaintext.as_slice());
    }

    #[test]
    fn pvae_tamper_aad_swap_wrong_key_and_nonce_uniqueness() {
        let k1 = VaultKey::from_raw([0x11; 32]);
        let k2 = VaultKey::from_raw([0x22; 32]);
        let aad_a = pack_aad(&"a".repeat(64));
        let aad_b = pack_aad(&"b".repeat(64));
        let pt = b"secret prism vault pack bytes 1234567890";

        let sealed = seal(&k1, &aad_a, pt).unwrap();
        assert_eq!(open(&k1, &aad_a, &sealed).unwrap(), pt);
        // Wrong key.
        assert!(open(&k2, &aad_a, &sealed).is_err());
        // AAD swap (pack A -> pack B).
        assert!(open(&k1, &aad_b, &sealed).is_err());
        // Every single byte flip in header, nonce, ciphertext, or tag must fail.
        for i in 0..sealed.len() {
            let mut tampered = sealed.clone();
            tampered[i] ^= 0x01;
            assert!(
                open(&k1, &aad_a, &tampered).is_err(),
                "byte flip at {i} was NOT rejected"
            );
        }
        // Truncated & trailing bytes rejected.
        assert!(open(&k1, &aad_a, &sealed[..sealed.len() - 1]).is_err());
        let mut ext = sealed.clone();
        ext.push(0);
        assert!(open(&k1, &aad_a, &ext).is_err());

        // 256 consecutive nonces must be strictly unique.
        let mut nonces = HashSet::new();
        for _ in 0..256 {
            let s = seal(&k1, &aad_a, b"x").unwrap();
            let mut n = [0u8; 12];
            n.copy_from_slice(&s[12..24]);
            assert!(nonces.insert(n), "duplicate CSPRNG nonce generated");
        }
    }

    #[test]
    fn pbkdf2_key_derivation_and_key_check_tag() {
        let salt = [0x5Au8; 16];
        let k1 = VaultKey::derive_passphrase(b"hunter2", &salt, 10_000).unwrap();
        let k2 = VaultKey::derive_passphrase(b"hunter2", &salt, 10_000).unwrap();
        let k3 = VaultKey::derive_passphrase(b"hunter3", &salt, 10_000).unwrap();
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        assert_eq!(k1.key_check_tag(&salt), k2.key_check_tag(&salt));
        assert_ne!(k1.key_check_tag(&salt), k3.key_check_tag(&salt));
        assert!(VaultKey::derive_passphrase(b"x", &salt, 0).is_err());
    }
}
