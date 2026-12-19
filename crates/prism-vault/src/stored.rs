#![forbid(unsafe_code)]

//! Compressed on-disk wrapper for vault metadata (manifests and the chunk
//! index).
//!
//! Layout: `PVZ\x01` + `u64 LE raw_len` + a self-describing Prism cluster
//! frame. The wrapper is applied only when it is smaller than the raw bytes,
//! so readers accept both forms. Snapshot ids are always computed over the
//! *unwrapped* manifest text, so wrapping never changes an id.


pub(crate) const STORED_MAGIC: &[u8; 4] = b"PVZ\x01";
const HEADER_LEN: usize = 12;
/// Hard ceiling on unwrapped metadata (protects against hostile headers).
pub(crate) const MAX_UNWRAPPED_BYTES: u64 = 1 << 30;

/// Compress `raw` if that makes it smaller; otherwise return it unchanged.
pub(crate) fn wrap(raw: &[u8]) -> Vec<u8> {
    if raw.len() < 64 {
        return raw.to_vec();
    }
    let frame = prism_vm::encode_basic_frame(raw, 32);
    if HEADER_LEN + frame.len() >= raw.len() {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(HEADER_LEN + frame.len());
    out.extend_from_slice(STORED_MAGIC);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&frame);
    out
}

/// Return the plain bytes of a stored metadata file (wrapped or not).
pub(crate) fn unwrap(bytes: Vec<u8>) -> std::result::Result<Vec<u8>, String> {
    if bytes.len() < 4 || &bytes[..4] != STORED_MAGIC {
        return Ok(bytes);
    }
    if bytes.len() < HEADER_LEN {
        return Err("truncated compressed header".to_string());
    }
    let mut len8 = [0u8; 8];
    len8.copy_from_slice(&bytes[4..12]);
    let raw_len = u64::from_le_bytes(len8);
    if raw_len > MAX_UNWRAPPED_BYTES {
        return Err(format!("declared size {raw_len} exceeds limit"));
    }
    let out = prism_vm::execute_cluster_frame(&bytes[HEADER_LEN..])
        .map_err(|e| format!("compressed frame: {e:?}"))?;
    if out.len() as u64 != raw_len {
        return Err(format!("decoded {} bytes, header says {raw_len}", out.len()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_passthrough() {
        let text: Vec<u8> = (0..4000).flat_map(|i| format!("C {i:064x} 1234\n").into_bytes()).collect();
        let w = wrap(&text);
        assert!(w.len() < text.len());
        assert_eq!(unwrap(w).unwrap(), text);
        let short = b"PRISM_VAULT_MANIFEST_V2\n".to_vec();
        assert_eq!(wrap(&short), short);
        assert_eq!(unwrap(short.clone()).unwrap(), short);
    }

    #[test]
    fn hostile_wrappers_fail_cleanly() {
        let text: Vec<u8> = (0..2000).flat_map(|i| format!("line {i}\n").into_bytes()).collect();
        let w = wrap(&text);
        for cut in [4, 11, 12, 20, w.len() - 1] {
            assert!(unwrap(w[..cut].to_vec()).is_err(), "cut {cut}");
        }
        let mut bad_len = w.clone();
        bad_len[4] ^= 1;
        assert!(unwrap(bad_len).is_err());
        let mut huge = w.clone();
        huge[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(unwrap(huge).is_err());
        for i in (12..w.len()).step_by(97) {
            let mut f = w.clone();
            f[i] ^= 0x40;
            let _ = unwrap(f); // must not panic
        }
    }
}
