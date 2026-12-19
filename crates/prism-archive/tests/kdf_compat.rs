//! Password key derivation: new archives use Argon2id (format 1.2,
//! `PZM_FLAG_KDF_ARGON2ID`), while archives written by Prism 1.1 with
//! PBKDF2-HMAC-SHA256 must keep opening with the same password.

use prism_archive::{
    pack_files_to_vec_with_options, verify_archive_bytes_with_passphrase, InputMemFile,
    PackOptions, StreamArchiveReader,
};
use prism_isa::{
    parse_header_v1, IsaError, PZM_ARGON2_DEFAULT, PZM_FLAG_ENCRYPTED, PZM_FLAG_KDF_ARGON2ID,
};
use prism_vm::archive_reader::MemoryArchiveReader;
use std::path::PathBuf;

const PASS: &[u8] = b"correct horse battery staple";

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// `legacy_pbkdf2.pzm` was written by Prism 1.1.0 (commit 14728ff):
/// `prism pack in legacy_pbkdf2.pzm --level 3 --password 'correct horse battery staple'`
/// over `hello.txt` and `sub/data.bin`.
#[test]
fn legacy_pbkdf2_archive_still_opens() {
    let bytes = std::fs::read(fixture("legacy_pbkdf2.pzm")).unwrap();
    let h = parse_header_v1(&bytes).unwrap();
    assert_eq!(h.flags & (PZM_FLAG_ENCRYPTED | PZM_FLAG_KDF_ARGON2ID), PZM_FLAG_ENCRYPTED);
    assert_eq!((h.argon2, h.data_offset), (None, 24));

    assert_eq!(verify_archive_bytes_with_passphrase(&bytes, Some(PASS)), Ok(2));
    assert_eq!(
        verify_archive_bytes_with_passphrase(&bytes, Some(b"wrong")).err(),
        Some(IsaError::AuthFailed)
    );
    assert_eq!(
        MemoryArchiveReader::open_with_passphrase(&bytes, None).err(),
        Some(IsaError::AuthRequired)
    );

    let mut r = StreamArchiveReader::open_with_passphrase(&fixture("legacy_pbkdf2.pzm"), Some(PASS)).unwrap();
    let i = r.file_index_by_path("hello.txt").expect("hello.txt");
    let hello = std::fs::read(fixture("legacy_pbkdf2.hello.txt")).unwrap();
    assert_eq!(r.extract_file_by_index(i).unwrap(), hello);
    assert!(StreamArchiveReader::open_with_passphrase(&fixture("legacy_pbkdf2.pzm"), Some(b"wrong")).is_err());
}

fn pack(pass: &str) -> Vec<u8> {
    let files = vec![
        InputMemFile { path: "a.txt".into(), bytes: b"secret ".repeat(5000), mode: 0o644, mtime: 1 },
        InputMemFile { path: "b.bin".into(), bytes: (0..20_000u32).map(|i| (i * 7 % 251) as u8).collect(), mode: 0o644, mtime: 2 },
    ];
    let opts = PackOptions { level: 3, verify_after: true, passphrase: Some(pass.into()), parity: false };
    pack_files_to_vec_with_options(&files, &opts).unwrap().0
}

#[test]
fn new_archives_use_argon2id() {
    let bytes = pack("correct horse battery staple");
    let h = parse_header_v1(&bytes).unwrap();
    assert_ne!(h.flags & PZM_FLAG_KDF_ARGON2ID, 0);
    assert_eq!((h.argon2, h.data_offset), (Some(PZM_ARGON2_DEFAULT), 36));
    assert_eq!(verify_archive_bytes_with_passphrase(&bytes, Some(PASS)), Ok(2));
    assert_eq!(
        verify_archive_bytes_with_passphrase(&bytes, Some(b"correct horse battery stapl")).err(),
        Some(IsaError::AuthFailed)
    );

    let dir = std::env::temp_dir().join(format!("prism-kdf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("a.pzm");
    std::fs::write(&p, &bytes).unwrap();
    let mut r = StreamArchiveReader::open_with_passphrase(&p, Some(PASS)).unwrap();
    let i = r.file_index_by_path("a.txt").unwrap();
    assert_eq!(r.extract_file_by_index(i).unwrap(), b"secret ".repeat(5000));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tampered_kdf_headers_fail_cleanly() {
    let bytes = pack("pw");
    // Lower the cost an attacker might want: different key, so authentication fails.
    let mut cheap = bytes.clone();
    cheap[28..32].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(verify_archive_bytes_with_passphrase(&cheap, Some(b"pw")).err(), Some(IsaError::AuthFailed));
    // An absurd memory cost is rejected before anything is allocated.
    let mut huge = bytes.clone();
    huge[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        verify_archive_bytes_with_passphrase(&huge, Some(b"pw")),
        Err(IsaError::CorruptStream(_))
    ));
    // Dropping the KDF flag (what a 1.1 reader effectively does) cannot open it.
    let mut downgraded = bytes.clone();
    let f = u32::from_le_bytes(downgraded[4..8].try_into().unwrap()) & !PZM_FLAG_KDF_ARGON2ID;
    downgraded[4..8].copy_from_slice(&f.to_le_bytes());
    assert!(verify_archive_bytes_with_passphrase(&downgraded, Some(b"pw")).is_err());
}
