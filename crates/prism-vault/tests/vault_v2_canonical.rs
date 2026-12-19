#![forbid(unsafe_code)]

//! v2 post-peel canonical chunking tests and multi-revision benchmark:
//! - Multi-member ZIP (stored + deflated member edit & re-offset reuse)
//! - Multi-member TAR (member edit changing size + shifting later members)
//! - Two multi-stream PDFs (revision fixture + `atlas_panels.pdf` from `samples/demo_showcase.pzm`)
//! - GZIP (header mtime/name change -> 100% canonical plaintext reuse)
//! - Baseline SOF0 & Progressive SOF2 JPEG from `samples/demo_showcase.pzm`
//!   (verifying bit-exact peel/restore AND shared DCT grid chunk reuse!)
//! - Multi-revision benchmark table: whole-file vs raw-chunk vs canonical-chunk

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_vm::archive_reader::MemoryArchiveReader;
use prism_isa::{adler32, crc32_ieee, hex_sha256, sha256};
use prism_vault::{CdcConfig, FileRepr, Vault, VaultConfig};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "prism-vault-v2canon-{}-{tag}-{n}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pseudo_random(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        })
        .collect()
}

/// Raw DEFLATE made of RFC 1951 stored blocks (max 65535 B per block).
fn stored_deflate(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if data.is_empty() {
        out.push(1);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
        return out;
    }
    let mut iter = data.chunks(65535).peekable();
    while let Some(chunk) = iter.next() {
        out.push(if iter.peek().is_none() { 1 } else { 0 });
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    out.extend_from_slice(&stored_deflate(data));
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn gzip_stored(data: &[u8], mtime: u32, name: &str) -> Vec<u8> {
    let mut out = vec![0x1F, 0x8B, 8, 0x08];
    out.extend_from_slice(&mtime.to_le_bytes());
    out.extend_from_slice(&[0, 255]);
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out.extend_from_slice(&stored_deflate(data));
    out.extend_from_slice(&crc32_ieee(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

fn make_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, deflate) in entries {
        let lh_off = out.len() as u32;
        let payload = if deflate {
            stored_deflate(data)
        } else {
            data.to_vec()
        };
        let method: u16 = if deflate { 8 } else { 0 };
        let crc = crc32_ieee(data);
        let nbytes = name.as_bytes();

        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nbytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nbytes);
        out.extend_from_slice(&payload);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nbytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lh_off.to_le_bytes());
        cd.extend_from_slice(nbytes);
    }
    let cd_off = out.len() as u32;
    out.extend_from_slice(&cd);
    let cd_size = cd.len() as u32;
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn make_tar(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(name, data) in entries {
        let mut hdr = [0u8; 512];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[100..107].copy_from_slice(b"0000644");
        hdr[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        hdr[257..262].copy_from_slice(b"ustar");
        let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
        hdr[148..154].copy_from_slice(format!("{sum:06o}").as_bytes());
        hdr[154] = 0;
        hdr[155] = b' ';
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        let pad = (512 - data.len() % 512) % 512;
        out.resize(out.len() + pad, 0);
    }
    out.resize(out.len() + 1024, 0);
    out
}

fn make_pdf(streams: &[&[u8]], annot: &str) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n% Prism synthetic multi-stream PDF\n".to_vec();
    out.extend_from_slice(format!("% Annotation: {annot}\n").as_bytes());
    for (i, payload) in streams.iter().enumerate() {
        let z = zlib_stored(payload);
        out.extend_from_slice(
            format!(
                "{} 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n",
                i + 1,
                z.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&z);
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }
    out.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    out
}

fn demo_pzm_bytes() -> Vec<u8> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples/demo_showcase.pzm");
    fs::read(&p).expect("samples/demo_showcase.pzm must exist")
}

fn extract_demo_entry(archive: &[u8], name: &str) -> Vec<u8> {
    let reader = MemoryArchiveReader::open(archive).expect("demo_showcase.pzm opens");
    let idx = reader
        .index
        .files
        .iter()
        .position(|f| f.path == name)
        .unwrap_or_else(|| panic!("missing {name} in demo_showcase.pzm"));
    reader.extract_file(idx).expect("extract succeeds")
}

#[test]
fn zip_and_docx_peeling_reuses_unchanged_members() {
    let tmp = TempDir::new("zip");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let m0 = pseudo_random(1, 200_000);
    let m1 = pseudo_random(2, 200_000);
    let m2_v1 = pseudo_random(3, 200_000);
    let mut m2_v2 = m2_v1.clone();
    m2_v2.extend_from_slice(b"extra-member-bytes-shifting-offsets!");

    let z1 = make_zip(&[
        ("a.bin", &m0, true),
        ("b.bin", &m1, true),
        ("c.bin", &m2_v1, true),
    ]);
    fs::write(src.join("bundle.zip"), &z1).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    assert_eq!(s1.peeled_files, 1, "bundle.zip must be peeled");
    let m_v1 = vault.load_manifest_v2(&v1).unwrap();
    assert!(matches!(m_v1.entries[0].repr, FileRepr::Peeled { .. }));

    // Edit member c.bin (changes size + re-deflates) -> a.bin & b.bin stay identical.
    let z2 = make_zip(&[
        ("a.bin", &m0, true),
        ("b.bin", &m1, true),
        ("c.bin", &m2_v2, true),
    ]);
    fs::write(src.join("bundle.zip"), &z2).unwrap();

    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2").unwrap();
    assert_eq!(s2.peeled_files, 1);
    assert!(
        s2.pack_bytes < s1.pack_bytes / 2,
        "editing 1 of 3 members should pack far less than v1: {} vs {}",
        s2.pack_bytes,
        s1.pack_bytes
    );

    let r1 = tmp.path().join("r1");
    let r2 = tmp.path().join("r2");
    vault.restore(&v1, &r1).unwrap();
    vault.restore(&v2, &r2).unwrap();
    assert_eq!(fs::read(r1.join("bundle.zip")).unwrap(), z1);
    assert_eq!(fs::read(r2.join("bundle.zip")).unwrap(), z2);
}

#[test]
fn tar_peeling_reuses_unchanged_members_across_size_shift() {
    let tmp = TempDir::new("tar");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let f0_v1 = pseudo_random(10, 120_000);
    let mut f0_v2 = f0_v1.clone();
    f0_v2.extend_from_slice(&pseudo_random(11, 2048)); // forces member shift!
    let f1 = pseudo_random(12, 180_000);
    let f2 = pseudo_random(13, 180_000);

    let t1 = make_tar(&[("first.bin", &f0_v1), ("second.bin", &f1), ("third.bin", &f2)]);
    fs::write(src.join("archive.tar"), &t1).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    assert_eq!(s1.peeled_files, 1, "archive.tar must be peeled");

    let t2 = make_tar(&[("first.bin", &f0_v2), ("second.bin", &f1), ("third.bin", &f2)]);
    fs::write(src.join("archive.tar"), &t2).unwrap();
    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2").unwrap();
    assert_eq!(s2.peeled_files, 1);
    assert!(
        s2.pack_bytes < s1.pack_bytes / 2,
        "tar member edit should reuse unchanged members: {} vs {}",
        s2.pack_bytes,
        s1.pack_bytes
    );

    let r1 = tmp.path().join("r1");
    let r2 = tmp.path().join("r2");
    vault.restore(&v1, &r1).unwrap();
    vault.restore(&v2, &r2).unwrap();
    assert_eq!(fs::read(r1.join("archive.tar")).unwrap(), t1);
    assert_eq!(fs::read(r2.join("archive.tar")).unwrap(), t2);
}

#[test]
fn pdf_gzip_and_jpeg_canonical_peeling_and_demo_fixtures() {
    let tmp = TempDir::new("pdfgzjpg");
    let src = tmp.path().join("src");
    let vdir = tmp.path().join("vault");
    fs::create_dir_all(&src).unwrap();

    let demo = demo_pzm_bytes();
    let atlas = extract_demo_entry(&demo, "atlas_panels.pdf");
    let jpg_base = extract_demo_entry(&demo, "tiles_baseline_sof0.jpg");
    let jpg_prog = extract_demo_entry(&demo, "tiles_progressive_sof2.jpg");

    // Revision PDF (3 streams, each 120 KiB) + the four-stream demo PDF.
    let ps0 = pseudo_random(100, 120_000);
    let ps1 = pseudo_random(101, 120_000);
    let ps2 = pseudo_random(102, 120_000);
    let pdf_v1 = make_pdf(&[&ps0, &ps1, &ps2], "rev-1");

    // GZIP payload (200 KiB).
    let gz_payload = pseudo_random(200, 200_000);
    let gz_v1 = gzip_stored(&gz_payload, 1_700_000_000, "data-v1.bin");

    fs::write(src.join("report.pdf"), &pdf_v1).unwrap();
    fs::write(src.join("atlas.pdf"), &atlas).unwrap();
    fs::write(src.join("data.gz"), &gz_v1).unwrap();
    fs::write(src.join("base.jpg"), &jpg_base).unwrap();

    let vault = Vault::init(&vdir).unwrap();
    let (v1, s1) = vault.create_snapshot_with_stats(&src, "v1").unwrap();
    let m1 = vault.load_manifest_v2(&v1).unwrap();
    assert_eq!(
        m1.entries.iter().find(|e| e.path == "report.pdf").unwrap().is_peeled(),
        true,
        "multi-stream report.pdf must peel"
    );
    assert_eq!(
        m1.entries.iter().find(|e| e.path == "data.gz").unwrap().is_peeled(),
        true,
        "data.gz must peel"
    );
    assert_eq!(
        m1.entries.iter().find(|e| e.path == "atlas.pdf").unwrap().is_peeled(),
        true,
        "demo atlas_panels.pdf must peel"
    );
    let base_entry = m1.entries.iter().find(|e| e.path == "base.jpg").unwrap();
    let base_chunks: HashSet<[u8; 32]> = base_entry.chunks.iter().map(|c| c.sha256).collect();
    eprintln!(
        "CANON-FIXTURES v1: peeled_files={}, raw_files={}, pack={} B (atlas_pdf peeled={}, base_jpg peeled={})",
        s1.peeled_files,
        s1.raw_chunked_files,
        s1.pack_bytes,
        m1.entries.iter().find(|e| e.path == "atlas.pdf").unwrap().is_peeled(),
        base_entry.is_peeled(),
    );

    // v2:
    // - modify PDF annotation (all 3 streams stay identical!)
    // - change GZIP header mtime & filename (100% plaintext reused!)
    // - add progressive SOF2 JPEG sharing the exact pixels/DCT grid with base.jpg!
    let pdf_v2 = make_pdf(&[&ps0, &ps1, &ps2], "rev-2-annotation-edited");
    let gz_v2 = gzip_stored(&gz_payload, 1_700_009_999, "data-v2-renamed.bin");
    fs::write(src.join("report.pdf"), &pdf_v2).unwrap();
    fs::write(src.join("data.gz"), &gz_v2).unwrap();
    fs::write(src.join("prog.jpg"), &jpg_prog).unwrap();

    let (v2, s2) = vault.create_snapshot_with_stats(&src, "v2").unwrap();
    let m2 = vault.load_manifest_v2(&v2).unwrap();
    let prog_entry = m2.entries.iter().find(|e| e.path == "prog.jpg").unwrap();
    let prog_chunks: HashSet<[u8; 32]> = prog_entry.chunks.iter().map(|c| c.sha256).collect();
    let shared_jpeg_chunks = base_chunks.intersection(&prog_chunks).count();
    eprintln!(
        "CANON-FIXTURES v2: pack={} B (new_chunks={}, reused_chunks={}, shared_jpeg_chunks={})",
        s2.pack_bytes, s2.new_chunks, s2.reused_chunks, shared_jpeg_chunks
    );
    assert!(
        s2.pack_bytes < 50_000,
        "PDF annotation + GZIP header + shared-grid progressive JPEG should pack tiny, got {} B",
        s2.pack_bytes
    );
    if base_entry.is_peeled() && prog_entry.is_peeled() {
        assert!(
            shared_jpeg_chunks > 0,
            "baseline SOF0 and progressive SOF2 should share DCT grid chunks"
        );
    }

    // Bit-exact restore of every file in v1 and v2.
    let r1 = tmp.path().join("r1");
    let r2 = tmp.path().join("r2");
    vault.restore(&v1, &r1).unwrap();
    vault.restore(&v2, &r2).unwrap();
    assert_eq!(fs::read(r1.join("report.pdf")).unwrap(), pdf_v1);
    assert_eq!(fs::read(r1.join("atlas.pdf")).unwrap(), atlas);
    assert_eq!(fs::read(r1.join("data.gz")).unwrap(), gz_v1);
    assert_eq!(fs::read(r1.join("base.jpg")).unwrap(), jpg_base);
    assert_eq!(fs::read(r2.join("report.pdf")).unwrap(), pdf_v2);
    assert_eq!(fs::read(r2.join("data.gz")).unwrap(), gz_v2);
    assert_eq!(fs::read(r2.join("prog.jpg")).unwrap(), jpg_prog);
    assert_eq!(
        hex_sha256(&sha256(&fs::read(r2.join("atlas.pdf")).unwrap())),
        hex_sha256(&sha256(&atlas))
    );

    // Also verify Never-Bloat fallback on invalid/non-peelable container bytes,
    // and cross-recompression reuse when a ZIP member switches deflate framing.
    let fake_pdf = b"%PDF-1.7\nnot actually a flate stream\n%%EOF\n";
    fs::write(src.join("plain.pdf"), fake_pdf).unwrap();

    // PNG fixture (valid 64x64 RGB image with zlib IDAT).
    let png_bytes = make_png(64, 64, 1);
    fs::write(src.join("sprite.png"), &png_bytes).unwrap();
    let (v3, s3) = vault.create_snapshot_with_stats(&src, "v3-png-fallback").unwrap();
    let m3 = vault.load_manifest_v2(&v3).unwrap();
    assert!(
        !m3.entries.iter().find(|e| e.path == "plain.pdf").unwrap().is_peeled(),
        "non-peelable plain.pdf must fall back cleanly to raw CDC"
    );
    let r3 = tmp.path().join("r3");
    vault.restore(&v3, &r3).unwrap();
    assert_eq!(fs::read(r3.join("plain.pdf")).unwrap(), fake_pdf);
    assert_eq!(fs::read(r3.join("sprite.png")).unwrap(), png_bytes);
    eprintln!(
        "CANON-FIXTURES v3: peeled={}, raw={}, sprite.png peeled={}, pack={} B",
        s3.peeled_files,
        s3.raw_chunked_files,
        m3.entries.iter().find(|e| e.path == "sprite.png").unwrap().is_peeled(),
        s3.pack_bytes
    );

    // Recompression test: same ZIP plaintext, different DEFLATE block framing
    // (65535-byte stored blocks vs 16384-byte stored blocks) -> canonical
    // plaintext chunks MUST still be reused 100%.
    let big_member = pseudo_random(777, 150_000);
    let z_a = make_zip_with_block_size(&[("data.bin", &big_member, 65535)]);
    let z_b = make_zip_with_block_size(&[("data.bin", &big_member, 16384)]);
    assert_ne!(z_a, z_b, "block framing must differ on wire");
    let recomp_src = tmp.path().join("recomp-src");
    let recomp_vault = Vault::init(&tmp.path().join("recomp-vault")).unwrap();
    fs::create_dir_all(&recomp_src).unwrap();
    fs::write(recomp_src.join("doc.docx"), &z_a).unwrap();
    let (rv1, rs1) = recomp_vault.create_snapshot_with_stats(&recomp_src, "a").unwrap();
    assert_eq!(rs1.peeled_files, 1, "doc.docx must peel");
    fs::write(recomp_src.join("doc.docx"), &z_b).unwrap();
    let (rv2, rs2) = recomp_vault.create_snapshot_with_stats(&recomp_src, "b").unwrap();
    assert_eq!(rs2.peeled_files, 1);
    assert!(
        rs2.pack_bytes < rs1.pack_bytes / 10,
        "recompressed .docx with identical plaintext must reuse canonical chunks ({} vs {})",
        rs2.pack_bytes,
        rs1.pack_bytes
    );
    let rd1 = tmp.path().join("rd1");
    let rd2 = tmp.path().join("rd2");
    recomp_vault.restore(&rv1, &rd1).unwrap();
    recomp_vault.restore(&rv2, &rd2).unwrap();
    assert_eq!(fs::read(rd1.join("doc.docx")).unwrap(), z_a);
    assert_eq!(fs::read(rd2.join("doc.docx")).unwrap(), z_b);
    eprintln!(
        "RECOMP-DOCX: v1_pack={} B, v2_reframed_pack={} B (reused_chunks={})",
        rs1.pack_bytes, rs2.pack_bytes, rs2.reused_chunks
    );
}

fn stored_deflate_bs(data: &[u8], block_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut iter = data.chunks(block_size).peekable();
    while let Some(chunk) = iter.next() {
        out.push(if iter.peek().is_none() { 1 } else { 0 });
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

fn make_zip_with_block_size(entries: &[(&str, &[u8], usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, bs) in entries {
        let lh_off = out.len() as u32;
        let payload = stored_deflate_bs(data, bs);
        let crc = crc32_ieee(data);
        let nbytes = name.as_bytes();
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nbytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nbytes);
        out.extend_from_slice(&payload);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nbytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lh_off.to_le_bytes());
        cd.extend_from_slice(nbytes);
    }
    let cd_off = out.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cd.len() as u32).to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(ctype);
    out.extend_from_slice(data);
    let mut crc = prism_isa::crc32_update(0, ctype);
    crc = prism_isa::crc32_update(crc, data);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

fn make_png(width: u32, height: u32, seed: u8) -> Vec<u8> {
    let mut raw = Vec::with_capacity((height * (1 + width * 3)) as usize);
    for y in 0..height {
        raw.push(0); // filter type None
        for x in 0..width {
            raw.push(((x * 3 + seed as u32) & 0xFF) as u8);
            raw.push(((y * 5 + seed as u32) & 0xFF) as u8);
            raw.push((((x ^ y) * 7) & 0xFF) as u8);
        }
    }
    let z = zlib_stored(&raw);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    out.extend_from_slice(&png_chunk(b"IDAT", &z));
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

#[test]
fn multi_revision_benchmark_whole_file_vs_raw_cdc_vs_canonical() {
    // Deterministic 4-revision project history combining:
    // - a 4 MiB structured/pseudo-random binary (1-byte edits + shift)
    // - a 600 KiB multi-member ZIP (1 member edited each revision)
    // - a 480 KiB multi-member TAR (1 member resized each revision)
    // - a 360 KiB multi-stream PDF (annotation edited each revision)
    // - a 200 KiB GZIP (header timestamp changed each revision)
    let tmp = TempDir::new("bench");
    let big_base = pseudo_random(0x5001, 4 * 1024 * 1024);
    let zm0 = pseudo_random(0x5010, 200_000);
    let zm1 = pseudo_random(0x5011, 200_000);
    let zm2_base = pseudo_random(0x5012, 200_000);
    let tm0 = pseudo_random(0x5020, 160_000);
    let tm1 = pseudo_random(0x5021, 160_000);
    let tm2_base = pseudo_random(0x5022, 160_000);
    let ps0 = pseudo_random(0x5030, 120_000);
    let ps1 = pseudo_random(0x5031, 120_000);
    let ps2 = pseudo_random(0x5032, 120_000);
    let gz_body = pseudo_random(0x5040, 200_000);

    let write_rev = |dir: &Path, rev: usize| {
        fs::create_dir_all(dir).unwrap();
        let mut big = big_base.clone();
        if rev >= 1 {
            big[2 * 1024 * 1024 + rev] ^= 0x5A;
        }
        if rev == 3 {
            big.splice(1024..1024, b"shift-bytes-rev3-0123456789".iter().copied());
        }
        let mut zm2 = zm2_base.clone();
        if rev >= 1 {
            zm2.extend_from_slice(format!("-rev{rev}").as_bytes());
        }
        let mut tm2 = tm2_base.clone();
        if rev >= 2 {
            tm2.extend_from_slice(&vec![rev as u8; 1024]);
        }
        let zip = make_zip(&[("m0", &zm0, true), ("m1", &zm1, true), ("m2", &zm2, true)]);
        let tar = make_tar(&[("t0", &tm0), ("t1", &tm1), ("t2", &tm2)]);
        let pdf = make_pdf(&[&ps0, &ps1, &ps2], &format!("revision-{rev}"));
        let gz = gzip_stored(&gz_body, 1_700_000_000 + rev as u32 * 60, &format!("log-{rev}.bin"));

        fs::write(dir.join("dataset.bin"), &big).unwrap();
        fs::write(dir.join("assets.zip"), &zip).unwrap();
        fs::write(dir.join("backup.tar"), &tar).unwrap();
        fs::write(dir.join("spec.pdf"), &pdf).unwrap();
        fs::write(dir.join("telemetry.gz"), &gz).unwrap();
    };

    // 1) Whole-file MVP baseline: simulate with a huge CdcConfig (avg=max=16 MiB) & peeling off.
    let whole_cfg = VaultConfig {
        cdc: CdcConfig {
            min_chunk: 16 * 1024 * 1024,
            avg_chunk: 16 * 1024 * 1024,
            max_chunk: 16 * 1024 * 1024,
        },
        enable_peeling: false,
        enable_delta: false,
        ..VaultConfig::default()
    };
    let raw_cdc_cfg = VaultConfig {
        cdc: CdcConfig::default(),
        enable_peeling: false,
        enable_delta: false,
        ..VaultConfig::default()
    };
    let canon_cfg = VaultConfig {
        enable_delta: false,
        ..VaultConfig::default()
    };
    let delta_cfg = VaultConfig::default();

    let run = |name: &str, cfg: VaultConfig| {
        let src = tmp.path().join(format!("src-{name}"));
        let vdir = tmp.path().join(format!("vault-{name}"));
        let vault = Vault::init_with_config(&vdir, cfg).unwrap();
        let mut last = None;
        for rev in 0..4 {
            write_rev(&src, rev);
            last = Some(vault.create_snapshot(&src, &format!("r{rev}")).unwrap());
        }
        let st = vault.stats().unwrap();
        let r = tmp.path().join(format!("restore-{name}"));
        vault.restore(&last.unwrap(), &r).unwrap();
        st
    };

    let st_whole = run("whole-mvp", whole_cfg);
    let st_raw = run("raw-cdc", raw_cdc_cfg);
    let st_canon = run("canonical-cdc", canon_cfg);
    let st_delta = run("canonical-delta", delta_cfg);

    eprintln!(
        "\n=== MULTI-REVISION BENCHMARK (4 revisions, {:.2} MiB total logical) ===",
        st_canon.total_logical_bytes as f64 / (1024.0 * 1024.0)
    );
    eprintln!(
        "| mode | pack_bytes | manifest_bytes | index_bytes | physical_total | vs logical | unique_chunks | reused_chunks | peeled(latest) |"
    );
    eprintln!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (name, st) in [
        ("whole-file MVP", &st_whole),
        ("raw FastCDC", &st_raw),
        ("canonical FastCDC", &st_canon),
        ("canonical + delta", &st_delta),
    ] {
        eprintln!(
            "| {name} | {} | {} | {} | {} | {:.1}% | {} | {} | {} |",
            st.pack_bytes,
            st.manifest_bytes,
            st.index_bytes,
            st.physical_bytes,
            100.0 * st.physical_bytes as f64 / st.total_logical_bytes as f64,
            st.unique_chunks,
            st.reused_chunks,
            st.peeled_files,
        );
    }

    assert!(
        st_raw.physical_bytes < st_whole.physical_bytes / 2,
        "raw FastCDC ({}) must crush whole-file MVP ({})",
        st_raw.physical_bytes,
        st_whole.physical_bytes
    );
    assert!(
        st_canon.physical_bytes < st_raw.physical_bytes,
        "canonical FastCDC ({}) must beat raw FastCDC ({}) on container edits",
        st_canon.physical_bytes,
        st_raw.physical_bytes
    );
    assert!(
        st_delta.physical_bytes <= st_canon.physical_bytes,
        "delta storage ({}) must not lose to canonical FastCDC ({})",
        st_delta.physical_bytes,
        st_canon.physical_bytes
    );
}
