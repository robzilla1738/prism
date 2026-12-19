#![forbid(unsafe_code)]
//! End-to-end checks for JPEG recompression through the `DctAdaptive`
//! coefficient coder: a self-made baseline JPEG must peel, shrink, and come
//! back byte for byte, both in memory and through the file-based packer.

use prism_archive::{pack_files_to_vec_with_options, InputMemFile, PackOptions};
use prism_vm::archive_reader::MemoryArchiveReader;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

struct Bits {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl Bits {
    fn put(&mut self, v: u32, len: u32) {
        for i in (0..len).rev() {
            self.acc = (self.acc << 1) | ((v >> i) & 1);
            self.n += 1;
            if self.n == 8 {
                let b = self.acc as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0);
                }
                self.acc = 0;
                self.n = 0;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        while self.n != 0 {
            self.put(1, 1);
        }
        self.out
    }
}

fn category(v: i32) -> (u32, u32) {
    if v == 0 {
        return (0, 0);
    }
    let a = v.unsigned_abs();
    let size = 32 - a.leading_zeros();
    let bits = if v > 0 { v as u32 } else { (v - 1) as u32 & ((1 << size) - 1) };
    (size, bits)
}

fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let mut s = vec![0xFF, marker];
    s.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    s.extend_from_slice(body);
    s
}

/// A grayscale baseline JPEG with a smooth image's worth of coefficients.
/// DC uses twelve 4-bit codes and AC uses 162 8-bit codes, which is a valid
/// (if wasteful) Huffman table pair for every symbol baseline JPEG can emit.
fn make_baseline_jpeg(w: u16, h: u16, seed: u64) -> Vec<u8> {
    let quant: [u8; 64] = core::array::from_fn(|k| (2 + k / 2) as u8);
    let dc_vals: Vec<u8> = (0..12).collect();
    let mut ac_vals: Vec<u8> = vec![0x00, 0xF0];
    for run in 0..16u8 {
        for size in 1..=10u8 {
            ac_vals.push((run << 4) | size);
        }
    }
    let ac_code = |sym: u8| ac_vals.iter().position(|&v| v == sym).unwrap() as u32;

    let mut out = vec![0xFF, 0xD8];
    let mut dqt = vec![0u8];
    dqt.extend_from_slice(&quant);
    out.extend(segment(0xDB, &dqt));
    let mut sof = vec![8];
    sof.extend_from_slice(&h.to_be_bytes());
    sof.extend_from_slice(&w.to_be_bytes());
    sof.extend_from_slice(&[1, 1, 0x11, 0]);
    out.extend(segment(0xC0, &sof));
    let mut dht = vec![0x00];
    let mut counts = [0u8; 16];
    counts[3] = 12;
    dht.extend_from_slice(&counts);
    dht.extend_from_slice(&dc_vals);
    out.extend(segment(0xC4, &dht));
    let mut dht = vec![0x10];
    let mut counts = [0u8; 16];
    counts[7] = ac_vals.len() as u8;
    dht.extend_from_slice(&counts);
    dht.extend_from_slice(&ac_vals);
    out.extend(segment(0xC4, &dht));
    out.extend(segment(0xDA, &[1, 1, 0x00, 0, 63, 0]));

    let mut rng = seed;
    let mut next = move || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as i32
    };
    let (bw, bh) = ((w as usize + 7) / 8, (h as usize + 7) / 8);
    let mut bits = Bits { out: Vec::new(), acc: 0, n: 0 };
    let mut prev_dc = 0i32;
    for by in 0..bh {
        for bx in 0..bw {
            // Natural-order block: a smooth DC field plus low-frequency detail
            // that follows it, so neighboring blocks look alike.
            let mut blk = [0i32; 64];
            let fx = bx as f64 / bw as f64;
            let fy = by as f64 / bh as f64;
            blk[0] = ((fx * 6.0).sin() * 120.0 + (fy * 4.0).cos() * 80.0) as i32 + next() % 3;
            blk[1] = ((fy * 9.0).sin() * 6.0) as i32 + next() % 2;
            blk[8] = ((fx * 7.0).cos() * 5.0) as i32 + next() % 2;
            for &(r, c) in &[(1usize, 1usize), (0, 2), (2, 0), (0, 3), (3, 1)] {
                if next() % 3 == 0 {
                    blk[r * 8 + c] = next() % 5 - 2;
                }
            }
            let (size, b) = category(blk[0] - prev_dc);
            prev_dc = blk[0];
            bits.put(size, 4);
            bits.put(b, size);
            let mut run = 0u32;
            for k in 1..64 {
                let v = blk[ZIGZAG[k]];
                if v == 0 {
                    run += 1;
                    continue;
                }
                while run > 15 {
                    bits.put(ac_code(0xF0), 8);
                    run -= 16;
                }
                let (size, b) = category(v);
                bits.put(ac_code(((run as u8) << 4) | size as u8), 8);
                bits.put(b, size);
                run = 0;
            }
            if run > 0 {
                bits.put(ac_code(0x00), 8);
            }
        }
    }
    out.extend(bits.finish());
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn opts() -> PackOptions {
    PackOptions { level: 9, verify_after: true, passphrase: None, parity: false }
}

#[test]
fn self_made_jpegs_shrink_and_roundtrip_byte_exact() {
    for (w, h, seed) in [(16u16, 16u16, 1u64), (100, 60, 2), (640, 480, 3), (1203, 801, 4)] {
        let jpeg = make_baseline_jpeg(w, h, seed);
        let (pzm, stats) = pack_files_to_vec_with_options(
            &[InputMemFile { path: "p.jpg".into(), bytes: jpeg.clone(), mode: 0o644, mtime: 0 }],
            &opts(),
        )
        .unwrap();
        // Tiny files may stay raw when peeling would not pay for itself.
        if w >= 640 {
            assert_eq!(stats.jpegs_peeled, 1, "{w}x{h} did not peel");
        }
        let r = MemoryArchiveReader::open(&pzm).unwrap();
        assert_eq!(r.extract_file(0).unwrap(), jpeg, "{w}x{h} changed");
        if w >= 640 {
            assert!(
                pzm.len() * 100 < jpeg.len() * 80,
                "{w}x{h}: expected >20% shrinkage, got {} -> {}",
                jpeg.len(),
                pzm.len()
            );
        }
    }
}

#[test]
fn corrupted_jpeg_bytes_still_roundtrip() {
    let mut jpeg = make_baseline_jpeg(320, 240, 9);
    let mid = jpeg.len() / 2;
    jpeg[mid] ^= 0x5A;
    jpeg.truncate(jpeg.len() - 7);
    let (pzm, _) = pack_files_to_vec_with_options(
        &[InputMemFile { path: "bad.jpg".into(), bytes: jpeg.clone(), mode: 0o644, mtime: 0 }],
        &opts(),
    )
    .unwrap();
    let r = MemoryArchiveReader::open(&pzm).unwrap();
    assert_eq!(r.extract_file(0).unwrap(), jpeg);
}

/// Files above the 16 MiB streaming threshold that look like JPEGs are read
/// whole so they can be peeled. This used to spin forever in the ingest loop.
#[test]
fn jpeg_named_file_above_streaming_threshold_packs_and_roundtrips() {
    let dir = std::env::temp_dir().join(format!("prism-big-jpeg-{}", std::process::id()));
    let src = dir.join("in");
    let out = dir.join("out");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&src).unwrap();
    let mut bytes = make_baseline_jpeg(1203, 801, 11);
    let mut x = 0x2545_f491_4f6c_dd1du64;
    while bytes.len() < 17 * 1024 * 1024 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(src.join("big.jpg"), &bytes).unwrap();
    let pzm = dir.join("big.pzm");
    let stats = prism_archive::pack_path(&src, &pzm, 1).unwrap();
    assert_eq!(stats.files_packed, 1);
    prism_archive::unpack_path(&pzm, &out).unwrap();
    assert!(std::fs::read(out.join("big.jpg")).unwrap() == bytes);
    let _ = std::fs::remove_dir_all(&dir);
}

fn pdf_with_images(images: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    for (i, img) in images.iter().enumerate() {
        pdf.extend_from_slice(
            format!(
                "{} 0 obj\n<< /Type /XObject /Subtype /Image /Width 640 /Height 480 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
                i + 1,
                img.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(img);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }
    for k in 0..200 {
        pdf.extend_from_slice(format!("% filler line {k} for the page tree and fonts\n").as_bytes());
    }
    pdf.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    pdf
}

#[test]
fn jpeg_images_inside_pdf_are_peeled_and_spliced_back_exactly() {
    use prism_vm::archive_reader::FileFormula;
    let pdf = pdf_with_images(&[make_baseline_jpeg(640, 480, 21), make_baseline_jpeg(800, 600, 22)]);
    let (pzm, stats) = pack_files_to_vec_with_options(
        &[InputMemFile { path: "doc.pdf".into(), bytes: pdf.clone(), mode: 0o644, mtime: 0 }],
        &opts(),
    )
    .unwrap();
    assert_eq!(stats.jpegs_peeled, 2);
    let r = MemoryArchiveReader::open(&pzm).unwrap();
    match &r.index.files[0].formula {
        FileFormula::Spliced { inserts, .. } => assert_eq!(inserts.len(), 2),
        other => panic!("expected a spliced PDF, got {}", other.label()),
    }
    assert_eq!(r.extract_file(0).unwrap(), pdf);
    assert!(pzm.len() * 100 < pdf.len() * 85, "{} -> {}", pdf.len(), pzm.len());

    // A PDF whose only image is too small to bother with keeps the old path.
    let small = pdf_with_images(&[make_baseline_jpeg(16, 16, 23)]);
    let (pzm, _) = pack_files_to_vec_with_options(
        &[InputMemFile { path: "s.pdf".into(), bytes: small.clone(), mode: 0o644, mtime: 0 }],
        &opts(),
    )
    .unwrap();
    let r = MemoryArchiveReader::open(&pzm).unwrap();
    assert!(!matches!(r.index.files[0].formula, FileFormula::Spliced { .. }));
    assert_eq!(r.extract_file(0).unwrap(), small);
}
