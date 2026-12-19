#![forbid(unsafe_code)]

//! Seeded mutation fuzzing for the parts added in format 1.2 and the stream
//! codec: `DctAdaptive` coefficient streams, `Spliced` formulas (PDF images),
//! `.pzs` streams, generic cluster frames, and the JPEG / PDF peelers that
//! read untrusted input files during packing.
//!
//! Every decoder call runs under `catch_unwind`; a panic fails the test with
//! the seed and iteration that reproduce it. Where the format carries a
//! checksum (archives, `.pzs`), a successful decode must also return exactly
//! the original bytes.
//!
//! The default iteration count keeps `cargo test` fast. For a long run:
//! `PRISM_FUZZ_ITERS=200000 cargo test --release -p prism-archive --test fuzz_formats -- --nocapture`

mod common;

use common::jpeg_gen::{make_baseline_jpeg, pdf_with_images};
use prism_archive::stream::{compress, decompress, encode_block, StreamOptions};
use prism_archive::{pack_files_to_vec_with_options, verify_archive_bytes, InputMemFile, PackOptions};
use prism_vm::archive_reader::{FileFormula, MemoryArchiveReader};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

const SLOW: Duration = Duration::from_secs(5);

fn iters(default: usize) -> usize {
    std::env::var("PRISM_FUZZ_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// One random structural mutation: bit flips, byte overwrites, interesting
/// values, truncation, insertion, deletion, or duplicating a span.
fn mutate(rng: &mut Rng, seed: &[u8], skip_prefix: usize) -> Vec<u8> {
    let mut v = seed.to_vec();
    let rounds = 1 + rng.below(4);
    for _ in 0..rounds {
        if v.len() <= skip_prefix + 1 {
            v.push(rng.next() as u8);
            continue;
        }
        let at = skip_prefix + rng.below(v.len() - skip_prefix);
        match rng.below(8) {
            0 => v[at] ^= 1 << rng.below(8),
            1 => v[at] = rng.next() as u8,
            2 => v[at] = [0x00, 0xFF, 0x7F, 0x80, 0x01][rng.below(5)],
            3 => v.truncate(at),
            4 => {
                let n = 1 + rng.below(16);
                for _ in 0..n {
                    v.insert(at, rng.next() as u8);
                }
            }
            5 => {
                let end = (at + 1 + rng.below(32)).min(v.len());
                v.drain(at..end);
            }
            6 => {
                let end = (at + 1 + rng.below(64)).min(v.len());
                let span: Vec<u8> = v[at..end].to_vec();
                let dst = skip_prefix + rng.below(v.len() - skip_prefix);
                for (i, b) in span.into_iter().enumerate() {
                    v.insert(dst + i, b);
                }
            }
            _ => {
                // Overwrite a little-endian u32 with a large or boundary value.
                if at + 4 <= v.len() {
                    let val: u32 = [u32::MAX, 0x7FFF_FFFF, 0x0100_0000, 0, 1][rng.below(5)];
                    v[at..at + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
    }
    v
}

/// Runs `f` on `iters` mutations of each seed; fails on any panic or on a
/// single case slower than `SLOW`.
fn fuzz(name: &str, seeds: &[Vec<u8>], skip_prefix: usize, rng_seed: u64, n: usize, f: impl Fn(&[u8], usize)) {
    let mut rng = Rng(rng_seed);
    let start = Instant::now();
    let mut slowest = Duration::ZERO;
    for i in 0..n {
        let si = i % seeds.len();
        let input = mutate(&mut rng, &seeds[si], skip_prefix);
        let t = Instant::now();
        let r = catch_unwind(AssertUnwindSafe(|| f(&input, si)));
        let el = t.elapsed();
        slowest = slowest.max(el);
        if r.is_err() {
            panic!("[fuzz {}] panic at iteration {} (rng seed {:#x}, seed input {}, len {})", name, i, rng_seed, si, input.len());
        }
        assert!(el < SLOW, "[fuzz {}] iteration {} took {:?}", name, i, el);
    }
    eprintln!("[fuzz {}] {} cases in {:?}, slowest {:?}", name, n, start.elapsed(), slowest);
}

fn sample_text() -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..3000u32 {
        v.extend_from_slice(format!("{{\"id\":{},\"name\":\"item{}\",\"tags\":[\"a\",\"b{}\"]}}\n", i, i % 97, i % 7).as_bytes());
    }
    v
}

fn sample_binary() -> Vec<u8> {
    (0..60_000u32).flat_map(|i| ((i / 3) as u16 ^ 0x1234).to_le_bytes()).collect()
}

#[test]
fn fuzz_stream_codec() {
    let originals = vec![sample_text(), sample_binary(), Vec::new(), b"tiny".to_vec()];
    let mut seeds = Vec::new();
    let mut seed_orig = Vec::new();
    for (k, o) in originals.iter().enumerate() {
        for level in [1u8, 6] {
            let z = compress(o, StreamOptions { level, block_log: Some(16), workers: 1 }).unwrap();
            seeds.push(z);
            seed_orig.push(k);
        }
    }
    fuzz("stream", &seeds, 0, 0xF1, iters(3000), |input, si| {
        if let Ok(out) = decompress(input) {
            // CRC-protected: anything that decodes must be the original.
            assert_eq!(out, originals[seed_orig[si]], "stream decoded to different bytes");
        }
    });
}

#[test]
fn fuzz_cluster_frames() {
    let mut seeds = Vec::new();
    for data in [sample_text(), sample_binary()] {
        for level in [1u8, 4, 9] {
            seeds.push(encode_block(&data[..20_000], level));
        }
    }
    fuzz("frame", &seeds, 0, 0xF2, iters(3000), |input, _| {
        let _ = prism_vm::execute_cluster_frame(input);
    });
}

#[test]
fn fuzz_dct_adaptive_streams() {
    let mut seeds = Vec::new();
    let mut dims = Vec::new();
    for (w, h, s) in [(96u16, 64u16, 7u64), (40, 24, 8)] {
        let jpeg = make_baseline_jpeg(w, h, s);
        let peeled = prism_peel::peel_jpeg_v2_verified(&jpeg).expect("self-made JPEG peels");
        let quant = prism_peel::jpeg_component_quant_tables(&jpeg).expect("quant tables")[0];
        let c = &peeled.components[0];
        let (bw, bh) = (c.blocks_w as usize, c.blocks_h as usize);
        let coded = prism_vm::dct_adaptive::dct_adaptive_encode(&c.grid_le, bw, bh, &quant).expect("encodes");
        assert_eq!(prism_vm::dct_adaptive::dct_adaptive_decode(&coded, bw, bh, &quant, c.grid_le.len()).unwrap(), c.grid_le);
        seeds.push(coded);
        dims.push((bw, bh, quant, c.grid_le.len()));
    }
    fuzz("dct_adaptive", &seeds, 0, 0xF3, iters(2000), |input, si| {
        let (bw, bh, quant, len) = dims[si];
        if let Ok(out) = prism_vm::dct_adaptive::dct_adaptive_decode(input, bw, bh, &quant, len) {
            assert_eq!(out.len(), len);
        }
    });
}

#[test]
fn fuzz_peelers_on_jpeg_and_pdf_inputs() {
    let j1 = make_baseline_jpeg(96, 64, 11);
    let j2 = make_baseline_jpeg(33, 17, 12);
    let pdf = pdf_with_images(&[j1.clone(), j2.clone()]);
    let seeds = vec![j1, j2, pdf];
    fuzz("peel", &seeds, 0, 0xF4, iters(1500), |input, _| {
        // The `_verified` peelers rebuild the input and compare; a `Some`
        // result is a promise of an exact round trip.
        let _ = prism_peel::peel_jpeg_v2_verified(input);
        let _ = prism_peel::jpeg_component_quant_tables(input);
        for (s, e) in prism_peel::find_pdf_jpeg_streams(input) {
            assert!(s < e && e <= input.len());
        }
        let _ = prism_peel::peel_pdf_verified(input);
    });
}

#[test]
fn fuzz_spliced_formulas() {
    // Formulas are length-prefixed and decoded before any cluster is read;
    // mutate an encoded `Spliced` formula and evaluate whatever decodes.
    let jpeg = make_baseline_jpeg(640, 480, 21);
    let pdf = pdf_with_images(&[jpeg]);
    let files = vec![InputMemFile { path: "doc.pdf".into(), bytes: pdf.clone(), mode: 0o644, mtime: 0 }];
    let opts = PackOptions { level: 4, verify_after: true, passphrase: None, parity: false };
    let (pzm, _) = pack_files_to_vec_with_options(&files, &opts).unwrap();
    let reader = MemoryArchiveReader::open(&pzm).unwrap();
    let formula = reader.index.files[0].formula.clone();
    assert!(matches!(formula, FileFormula::Spliced { .. }), "expected a Spliced formula");
    let mut enc = Vec::new();
    formula.encode(&mut enc);
    let original_len = reader.index.files[0].original_size as usize;
    fuzz("spliced", &[enc], 0, 0xF5, iters(3000), |input, _| {
        let mut cur = 0;
        if let Ok(f) = FileFormula::decode(input, &mut cur) {
            // Whatever decodes must re-encode to bytes that decode the same way.
            let mut re = Vec::new();
            f.encode(&mut re);
            let mut c2 = 0;
            let again = FileFormula::decode(&re, &mut c2).expect("re-encoded formula decodes");
            let mut re2 = Vec::new();
            again.encode(&mut re2);
            assert_eq!(re, re2, "formula encoding is not stable");
            let mut cache: Vec<Option<Vec<u8>>> = vec![None; reader.index.clusters.len()];
            if let Ok(out) = reader.eval_formula(&f, &mut cache) {
                // Output stays bounded by what the formula claims to build.
                assert!(out.len() <= original_len.max(1 << 26));
            }
        }
    });
}

#[test]
fn fuzz_archives_with_new_formats() {
    let jpeg = make_baseline_jpeg(640, 480, 31);
    let pdf = pdf_with_images(&[make_baseline_jpeg(640, 480, 32)]);
    let text = sample_text();
    let files = vec![
        InputMemFile { path: "a.jpg".into(), bytes: jpeg.clone(), mode: 0o644, mtime: 0 },
        InputMemFile { path: "b.pdf".into(), bytes: pdf.clone(), mode: 0o644, mtime: 0 },
        InputMemFile { path: "c.json".into(), bytes: text.clone(), mode: 0o644, mtime: 0 },
    ];
    let opts = PackOptions { level: 6, verify_after: true, passphrase: None, parity: false };
    let (pzm, _) = pack_files_to_vec_with_options(&files, &opts).unwrap();
    let originals = [jpeg, pdf, text];
    // Skip the 4-byte magic so most cases reach the index and frames.
    fuzz("archive", &[pzm], 4, 0xF6, iters(600), |input, _| {
        if verify_archive_bytes(input).is_ok() {
            let r = MemoryArchiveReader::open(input).unwrap();
            let mut cache: Vec<Option<Vec<u8>>> = vec![None; r.index.clusters.len()];
            for f in &r.index.files {
                let out = r.eval_formula(&f.formula, &mut cache).unwrap();
                let k = ["a.jpg", "b.pdf", "c.json"].iter().position(|p| *p == f.path).expect("known path");
                assert_eq!(out, originals[k], "verified archive returned different bytes");
            }
        }
    });
}
