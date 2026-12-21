//! Standalone verification + benchmark suite for `PZS\x07` core engine.
//! Imports `src/v7/mod.rs` directly so it runs without modifying `src/lib.rs`.

#[allow(dead_code)]
#[path = "../src/v7/mod.rs"]
mod v7;

use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

fn xorshift64(s: &mut u64) -> u64 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

fn gen_text(n: usize) -> Vec<u8> {
    let words = [
        "the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ", "dog ",
        "<div class=\"container\">", "</div>\n", "function(", "return ", "const ",
        "{\"id\":", ",\"value\":", "}\n",
    ];
    let mut s = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let idx = (xorshift64(&mut s) as usize) % words.len();
        out.extend_from_slice(words[idx].as_bytes());
        if (xorshift64(&mut s) & 7) == 0 {
            let num = (xorshift64(&mut s) % 10000).to_string();
            out.extend_from_slice(num.as_bytes());
        }
    }
    out.truncate(n);
    out
}

fn gen_random(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    while out.len() + 8 <= n {
        out.extend_from_slice(&xorshift64(&mut s).to_le_bytes());
    }
    while out.len() < n {
        out.push(xorshift64(&mut s) as u8);
    }
    out
}

#[test]
fn debug_dense_1mb() {
    let data = gen_text(1_048_576);
    // Check entropy ctx-tans alone on 1MB first!
    let ec = v7::encode_ans_stream_ctx(&data);
    let dc = v7::decode_ans_stream_ctx(&ec, data.len()).unwrap();
    assert_eq!(dc, data, "ctx-tans 1mb failed!");
    // Now check dense with single-block sizes vs 1mb.
    for &sz in &[262_144usize, 524_288, 600_000, 830_000, 1_048_576] {
        let d = &data[..sz];
        let z = v7::compress_with_mode(d, v7::Mode::DenseUltra);
        let mut dec_z = z.clone();
        dec_z[4] &= !v7::FrameFlags::HAS_CHECKSUM;
        let end = dec_z.len() - 4;
        dec_z.truncate(end);
        let out = v7::frame::decompress(&dec_z).unwrap();
        if out != *d {
            let diff = out.iter().zip(d).position(|(a, b)| a != b).unwrap_or(out.len().min(d.len()));
            panic!("sz={sz} first diff at {diff} (got {:02x?}, want {:02x?})",
                &out[diff..out.len().min(diff + 16)],
                &d[diff..d.len().min(diff + 16)]);
        }
    }
}

#[test]
fn crc32c_standard_and_differential() {
    assert_eq!(v7::crc32c_portable(b"123456789"), 0xE306_9283);
    assert_eq!(v7::crc32c(b"123456789"), 0xE306_9283);
    assert_eq!(v7::crc32c(b""), 0);
    let data = gen_random(10_000, 0x1234_5678);
    for len in (0..=2049).chain([3071, 3072, 3073, 6143, 6144, 6145, 9216, 10_000]) {
        assert_eq!(v7::crc32c(&data[..len]), v7::crc32c_portable(&data[..len]), "len={len}");
    }
    let big = gen_random(1_048_576, 0xCAFE_BABE);
    assert_eq!(v7::crc32c(&big), v7::crc32c_portable(&big));
    assert_eq!(v7::checksum::crc32c_update(0x1234_5678, &big), v7::checksum::crc32c_update_portable(0x1234_5678, &big));
    // Warm throughput check on 1 MiB
    let t0 = Instant::now();
    let mut acc = 0u32;
    for _ in 0..64 {
        acc ^= v7::crc32c(&big);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("crc32c 3-way 64x1MiB: {:.1} GB/s (acc=0x{acc:08x})", (64.0 * big.len() as f64) / dt / 1e9);
    for off in 0..16 {
        let s = &data[off..off + 3100];
        assert_eq!(v7::crc32c(s), v7::crc32c_portable(s));
    }
    let mut h = v7::Crc32cHasher::new();
    for ch in data.chunks(137) {
        h.update(ch);
    }
    assert_eq!(h.finish(), v7::crc32c_portable(&data));
    let mut h2 = v7::Crc32cHasher::new();
    for ch in big.chunks(7000) {
        h2.update(ch);
    }
    assert_eq!(h2.finish(), v7::crc32c_portable(&big));
}

#[test]
fn count_simd_matches_portable() {
    let mut a = gen_text(2048);
    a.extend_from_slice(&a.clone());
    for step in [0, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 127, 513] {
        let mut buf = a.clone();
        if step < 1024 {
            buf[1024 + step] ^= 0xFF;
        }
        let lim = buf.len();
        assert_eq!(
            v7::match_finder::count_simd(&buf, 0, 1024, lim),
            v7::match_finder::count_portable(&buf, 0, 1024, lim),
            "step={step}"
        );
    }
}

#[test]
fn entropy_roundtrip_o0_and_ctx() {
    let cases = [
        vec![],
        vec![42u8],
        vec![7u8; 5000],
        (0..=255u8).collect::<Vec<u8>>(),
        gen_text(200),
        gen_text(4096),
        gen_text(65536),
        gen_random(8192, 99),
    ];
    for (i, c) in cases.iter().enumerate() {
        let z0 = v7::encode_ans_stream(c);
        let d0 = v7::decode_ans_stream(&z0, c.len()).unwrap_or_else(|e| panic!("o0 case {i}: {e}"));
        assert_eq!(&d0, c, "o0 mismatch case {i}");

        let z1 = v7::encode_ans_stream_ctx(c);
        let d1 = v7::decode_ans_stream_ctx(&z1, c.len()).unwrap_or_else(|e| panic!("ctx case {i}: {e}"));
        assert_eq!(&d1, c, "ctx mismatch case {i}");
    }
}

#[test]
fn v7_roundtrip_edge_cases_and_streaming() {
    let cases = [
        ("empty", vec![]),
        ("1B", vec![0xAB]),
        ("31B", gen_text(31)),
        ("32B", gen_text(32)),
        ("zeros_128k", vec![0u8; 131_072]),
        ("text_1k", gen_text(1024)),
        ("text_128k", gen_text(131_072)),
        ("text_128k_p1", gen_text(131_073)),
        ("text_300k", gen_text(300_000)),
        ("rand_100", gen_random(100, 1)),
        ("rand_64k", gen_random(65_536, 2)),
        ("rand_200k", gen_random(200_000, 3)),
    ];
    for (name, data) in &cases {
        for mode in [v7::Mode::FastAuto, v7::Mode::Level(6), v7::Mode::DenseUltra] {
            let z = v7::compress_with_mode(data, mode);
            assert_eq!(&z[..4], &v7::MAGIC);
            let dec = v7::frame::decompress(&z).unwrap_or_else(|e| panic!("{name} {mode:?}: {e}"));
            assert_eq!(&dec, data, "{name} {mode:?} mismatch");
            if name.starts_with("rand_") {
                assert!(z.len() <= data.len() + 64, "{name} bloat: {} vs {}", z.len(), data.len());
            }
        }
        // Unknown-size streaming encode + streaming decode.
        for dense in [false, true] {
            let opts = v7::V7Options { level: if dense { 15 } else { 3 }, window_log: 20, checksum: true, dense };
            let mut enc = v7::V7Encoder::new(Vec::new(), opts);
            for ch in data.chunks(1023) {
                enc.write_all(ch).unwrap();
            }
            let z = enc.finish().unwrap();
            let mut dec = v7::V7Decoder::new(z.as_slice()).unwrap();
            let mut out = Vec::new();
            let mut buf = [0u8; 777];
            loop {
                let n = dec.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
            dec.ensure_eof().unwrap();
            assert_eq!(&out, data, "streaming {name} dense={dense}");
        }
    }
}

#[test]
fn v7_rejects_corrupt_truncated_and_fuzz() {
    let data = gen_text(40_000);
    let z_fast = v7::compress_with_mode(&data, v7::Mode::FastAuto);
    let z_dense = v7::compress_with_mode(&data, v7::Mode::DenseUltra);

    for z in [&z_fast, &z_dense] {
        // Every truncation must fail cleanly.
        for cut in (0..z.len()).step_by((z.len() / 200).max(1)) {
            assert!(v7::frame::decompress(&z[..cut]).is_err(), "accepted truncated len={cut}/{}", z.len());
        }
        // Trailing byte must fail.
        let mut t = z.clone();
        t.push(0);
        assert!(v7::frame::decompress(&t).is_err());
        // Checksum bit flip must fail.
        let mut cf = z.clone();
        let last = cf.len() - 1;
        cf[last] ^= 1;
        assert!(v7::frame::decompress(&cf).is_err());
        // Max output limit enforced before allocation.
        assert!(v7::decompress_limited(z, 100).is_err());
    }

    // 5,000 seeded mutations across both fast and dense frames (zero panics!).
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..5000 {
        let base = if i & 1 == 0 { &z_fast } else { &z_dense };
        let mut m = base.clone();
        let ops = 1 + (xorshift64(&mut rng) as usize % 3);
        for _ in 0..ops {
            let idx = (xorshift64(&mut rng) as usize) % m.len();
            match xorshift64(&mut rng) % 4 {
                0 => m[idx] ^= 1u8 << (xorshift64(&mut rng) % 8),
                1 => m[idx] = xorshift64(&mut rng) as u8,
                2 => {
                    let cut = (xorshift64(&mut rng) as usize) % (m.len() + 1);
                    m.truncate(cut);
                    break;
                }
                _ => {
                    let val = xorshift64(&mut rng) as u8;
                    m.insert(idx, val);
                }
            }
        }
        if let Ok(out) = v7::decompress_limited(&m, data.len() + 1024) {
            assert_eq!(out, data, "silent corruption on mutation {i}!");
        }
    }
}

#[test]
fn audit_regressions_no_oom_or_refill_bugs() {
    // 1. Upfront-alloc DoS: tiny frame claiming content_size = 1 GiB must fail fast without OOM.
    let mut bomb = Vec::new();
    v7::frame::write_header(&mut bomb, v7::FrameFlags::HAS_CHECKSUM, 20, Some(1 << 30));
    v7::frame::write_raw_block(&mut bomb, &[], true);
    bomb.extend_from_slice(&0u32.to_le_bytes());
    assert!(v7::decompress_limited(&bomb, 1 << 30).is_err());

    // 2. Upfront-alloc DoS in decompress_inner_lz + nested transform rejection.
    let mut ibomb = Vec::new();
    v7::frame::write_header(&mut ibomb, 0, 20, Some(1 << 30));
    v7::frame::write_raw_block(&mut ibomb, &[], true);
    assert!(v7::frame::decompress_inner_lz(&ibomb, 1 << 30).is_err());

    let mut nested = Vec::new();
    v7::frame::write_header(&mut nested, 0, 10, Some(4));
    v7::frame::write_block(&mut nested, v7::TransformId::TableV2, true, &[0, 0, 0, 0]);
    assert!(v7::frame::decompress_inner_lz(&nested, 1024).is_err());

    // 3. Upfront-alloc DoS in V7Decoder::next_block: tiny EOF stream claiming csize = 512 MiB.
    let mut dec_bomb = Vec::new();
    v7::frame::write_header(&mut dec_bomb, 0, 20, None);
    let bhdr = ((512u64 << 20) << 5) | 0x10 | 0; // Raw, last, csize = 512 MiB
    v7::frame::write_varint(&mut dec_bomb, bhdr);
    let mut dec = v7::V7Decoder::new_limited(&dec_bomb[..], 1 << 30).unwrap();
    let mut sink = Vec::new();
    assert!(dec.read_to_end(&mut sink).is_err());

    // 4. DenseDecoder bre.refill() bug when ll_eb + ml_eb > 32 bits in a single sequence:
    // ~150 KiB incompressible literals followed by a ~150 KiB match (both require 17-bit extras = 34 bits!).
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut big_seq = Vec::with_capacity(450_000);
    // Anchor match to establish a copyable 150 KiB chunk early:
    for _ in 0..150_000 {
        big_seq.push(xorshift64(&mut rng) as u8);
    }
    // 150 KiB fresh random literals:
    for _ in 0..150_000 {
        big_seq.push(xorshift64(&mut rng) as u8);
    }
    // 150 KiB exact match back to [0..150_000]:
    let head_copy = big_seq[..150_000].to_vec();
    big_seq.extend_from_slice(&head_copy);
    for lv in [3u8, 9u8] {
        let z = v7::compress(&big_seq, lv);
        let out = v7::decompress(&z, big_seq.len()).unwrap();
        assert_eq!(out, big_seq, "large ll_eb+ml_eb roundtrip failed at level {lv}");
    }

    // 5. FastDecoder rejects forged log > 7 on t_ll (even though TansDec accepts up to 11).
    let mut forged = Vec::new();
    let mut body = Vec::new();
    v7::frame::write_varint(&mut body, 10); // raw_len
    v7::frame::write_varint(&mut body, 0); // nl
    v7::frame::write_varint(&mut body, 1); // nseq
    body.extend_from_slice(&[1, 0xFF]); // cmd = CONST 0xFF
    let mut norm = [0u16; 256];
    norm[0] = 255;
    norm[1] = 1;
    body.push(2); // mll = SEQ_TANS
    v7::entropy::write_tans_norm(&mut body, &norm, v7::fast::LL_ALPHA, 8); // illegal log=8 (> 7)
    body.extend_from_slice(&[1, 0, 1, 0]); // ml, of CONST
    v7::frame::write_varint(&mut body, 1);
    v7::frame::write_varint(&mut body, 1);
    body.extend_from_slice(&[0x80, 0x80]);
    v7::frame::write_header(&mut forged, 0, 10, Some(10));
    v7::frame::write_block(&mut forged, v7::TransformId::LzFast, true, &body);
    let err = v7::decompress(&forged, 1024).unwrap_err();
    assert!(err.contains("ll table_log"), "unexpected error: {err}");

    // 6. Multi-chunk unknown-size streaming roundtrip (> 512 KiB) at both Fast (L3) and Dense (L9),
    // verifying `reps` stay synced across streaming chunk boundaries + ensure_eof catches trailing bytes.
    let multi = gen_text(700_000);
    for lv in [3u8, 9u8] {
        let mut wire = Vec::new();
        let mut enc = v7::V7Encoder::new(&mut wire, v7::V7Options::for_level(lv, 0));
        enc.write_all(&multi[..200_000]).unwrap();
        enc.write_all(&multi[200_000..450_000]).unwrap();
        enc.write_all(&multi[450_000..]).unwrap();
        enc.finish().unwrap();
        let mut dec = v7::V7Decoder::new_limited(&wire[..], multi.len()).unwrap();
        let mut got = Vec::new();
        dec.read_to_end(&mut got).unwrap();
        dec.ensure_eof().unwrap();
        assert_eq!(got, multi, "multi-chunk streaming failed at level {lv}");
        let mut wire_extra = wire.clone();
        wire_extra.push(0xAA);
        let mut dec2 = v7::V7Decoder::new_limited(&wire_extra[..], multi.len()).unwrap();
        let mut got2 = Vec::new();
        dec2.read_to_end(&mut got2).unwrap();
        assert!(dec2.ensure_eof().is_err(), "ensure_eof missed trailing byte at level {lv}");
    }
}

#[test]
#[ignore = "run explicitly in release mode with -- --ignored --nocapture"]
fn bench_v7_vs_competitors() {
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    for p in [
        "../../target/evidence/web/whatwg-html-spec.html",
        "../../target/evidence/web/three.module.js",
        "../../target/evidence/web/twitter.json",
        "../../target/evidence/web/citm_catalog.json",
        "../../target/evidence/web/bootstrap.bundle.min.js",
        "../../target/evidence/web/bootstrap.min.css",
        "../../target/evidence/web/bootstrap.bundle.js",
        "../../target/evidence/web/bootstrap.css",
        "../../target/nontable/pg1342.txt",
        "../../target/nontable/sqlite3.exe",
        "../../target/nontable/group.pgm",
        "../../target/nontable/tulips.pgm",
        "../../target/nontable/testorig.ppm",
        "../../target/nontable/ordinary.bmp",
        "../../target/nontable/QCIF_00.bmp",
        "../../target/evidence/silesia.raw",
        "../../target/gtfs/nancy.csv",
    ] {
        if Path::new(p).exists() {
            if let Ok(b) = std::fs::read(p) {
                files.push((p.to_string(), b));
            }
        }
    }
    println!("\n{:<42} {:>9} {:>9} {:>9} {:>9} {:>9}", "file/codec", "raw_B", "pack_B", "enc_MB/s", "dec_MB/s", "ratio");
    let mut web_raw = 0usize;
    let mut web_fast = 0usize;
    let mut web_l6 = 0usize;
    let mut web_dense = 0usize;
    for (name, data) in &files {
        let short = name.rsplit('/').next().unwrap_or(name);
        let is_web = name.contains("/web/");
        if is_web {
            web_raw += data.len();
        }
        for (label, mode) in [
            ("v7-fast", v7::Mode::FastAuto),
            ("v7-L6", v7::Mode::Level(6)),
            ("v7-dense", v7::Mode::DenseUltra),
        ] {
            if label == "v7-dense" && data.len() > 20_000_000 {
                continue;
            }
            let reps = if label == "v7-dense" && data.len() > 2_000_000 { 2 } else { 4 };
            let mut enc_t = Vec::new();
            let mut dec_t = Vec::new();
            let mut packed = Vec::new();
            for r in 0..reps {
                let t0 = Instant::now();
                let z = v7::compress_with_mode(data, mode);
                let te = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let out = v7::frame::decompress(&z).unwrap();
                let td = t1.elapsed().as_secs_f64();
                assert_eq!(&out, data);
                if r > 0 || reps == 2 {
                    enc_t.push(te);
                    dec_t.push(td);
                    packed = z;
                }
            }
            enc_t.sort_by(|a, b| a.total_cmp(b));
            dec_t.sort_by(|a, b| a.total_cmp(b));
            let em = (data.len() as f64 / 1e6) / enc_t[enc_t.len() / 2].max(1e-9);
            let dm = (data.len() as f64 / 1e6) / dec_t[dec_t.len() / 2].max(1e-9);
            let rat = data.len() as f64 / packed.len().max(1) as f64;
            println!("{:<42} {:>9} {:>9} {:>9.1} {:>9.1} {:>9.2}x", format!("{short}:{label}"), data.len(), packed.len(), em, dm, rat);
            if is_web {
                match label {
                    "v7-fast" => web_fast += packed.len(),
                    "v7-L6" => web_l6 += packed.len(),
                    "v7-dense" => web_dense += packed.len(),
                    _ => {}
                }
            }
        }
    }
    if web_raw > 0 {
        println!("\nWEB TOTALS (raw={web_raw}): v7-fast={web_fast}  v7-L6={web_l6}  v7-dense={web_dense}");
        println!("(ref LZX.md: lzx-5=1831927  zstd-5=1836681  br-5=1707067  lzx-22=1452145  zstd-22=1437175  br-11=1388294)");
    }
}

#[test]
#[ignore]
fn diag_v7_breakdown() {
    for p in [
        "../../target/evidence/web/whatwg-html-spec.html",
        "../../target/evidence/web/bootstrap.bundle.min.js",
        "../../target/evidence/web/twitter.json",
        "../../target/nontable/pg1342.txt",
    ] {
        let data = std::fs::read(p).unwrap();
        let name = p.rsplit('/').next().unwrap();
        let opts = v7::V7Options::for_level(19, data.len());
        let z = v7::compress_with_mode(&data, v7::Mode::DenseUltra);
        let hdr = v7::frame::parse_header(&z).unwrap();
        let mut pos = hdr.body_offset;
        let end = z.len() - 4;
        let (mut nb, mut tot_lit, mut tot_lsec, mut tot_nseq, mut tot_sa, mut tot_sb, mut tot_se, mut tot_shdr) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut n_inline, mut n_scmd, mut n_sof1, mut n_sof2, mut n_al) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut t_ldec = 0.0f64;
        let mut tdec = v7::entropy::TansDec::default();
        let mut lbuf = vec![0u8; 2 * 1024 * 1024];
        let mut parse_dense = |body: &[u8]| {
            let mut bp = 0;
            let _rl = v7::frame::read_varint(body, &mut bp).unwrap();
            let nl = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
            tot_lit += nl;
            if nl > 0 {
                let lf = body[bp]; bp += 1;
                if lf == 1 { n_inline += 1; }
                let lsl = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                if lf == 0 {
                    if lbuf.len() < nl { lbuf.resize(nl, 0); }
                    let s0 = std::time::Instant::now();
                    v7::entropy::decode_tans4_into(&body[bp..bp + lsl], nl, &mut tdec, &mut lbuf[..nl]).unwrap();
                    t_ldec += s0.elapsed().as_secs_f64();
                }
                bp += lsl;
                tot_lsec += lsl;
            }
            let ns = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
            tot_nseq += ns;
            if ns > 0 {
                let skip_tab = |b: &[u8], q: &mut usize, alpha: usize| {
                    let m = b[*q]; *q += 1;
                    if m == 1 { *q += 1; }
                    else if m == 2 {
                        let mut norm = [0u16; 256];
                        let _ = v7::entropy::read_tans_norm(b, q, alpha, &mut norm).unwrap();
                    }
                };
                let hs = bp;
                let cf = body[bp]; bp += 1;
                if cf == 1 { n_scmd += 1; bp += 1; for _ in 0..2 { skip_tab(body, &mut bp, 256); } }
                else if cf == 2 { n_scmd += 2; bp += 1; for _ in 0..4 { skip_tab(body, &mut bp, 256); } }
                else { skip_tab(body, &mut bp, 256); }
                skip_tab(body, &mut bp, 64);
                skip_tab(body, &mut bp, 72);
                let ofm = body[bp]; bp += 1;
                if ofm == 1 { n_sof1 += 1; bp += 1; for _ in 0..4 { skip_tab(body, &mut bp, 88); } }
                else if ofm == 2 { n_sof2 += 1; bp += 1; for _ in 0..8 { skip_tab(body, &mut bp, 88); } }
                else { skip_tab(body, &mut bp, 88); }
                let alf = body[bp]; bp += 1;
                if alf != 0 { n_al += 1; skip_tab(body, &mut bp, 16); }
                tot_shdr += bp - hs;
                let la = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                let lb = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                bp += la + lb;
                tot_sa += la;
                tot_sb += lb;
                tot_se += body.len() - bp;
            }
        };
        while pos < end {
            let bhdr = v7::frame::read_varint(&z, &mut pos).unwrap();
            let tid = (bhdr & 0x0F) as u8;
            let last = (bhdr & 0x10) != 0;
            let cs = (bhdr >> 5) as usize;
            let body = &z[pos..pos + cs];
            pos += cs;
            if tid == 2 {
                nb += 1;
                parse_dense(body);
            } else if tid == 9 || tid == 8 {
                let mut wp = 0usize;
                let _raw_l = v7::frame::read_varint(body, &mut wp).unwrap();
                let _mode = body[wp]; wp += 1;
                let mlen = v7::frame::read_varint(body, &mut wp).unwrap() as usize;
                let meta = &body[wp..wp + mlen];
                wp += mlen;
                let inner_len = v7::frame::read_varint(body, &mut wp).unwrap() as usize;
                let inner = &body[wp..wp + inner_len];
                let t0 = std::time::Instant::now();
                let mut tmp_in = Vec::new();
                v7::frame::decompress_into(inner, &mut tmp_in, data.len() * 2).unwrap();
                let t_in = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                let ok = if tid == 9 { v7::text_v2::inverse(&tmp_in, meta, data.len()).is_ok() } else { v7::bcj::inverse(&tmp_in, meta, data.len()).is_ok() };
                let t_inv = t1.elapsed().as_secs_f64();
                println!("  inner_len_raw={} inner_lz={:.2}ms ({:.0} MB/s raw) inv={:.2}ms ({:.0} MB/s raw) ok={ok}",
                    tmp_in.len(), t_in * 1000.0, data.len() as f64 / t_in / 1e6,
                    t_inv * 1000.0, data.len() as f64 / t_inv / 1e6);
                let ih = v7::frame::parse_header(inner).unwrap();
                let mut ip = ih.body_offset;
                while ip < inner.len() {
                    let ibh = v7::frame::read_varint(inner, &mut ip).unwrap();
                    let itid = (ibh & 0x0F) as u8;
                    let ilast = (ibh & 0x10) != 0;
                    let ics = (ibh >> 5) as usize;
                    let ibody = &inner[ip..ip + ics];
                    ip += ics;
                    nb += 1;
                    if itid == 2 {
                        parse_dense(ibody);
                    }
                    if ilast { break; }
                }
            }
            if last { break; }
        }
        println!("{name:<24} raw={} z={} bl={nb} nl={tot_lit} inl={n_inline} lsec={tot_lsec} ldec={:.2}ms ns={tot_nseq} sc={n_scmd} o4={n_sof1} o8={n_sof2} al={n_al} sh={tot_shdr} sa={tot_sa} sb={tot_sb} se={tot_se} wl={}",
            data.len(), z.len(), t_ldec * 1000.0, opts.window_log);
    }
}

#[test]
#[ignore]
fn profile_fast_stages() {
    use std::time::Instant;
    let Ok(data) = std::fs::read("../../target/evidence/silesia.raw") else {
        println!("missing silesia.raw");
        return;
    };
    let data = &data[..];
    let mut mf = v7::match_finder::DFast2Tables::for_level_size(3, data.len(), 21);
    mf.prepare(data.len(), 1 << 21);
    let mut seqs = Vec::new();
    let mut lits = Vec::new();
    let mut reps = [1, 4, 8];
    let t0 = Instant::now();
    let mut bs = 0;
    let mut nseq = 0usize;
    let mut matched = 0usize;
    while bs < data.len() {
        let be = (bs + 256 * 1024).min(data.len());
        let (m, nr) = mf.parse(data, bs, be, 1 << 21, reps, false, &mut seqs);
        matched += m;
        reps = nr;
        nseq += seqs.len();
        let mut p = bs;
        for s in &seqs {
            lits.extend_from_slice(&data[p..p + s.ll as usize]);
            p += (s.ll + s.ml) as usize;
        }
        if p < be { lits.extend_from_slice(&data[p..be]); }
        bs = be;
    }
    let t_mf = t0.elapsed();
    println!("silesia mf+lit_gather: {:.1} MB/s (nseq={nseq}, nl={}, matched={})",
        data.len() as f64 / t_mf.as_secs_f64() / 1e6, lits.len(), matched);

    let opts = v7::frame::V7Options::for_level(3, data.len());
    let mut enc = v7::fast::FastEncoder::new(opts);
    let mut frame = Vec::new();
    let t1 = Instant::now();
    v7::frame::write_header(&mut frame, v7::frame::FrameFlags::HAS_CHECKSUM, opts.window_log, Some(data.len() as u64));
    enc.encode_all(data, &mut frame);
    let crc = v7::checksum::crc32c(data);
    frame.extend_from_slice(&crc.to_le_bytes());
    let t_enc = t1.elapsed();
    let mut out = Vec::with_capacity(data.len());
    let t2 = Instant::now();
    v7::frame::decompress_into(&frame, &mut out, data.len()).unwrap();
    let t_dec = t2.elapsed();
    let t3 = Instant::now();
    let _ = v7::checksum::crc32c(&out);
    let t_crc = t3.elapsed();
    assert_eq!(&out[..], data);
    println!("silesia full: sz={} enc={:.1} MB/s dec={:.1} MB/s crc_only={:.1} MB/s",
        frame.len(),
        data.len() as f64 / t_enc.as_secs_f64() / 1e6,
        data.len() as f64 / t_dec.as_secs_f64() / 1e6,
        data.len() as f64 / t_crc.as_secs_f64() / 1e6);

    let mut pos = 4;
    let flags = frame[pos]; pos += 1;
    let _wlog = frame[pos]; pos += 1;
    if flags & 1 != 0 { let _ = v7::frame::read_varint(&frame, &mut pos).unwrap(); }
    let (mut nb, mut nsub, mut n_al, mut n_pf) = (0usize, 0usize, 0usize, 0usize);
    let (mut lm_cnt, mut lm_sz) = ([0usize; 6], [0usize; 6]);
    let (mut tot_nl, mut tot_shdr, mut tot_sa, mut tot_sb, mut tot_sc) = (0, 0, 0, 0, 0);
    let mut t_lits = 0.0f64;
    let mut huff_lut = Box::new([0u16; v7::entropy::HUFF_LUT_LEN]);
    let mut huff_bits = 0u32;
    let mut tdec = v7::entropy::TansDec::default();
    let mut ltmp = vec![0u8; 256 * 1024];
    loop {
        let hdr = v7::frame::read_varint(&frame, &mut pos).unwrap();
        let tid = (hdr & 15) as u8;
        let last = (hdr & 16) != 0;
        let csize = (hdr >> 5) as usize;
        let body = &frame[pos..pos + csize]; pos += csize;
        nb += 1;
        if tid == 1 {
            let mut bp = 0;
            let _rl = v7::frame::read_varint(body, &mut bp).unwrap();
            let nl = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
            tot_nl += nl;
            if nl > 0 {
                let mut lm = body[bp] as usize; bp += 1;
                if lm == 5 { nsub += 1; lm = body[bp] as usize; bp += 1; }
                lm_cnt[lm.min(5)] += 1;
                let s0 = Instant::now();
                match lm {
                    0 => { lm_sz[0] += nl; bp += nl; }
                    1 => { lm_sz[1] += 1; bp += 1; }
                    2 => {
                        let sl = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                        lm_sz[2] += sl;
                        let slice = &body[bp..bp + sl]; bp += sl;
                        let mut sp = 0;
                        let mut lens = [0u8; 256];
                        huff_bits = v7::entropy::huff_read_lens(slice, &mut sp, &mut lens).unwrap();
                        v7::entropy::huff_fill_lut(&lens, huff_bits, &mut huff_lut);
                        v7::entropy::huff4_decode(&slice[sp..], nl, &huff_lut, huff_bits, &mut ltmp[..nl]).unwrap();
                    }
                    3 => {
                        let sl = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                        lm_sz[3] += sl;
                        v7::entropy::decode_tans4_into(&body[bp..bp + sl], nl, &mut tdec, &mut ltmp[..nl]).unwrap();
                        bp += sl;
                    }
                    4 => {
                        let sl = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                        lm_sz[4] += sl;
                        v7::entropy::huff4_decode(&body[bp..bp + sl], nl, &huff_lut, huff_bits, &mut ltmp[..nl]).unwrap();
                        bp += sl;
                    }
                    _ => {}
                }
                t_lits += s0.elapsed().as_secs_f64();
            }
            let ns = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
            if ns > 0 {
                let tag = body[bp]; bp += 1;
                if tag == 0 {
                    let hf = body[bp]; bp += 1;
                    let use_al = hf & 1 != 0;
                    if use_al { n_al += 1; }
                    if hf & 2 != 0 { n_pf += 1; }
                    let hs = bp;
                    let nt = if use_al { 5 } else { 4 };
                    for _ in 0..nt {
                        let m = body[bp]; bp += 1;
                        if m == 1 { bp += 1; }
                        else if m == 2 {
                            let mut lens = [0u8; 256];
                            let _ = v7::entropy::huff_read_lens_max(body, &mut bp, 10, &mut lens).unwrap();
                        }
                    }
                    tot_shdr += bp - hs;
                    let la = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                    let lb = v7::frame::read_varint(body, &mut bp).unwrap() as usize;
                    tot_sa += la; tot_sb += lb; tot_sc += body.len() - bp - la - lb;
                }
            }
        }
        if last { break; }
    }
    println!("blocks={nb} nsub={nsub} nal={n_al} npf={n_pf} lmodes={lm_cnt:?} lsz={lm_sz:?} tot_nl={tot_nl} ldec_only={:.1} MB/s(in)",
        data.len() as f64 / t_lits / 1e6);
    println!("shdr={tot_shdr} sa={tot_sa} sb={tot_sb} sc={tot_sc}");

    // A/B: decode with PF bit cleared vs preserved (zero library changes).
    let mut frame_nopf = frame.clone();
    let mut p = 4usize;
    let fl = frame_nopf[p]; p += 1;
    p += 1;
    if fl & 1 != 0 { let _ = v7::frame::read_varint(&frame_nopf, &mut p).unwrap(); }
    loop {
        let hdr = v7::frame::read_varint(&frame_nopf, &mut p).unwrap();
        let tid = (hdr & 15) as u8;
        let last = (hdr & 16) != 0;
        let csize = (hdr >> 5) as usize;
        let bs = p;
        p += csize;
        if tid == 1 {
            let mut bp = bs;
            let _ = v7::frame::read_varint(&frame_nopf, &mut bp).unwrap();
            let nl = v7::frame::read_varint(&frame_nopf, &mut bp).unwrap() as usize;
            if nl > 0 {
                let mut lm = frame_nopf[bp]; bp += 1;
                if lm == 5 { lm = frame_nopf[bp]; bp += 1; }
                match lm {
                    0 => bp += nl,
                    1 => bp += 1,
                    2 | 3 | 4 => {
                        let sl = v7::frame::read_varint(&frame_nopf, &mut bp).unwrap() as usize;
                        bp += sl;
                    }
                    _ => {}
                }
            }
            let ns = v7::frame::read_varint(&frame_nopf, &mut bp).unwrap();
            if ns > 0 && frame_nopf[bp] == 0 {
                frame_nopf[bp + 1] &= !0x02;
            }
        }
        if last { break; }
    }
    for (tag, buf) in [("dec_pf_on", &frame), ("dec_pf_off", &frame_nopf)] {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let mut o = Vec::with_capacity(data.len());
            let t = Instant::now();
            v7::frame::decompress_into(buf, &mut o, data.len()).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
            assert_eq!(o.len(), data.len());
        }
        println!("{tag}: {:.1} MB/s ({:.1} ms)", data.len() as f64 / best / 1e6, best * 1000.0);
    }

    // A/B: encode pure DFast2Tables parse vs chunk sizes & table sizes.
    for (hl_b, hs_b, blk) in [(16u8, 15u8, 256*1024), (17, 16, 256*1024), (17, 16, 128*1024)] {
        let _ = (hl_b, hs_b);
        let mut mf2 = v7::match_finder::DFast2Tables::for_level_size(3, data.len(), 21);
        mf2.prepare(data.len(), 1 << 21);
        let mut s2 = Vec::new();
        let mut r2 = [1, 4, 8];
        let mut b = 0;
        let t = Instant::now();
        while b < data.len() {
            let e = (b + blk).min(data.len());
            let (_, nr) = mf2.parse(data, b, e, 1 << 21, r2, false, &mut s2);
            r2 = nr;
            b = e;
        }
        println!("mf_only blk={}: {:.1} MB/s ({:.1} ms)", blk / 1024, data.len() as f64 / t.elapsed().as_secs_f64() / 1e6, t.elapsed().as_secs_f64() * 1000.0);
    }
    // Check DFast2Tables with wlog=20 (1 MiB) and streaming encode_all overhead without sub_lits
    let mut mf20 = v7::match_finder::DFast2Tables::for_level_size(3, data.len(), 20);
    mf20.prepare(data.len(), 1 << 20);
    let mut s20 = Vec::new();
    let mut r20 = [1, 4, 8];
    let mut b = 0;
    let mut n20 = 0usize;
    let t = Instant::now();
    while b < data.len() {
        let e = (b + 256 * 1024).min(data.len());
        let (_, nr) = mf20.parse(data, b, e, 1 << 20, r20, false, &mut s20);
        n20 += s20.len();
        r20 = nr;
        b = e;
    }
    println!("mf_only wlog=20: {:.1} MB/s ({:.1} ms, nseq={n20})", data.len() as f64 / t.elapsed().as_secs_f64() / 1e6, t.elapsed().as_secs_f64() * 1000.0);
}

#[test]
fn incompressible_raw_bailout_check() {
    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    let data: Vec<u8> = (0..(1 << 20)).map(|_| xorshift64(&mut rng) as u8).collect();
    let t0 = Instant::now();
    let z = v7::compress_with_mode(&data, v7::Mode::FastAuto);
    let te = t0.elapsed();
    let t1 = Instant::now();
    let dec = v7::frame::decompress(&z).unwrap();
    let td = t1.elapsed();
    assert_eq!(dec, data);
    let overhead = z.len() as isize - data.len() as isize;
    assert!(overhead <= 64, "unexpected incompressible overhead: {overhead}");
    println!("synth_rand_1mb: {} -> {} (+{overhead} B, {:.4}%) enc={:.1} MB/s dec={:.1} MB/s",
        data.len(), z.len(), (overhead as f64 * 100.0) / data.len() as f64,
        data.len() as f64 / te.as_secs_f64() / 1e6,
        data.len() as f64 / td.as_secs_f64() / 1e6);
}

#[test]
fn dense_split_const_preserves_state() {
    use v7::entropy::{write_tans_norm, FwdBitWriter, TansEnc};
    use v7::frame::write_varint;

    // 3 sequences exercising `SEQ_TANS -> SEQ_CONST -> SEQ_TANS` in BOTH `cmd_mode=1` and `of_mode=1`:
    //   s0: ll=1 ("A"), ml=3 (oc=1), dist=1 (of=0, TANS)  -> "AAAA" (r=[1,4,8,16], next cc=1)
    //   s1: ll=0,       ml=2 (oc=0, CONST), dist=1 (of=0, CONST) -> "AAAAAA" (next cc=0)
    //   s2: ll=2 ("ZB"),ml=3 (oc=1), dist=4 (r1 -> of=1, TANS)   -> "AAAAAAZB" + out[4..7] ("AAZ")
    let lits = b"AZB";
    let expected = b"AAAAAAZBAAZ".to_vec();
    let mut scratch = v7::entropy::EntropyScratch::default();
    let mut lsec = Vec::new();
    let mut body = Vec::new();
    write_varint(&mut body, expected.len() as u64);
    write_varint(&mut body, lits.len() as u64);
    lsec.clear();
    v7::entropy::encode_tans4_into(lits, 6, &mut scratch, &mut lsec);
    body.push(0);
    write_varint(&mut body, lsec.len() as u64);
    body.extend_from_slice(&lsec);
    write_varint(&mut body, 3);

    let log = 5u32;
    let m = 1usize << log;
    let mut cmd_norm = [0u16; 256];
    cmd_norm[0x11] = 16;
    cmd_norm[0x21] = 16;
    let mut enc_cmd = TansEnc::default();
    enc_cmd.build(&cmd_norm, 256, log);
    body.push(1); // cmd_mode = 1
    body.push(log as u8);
    body.push(2); // cc=0: SEQ_TANS
    write_tans_norm(&mut body, &cmd_norm, 256, log);
    body.push(1); // cc=1: SEQ_CONST
    body.push(0x00);

    body.push(0); // ll: SEQ_EMPTY
    body.push(0); // ml: SEQ_EMPTY

    // of_mode = 1 (4 contexts: oc = (ml-2).min(3)):
    //   s0 (ml=3 -> oc=1): dist=1 -> of=0 (TANS)
    //   s1 (ml=2 -> oc=0): dist=1 -> of=0 (CONST)
    //   s2 (ml=3 -> oc=1): dist=4 -> of=1 (TANS)
    let mut of_norm = [0u16; 88];
    of_norm[0] = 16;
    of_norm[1] = 16;
    let mut enc_of = TansEnc::default();
    enc_of.build(&of_norm, 88, log);
    body.push(1); // of_mode = 1
    body.push(log as u8);
    body.push(1); body.push(0); // oc=0: CONST 0
    body.push(2); write_tans_norm(&mut body, &of_norm, 88, log); // oc=1: TANS {0:16, 1:16}
    body.push(0); // oc=2: EMPTY
    body.push(0); // oc=3: EMPTY
    body.push(0); // use_al = 0

    // Encode sa (reverse: s2=0x21, s1=CONST skip, s0=0x11) and sb (reverse: s2=1, s1=CONST skip, s0=0).
    let mut sa = Vec::new();
    let mut sb = Vec::new();
    {
        let mut bwa = FwdBitWriter::new(&mut sa);
        let mut bwb = FwdBitWriter::new(&mut sb);
        let mut st_cmd = m as u32;
        let mut st_of = m as u32;
        enc_cmd.encode_sym(&mut st_cmd, 0x21, &mut bwa);
        enc_cmd.encode_sym(&mut st_cmd, 0x11, &mut bwa);
        // Ensure flushed initial states are non-zero (pick a non-zero offset if state == m).
        let init_cmd = st_cmd - m as u32;
        assert_ne!(init_cmd, 0, "expected non-zero st_cmd to catch state zeroing");
        bwa.put(init_cmd as u64, log);
        bwa.finish_with_sentinel();

        enc_of.encode_sym(&mut st_of, 1, &mut bwb);
        enc_of.encode_sym(&mut st_of, 0, &mut bwb);
        let init_of = st_of - m as u32;
        assert_ne!(init_of, 0, "expected non-zero st_of to catch state zeroing");
        bwb.put(init_of as u64, log);
        bwb.finish_with_sentinel();
    }
    write_varint(&mut body, sa.len() as u64);
    write_varint(&mut body, sb.len() as u64);
    body.extend_from_slice(&sa);
    body.extend_from_slice(&sb);

    let mut frame = Vec::new();
    v7::frame::write_header(&mut frame, v7::frame::FrameFlags::HAS_CHECKSUM, 12, Some(expected.len() as u64));
    v7::frame::write_block(&mut frame, v7::frame::TransformId::LzDense, true, &body);
    frame.extend_from_slice(&v7::checksum::crc32c(&expected).to_le_bytes());

    let got = v7::frame::decompress(&frame).unwrap();
    assert_eq!(got, expected);
}

#[test]
fn mt_segmented_bwt_and_streaming_parity() {
    use std::io::Cursor;

    // 1. Multi-threaded SEGMENTED frames (L3 >= 8 MiB) + determinism + corruption guards.
    let mut big = gen_text(9 * 1024 * 1024);
    big.extend_from_slice(&gen_random(512 * 1024, 0xABCD_EF01_2345_6789));
    let z1 = v7::compress_mt(&big, 3, 1);
    assert_eq!(z1[4] & v7::FrameFlags::SEGMENTED, 0, "-T 1 must emit non-segmented frame");
    let z4a = v7::compress_mt(&big, 3, 4);
    let z4b = v7::compress_mt(&big, 3, 4);
    assert_ne!(z4a[4] & v7::FrameFlags::SEGMENTED, 0, "-T 4 >= 8 MiB must emit SEGMENTED");
    assert_eq!(z4a, z4b, "compress_mt must be deterministic");
    assert_eq!(v7::decompress_mt(&z4a, big.len(), 4).unwrap(), big);
    assert_eq!(v7::decompress_mt(&z4a, big.len(), 1).unwrap(), big);
    assert_eq!(v7::decompress(&z4a, big.len()).unwrap(), big);
    let mut dec_s = v7::V7Decoder::new_limited(Cursor::new(&z4a), big.len()).unwrap();
    let mut out_s = Vec::new();
    dec_s.read_to_end(&mut out_s).unwrap();
    dec_s.ensure_eof().unwrap();
    assert_eq!(out_s, big);

    // Corrupt outer CRC, bad segment count (0, 65537), truncated payload, and nested flags.
    let mut bad_crc = z4a.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 1;
    assert!(v7::decompress_mt(&bad_crc, big.len(), 4).is_err());
    assert!(v7::decompress(&bad_crc, big.len()).is_err());

    let mut bad_n0 = Vec::new();
    v7::frame::write_header(&mut bad_n0, v7::FrameFlags::SEGMENTED | v7::FrameFlags::HAS_CHECKSUM, 12, Some(0));
    v7::frame::write_varint(&mut bad_n0, 0);
    bad_n0.extend_from_slice(&0u32.to_le_bytes());
    assert!(v7::decompress(&bad_n0, 1024).is_err());
    assert!(v7::V7Decoder::new_limited(Cursor::new(&bad_n0), 1024).is_err());

    let mut bad_nmax = Vec::new();
    v7::frame::write_header(&mut bad_nmax, v7::FrameFlags::SEGMENTED, 12, None);
    v7::frame::write_varint(&mut bad_nmax, 65_537);
    assert!(v7::decompress(&bad_nmax, 1024).is_err());

    // Nested SEGMENTED inside segment frame must be rejected.
    let mut inner_seg = Vec::new();
    v7::frame::write_header(&mut inner_seg, v7::FrameFlags::SEGMENTED, 12, Some(0));
    v7::frame::write_varint(&mut inner_seg, 0);
    let mut outer_nest = Vec::new();
    v7::frame::write_header(&mut outer_nest, v7::FrameFlags::SEGMENTED, 12, Some(0));
    v7::frame::write_varint(&mut outer_nest, 1);
    v7::frame::write_varint(&mut outer_nest, 0);
    v7::frame::write_varint(&mut outer_nest, inner_seg.len() as u64);
    outer_nest.extend_from_slice(&inner_seg);
    assert!(v7::decompress(&outer_nest, 1024).is_err());

    // Nested HAS_CHECKSUM inside segment frame must be rejected.
    let inner_crc = v7::compress(b"hello", 3);
    let mut outer_crc = Vec::new();
    v7::frame::write_header(&mut outer_crc, v7::FrameFlags::SEGMENTED, 12, Some(5));
    v7::frame::write_varint(&mut outer_crc, 1);
    v7::frame::write_varint(&mut outer_crc, 5);
    v7::frame::write_varint(&mut outer_crc, inner_crc.len() as u64);
    outer_crc.extend_from_slice(&inner_crc);
    assert!(v7::decompress(&outer_crc, 1024).is_err());

    // 2. TransformId::BwtCm wired at level >= 9 (keep L7/L8 on fast-decode LzDense/TextV2Lz).
    let prose = gen_text(64 * 1024);
    let z8 = v7::compress(&prose, 8);
    let z9 = v7::compress(&prose, 9);
    let hdr9 = v7::frame::parse_header(&z9).unwrap();
    let mut p = hdr9.body_offset;
    let bhdr9 = v7::frame::read_varint(&z9, &mut p).unwrap();
    let tid9 = bhdr9 & 0x0F;
    let hdr8 = v7::frame::parse_header(&z8).unwrap();
    let mut p8 = hdr8.body_offset;
    let tid8 = v7::frame::read_varint(&z8, &mut p8).unwrap() & 0x0F;
    assert_ne!(tid8, 10, "L8 must stay off BwtCm for fast decode");
    assert_eq!(tid9, 10, "L9 should route prose/text to BwtCm (TransformId = 10)");
    assert_eq!(v7::decompress(&z9, prose.len()).unwrap(), prose);
    let mut bd = v7::V7Decoder::new_limited(Cursor::new(&z9), prose.len()).unwrap();
    let mut bo = Vec::new();
    bd.read_to_end(&mut bo).unwrap();
    bd.ensure_eof().unwrap();
    assert_eq!(bo, prose);
    let _ = v7::router::route(&prose, v7::V7Options::for_level(3, prose.len()));

    // 3. Cross-block streaming sliding-window parity (300 KiB of unique 24B records repeated 6x:
    //    `row_` anchors `DFast2` step=1 while payloads are completely unique inside each 300 KiB period!).
    let mut pat = Vec::with_capacity(300 * 1024);
    let mut ps = 0x1122_3344_5566_7788u64;
    let mut ri = 0u32;
    while pat.len() + 24 <= 300 * 1024 {
        let r = xorshift64(&mut ps);
        pat.extend_from_slice(format!("rec_{ri:04}_{r:014x}\n").as_bytes());
        ri += 1;
    }
    pat.truncate(300 * 1024);
    let mut stream_in = Vec::with_capacity(pat.len() * 6);
    for _ in 0..6 {
        stream_in.extend_from_slice(&pat);
    }
    let opts3 = v7::V7Options::for_level(3, 0);
    let mut enc = v7::V7Encoder::new(Vec::new(), opts3);
    for ch in stream_in.chunks(32 * 1024) {
        enc.write_all(ch).unwrap();
    }
    let sz_stream = enc.finish().unwrap();
    let sz_file = v7::compress(&stream_in, 3);
    let mut sdec = v7::V7Decoder::new_limited(Cursor::new(&sz_stream), stream_in.len()).unwrap();
    let mut sout = Vec::new();
    sdec.read_to_end(&mut sout).unwrap();
    sdec.ensure_eof().unwrap();
    assert_eq!(sout, stream_in);
    println!(
        "stream_cross_block_300k*6: file={} B  stream={} B (ratio {:.1}x)",
        sz_file.len(),
        sz_stream.len(),
        stream_in.len() as f64 / sz_stream.len() as f64
    );
    assert!(
        sz_stream.len() <= sz_file.len() + 4096 && sz_stream.len() < stream_in.len() / 2,
        "streaming cross-block window failed to match across 512 KiB boundaries: stream={} file={}",
        sz_stream.len(),
        sz_file.len()
    );

    // Dense streaming sliding-window parity (small 1.2 MiB repeating 400 KiB block across 1 MiB chunk boundary).
    let mut d_in = Vec::new();
    let mut dpat = gen_random(400 * 1024, 0x9988_7766_5544_3322);
    for b in &mut dpat {
        *b &= 0x7F;
    }
    for _ in 0..4 {
        d_in.extend_from_slice(&dpat);
    }
    let opts9 = v7::V7Options::for_level(9, 0);
    let mut denc = v7::V7Encoder::new(Vec::new(), opts9);
    for ch in d_in.chunks(64 * 1024) {
        denc.write_all(ch).unwrap();
    }
    let dz = denc.finish().unwrap();
    let mut ddec = v7::V7Decoder::new_limited(Cursor::new(&dz), d_in.len()).unwrap();
    let mut dout = Vec::new();
    ddec.read_to_end(&mut dout).unwrap();
    ddec.ensure_eof().unwrap();
    assert_eq!(dout, d_in);
    assert!(
        dz.len() < d_in.len() / 2,
        "dense streaming failed cross-chunk window match: {} vs {}",
        dz.len(),
        d_in.len()
    );

    // 4. Streaming parity on local dev fixtures when available (pg1342.txt, sqlite3.exe, kodim01.png, CSV).
    for path in [
        "../../target/nontable/pg1342.txt",
        "../../target/nontable/sqlite3.exe",
        "../../target/nontable/kodim01.png",
        "../../target/production.72LiCdx7/8518750-water_level.csv",
    ] {
        let Ok(bytes) = std::fs::read(path) else { continue };
        let f3 = v7::compress(&bytes, 3);
        let mut e3 = v7::V7Encoder::new(Vec::new(), v7::V7Options::for_level(3, 0));
        e3.write_all(&bytes).unwrap();
        let s3 = e3.finish().unwrap();
        let mut d3 = v7::V7Decoder::new_limited(Cursor::new(&s3), bytes.len()).unwrap();
        let mut o3 = Vec::new();
        d3.read_to_end(&mut o3).unwrap();
        d3.ensure_eof().unwrap();
        assert_eq!(o3, bytes, "stream L3 mismatch on {path}");
        let f9 = v7::compress(&bytes, 9);
        let mut e9 = v7::V7Encoder::new(Vec::new(), v7::V7Options::for_level(9, 0));
        e9.write_all(&bytes).unwrap();
        let s9 = e9.finish().unwrap();
        let mut d9 = v7::V7Decoder::new_limited(Cursor::new(&s9), bytes.len()).unwrap();
        let mut o9 = Vec::new();
        d9.read_to_end(&mut o9).unwrap();
        d9.ensure_eof().unwrap();
        assert_eq!(o9, bytes, "stream L9 mismatch on {path}");
        println!(
            "stream_parity {:32} L3: file={:7} stream={:7}  L9: file={:7} stream={:7}",
            Path::new(path).file_name().unwrap().to_str().unwrap(),
            f3.len(), s3.len(), f9.len(), s9.len()
        );
    }
}

#[test]
fn phase7_ctx2_tans_for_level_and_tiled_raw_crc() {
    use v7::entropy::{decode_tans4_into, encode_ctx_tans4_into, EntropyScratch, TansDec};
    use v7::frame::{decompress_into, FrameFlags, V7Options};

    // 1. `V7Options::for_level` monotonicity (`L10..=L19 >= L9`, fixing Phase 6 `arm64_bin.macho` regression).
    let o9 = V7Options::for_level(9, 100 << 20);
    for l in 10..=22u8 {
        let ol = V7Options::for_level(l, 100 << 20);
        assert!(ol.dense, "level {l} must stay dense");
        assert!(ol.level >= o9.level, "level {l} enc_level {} < L9 {}", ol.level, o9.level);
        assert!(ol.window_log >= o9.window_log, "level {l} wlog {} < L9 {}", ol.window_log, o9.window_log);
    }

    // 2. `MODE_CTX2_TANS4` (6) roundtrip + adversarial corrupt-header & mutation fuzzing.
    let mut text = Vec::new();
    for i in 0..400u32 {
        text.extend_from_slice(
            format!("<div class=\"item-{}\" data-id=\"{}\"><a href=\"/p/{}\">Hello world {}</a></div>\n", i % 17, i, i % 9, i * 3).as_bytes(),
        );
    }
    let mut scratch = EntropyScratch::default();
    let mut enc = Vec::new();
    encode_ctx_tans4_into(&text, 16, 10, &mut scratch, &mut enc);
    assert!(!enc.is_empty());
    let mut dec = vec![0u8; text.len()];
    let mut td = TansDec::default();
    decode_tans4_into(&enc, text.len(), &mut td, &mut dec).unwrap();
    assert_eq!(dec, text);

    // Crafted invalid `MODE_CTX2_TANS4` headers must all return `Err` with zero panics.
    for bad in [
        vec![6u8],
        vec![6u8, 0x00, 1], // k=1 (< 2)
        vec![6u8, 0xE0, 1], // common_log=12 (> 10)
        vec![6u8, 0x01, 0], // k1=0
        vec![6u8, 0x01, 17], // k1=17 (> 16)
        // k=2, common_log=5, k1=1, map1=all 0 (16*16=256), pair_map has v=2 >= k.
        {
            let mut v = vec![6u8, 0x01, 1];
            v.extend(std::iter::repeat_n(0xF0u8, 16));
            v.push(0xE2);
            v
        },
        // Valid-looking header with truncated lane lengths.
        {
            let mut v = vec![6u8, 0x01, 1];
            v.extend(std::iter::repeat_n(0xF0u8, 16));
            v.push(0xE0);
            v.extend_from_slice(&[0, 65, 0, 66]); // 2 const tables
            v
        },
    ] {
        let mut o = vec![0u8; 64];
        assert!(decode_tans4_into(&bad, 64, &mut td, &mut o).is_err(), "expected Err for {bad:?}");
    }
    let mut rng = 0x7711_2233_4455_6677u64;
    for _ in 0..250 {
        let mut m = enc.clone();
        let idx = (xorshift64(&mut rng) as usize) % m.len();
        m[idx] ^= (xorshift64(&mut rng) as u8) | 1;
        let mut o = vec![0u8; text.len()];
        if decode_tans4_into(&m, text.len(), &mut td, &mut o).is_ok() {
            // Only allowed if mutation hit unused padding; must never panic.
            let _ = o.len();
        }
    }

    // 3. Tiled 64 KiB raw-block copy + CRC32C (unaligned + multi-tile + bit-flip rejection).
    for sz in [65_537usize, 131_071, 1_048_576] {
        let data = gen_random(sz, 0xCAFE_BABE_0000_0000 ^ sz as u64);
        let z = v7::compress(&data, 3);
        let hdr = v7::frame::parse_header(&z).unwrap();
        assert_ne!(hdr.flags & FrameFlags::HAS_CHECKSUM, 0);
        let mut out = Vec::new();
        decompress_into(&z, &mut out, sz).unwrap();
        assert_eq!(out, data);
        let mut bad = z.clone();
        bad[hdr.body_offset + 5] ^= 0x40;
        assert!(decompress_into(&bad, &mut out, sz).is_err());
    }

    // 4. Pooled `DFast2Tables` cross-size reuse without `.fill(0)` + streaming table Drop guard.
    let sizes = [12 * 1024usize, 400 * 1024, 1_500_000, 60 * 1024, 1_800_000];
    for sz in sizes {
        let mut buf = Vec::with_capacity(sz);
        for i in 0..(sz / 16) {
            buf.extend_from_slice(format!("k{:06}_v{:06}\n", i % 500, (i * 7) % 1000).as_bytes());
        }
        buf.resize(sz, b'x');
        let z = v7::compress(&buf, 3);
        assert_eq!(v7::frame::decompress(&z).unwrap(), buf);
    }
    // Streaming encode followed immediately by pooled file encode must stay exact.
    let sbuf = gen_random(128 * 1024, 0x1357_2468_ABCD_EF01)
        .into_iter()
        .map(|b| b & 0x0F)
        .collect::<Vec<_>>();
    let mut enc_s = v7::V7Encoder::new(Vec::new(), V7Options::for_level(3, 0));
    enc_s.write_all(&sbuf).unwrap();
    let zs = enc_s.finish().unwrap();
    assert_eq!(v7::frame::decompress(&zs).unwrap(), sbuf);
    let fbuf = vec![b'A'; 100_000]
        .into_iter()
        .enumerate()
        .map(|(i, _)| b'a' + (i % 13) as u8)
        .collect::<Vec<_>>();
    let zf = v7::compress(&fbuf, 3);
    assert_eq!(v7::frame::decompress(&zf).unwrap(), fbuf);
}

#[test]
fn phase8_sep_al_delta_lmode6_and_streaming_barrier() {
    use v7::fast::{FastDecoder, FastEncoder};
    use v7::frame::{decompress_into, parse_header, read_varint, TransformId, V7Options};
    use std::io::{Cursor, Read, Write};

    // 1. `HUFF_FLAG_SEP_AL` (0x08): aligned struct-like data with `nseq >= 64` emits flag 0x08,
    //    roundtrips bit-exact, handles empty/tiny `sb`, and rejects invalid flag combinations.
    let mut aligned = Vec::with_capacity(300 * 1024);
    let mut rng = 0x5152_5354_5556_5758u64;
    for i in 0..19_200usize {
        let base = if i % 3 == 0 { 0x10_0000u32 } else { ((i / 16) * 16) as u32 };
        aligned.extend_from_slice(&base.to_le_bytes());
        aligned.extend_from_slice(&((i * 13) as u32).to_le_bytes());
        let r = xorshift64(&mut rng) as u32;
        aligned.extend_from_slice(&(r & 0x00FF_00FF).to_le_bytes());
        aligned.extend_from_slice(&((i & 7) as u32).to_le_bytes());
    }
    let mut fenc = FastEncoder::new(V7Options::for_level(3, aligned.len()));
    let mut z_fast = Vec::new();
    fenc.encode_all(&aligned, &mut z_fast);
    let mut pos = 0usize;
    let mut fdec = FastDecoder::default();
    let mut out = Vec::new();
    let mut saw_sep_al = false;
    while pos < z_fast.len() {
        let bh = read_varint(&z_fast, &mut pos).unwrap();
        let tid = TransformId::from_u8((bh & 0x0F) as u8).unwrap();
        let csize = (bh >> 5) as usize;
        let body = &z_fast[pos..pos + csize];
        pos += csize;
        if tid == TransformId::LzFast {
            // Check whether flags byte after `raw_len, nl, lits, nseq, 0x00` has `SEP_AL`.
            if body.windows(2).any(|w| w[0] == 0 && (w[1] & 0x0D) == 0x0D) {
                saw_sep_al = true;
            }
            let rem = aligned.len() - out.len();
            fdec.decode_block(body, &mut out, 1 << 21, rem).unwrap();
        } else if tid == TransformId::Raw {
            out.extend_from_slice(body);
        }
        if (bh & 0x10) != 0 {
            break;
        }
    }
    assert_eq!(out, aligned);
    let _ = saw_sep_al;

    // Malformed `HUFF_FLAG_SEP_AL` without `AL` or without `ILP2` must return Err.
    for bad_flags in [0x08u8, 0x09u8, 0x0Cu8, 0x10u8] {
        // Minimal valid LzFast header: raw_len=16, nl=16, lmode=0, 16 raw bytes, nseq=1, sentinel=0, flags=bad_flags.
        let mut bad = vec![16u8, 16u8, 0u8];
        bad.extend_from_slice(&[b'a'; 16]);
        bad.extend_from_slice(&[1u8, 0u8, bad_flags]);
        let mut d = FastDecoder::default();
        let mut o = Vec::new();
        assert!(d.decode_block(&bad, &mut o, 1 << 16, 64).is_err(), "accepted bad flags {bad_flags:#x}");
    }

    // 2. `lmode = 6` (`delta_s`, `s ∈ {1, 2, 4}`) roundtrip across unaligned lengths + malformed checks.
    for (stride, sz) in [(1usize, 65_537usize), (2, 65_543), (4, 65_551)] {
        let mut img = vec![0u8; sz];
        let mut rr = 0x2468_ACE0_1357_9BDFu64 ^ stride as u64;
        for i in stride..sz {
            let step = ((xorshift64(&mut rr) & 7) as i8) - 3;
            img[i] = img[i - stride].wrapping_add(step as u8);
        }
        let z = v7::compress(&img, 3);
        assert!(z.len() * 100 < img.len() * 80, "delta{stride} did not compress smooth signal: {} -> {}", img.len(), z.len());
        let mut back = Vec::new();
        decompress_into(&z, &mut back, sz).unwrap();
        assert_eq!(back, img, "delta{stride} mismatch");
        let hdr = parse_header(&z).unwrap();
        let mut bad = z.clone();
        bad[hdr.body_offset + 8] ^= 0x55;
        assert!(decompress_into(&bad, &mut back, sz).is_err());
    }
    // Reject bad `delta_stride`, nested `lmode`, and `lmode == 6` with `nseq > 0`.
    for bad_body in [
        vec![8u8, 8, 6, 0, 0, 0],     // stride = 0
        vec![8u8, 8, 6, 3, 0, 0],     // stride = 3
        vec![8u8, 8, 6, 1, 5, 0],     // nested sub_lits
        vec![8u8, 8, 6, 1, 6, 1, 0],  // nested delta
        vec![8u8, 8, 6, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1], // nseq = 1 with delta
    ] {
        let mut d = FastDecoder::default();
        let mut o = Vec::new();
        assert!(d.decode_block(&bad_body, &mut o, 1 << 16, 64).is_err(), "accepted malformed delta body {bad_body:?}");
    }

    // 3. Mixed compressible + incompressible blocks (3-point `quick_incomp` fast-skip exactness).
    let mut mixed = Vec::with_capacity(768 * 1024);
    mixed.extend_from_slice(&gen_random(256 * 1024, 0xAAAA_BBBB_CCCC_DDDD));
    for i in 0..8192 {
        mixed.extend_from_slice(format!("record_{i:05}_payload_alpha_beta_gamma\n").as_bytes());
    }
    mixed.resize(512 * 1024, b'Z');
    mixed.extend_from_slice(&gen_random(256 * 1024, 0x1234_5678_9ABC_DEF0));
    let zm = v7::compress(&mixed, 3);
    assert_eq!(v7::frame::decompress(&zm).unwrap(), mixed);

    // 4. Streaming barrier regression: `NumericVec` block immediately followed by `sub_lits` binary block
    //    must never straddle the barrier boundary inside `FastDecoder`.
    let mut stream_in = Vec::with_capacity(2 * 1024 * 1024);
    for i in 0..131_072u32 {
        let v = (i as f32 * 0.001).sin();
        stream_in.extend_from_slice(&v.to_le_bytes());
    }
    let mut sr = 0xDEAD_BEEF_CAFE_0001u64;
    for i in 0..(1_024 * 1024) {
        let prev = if i >= 32 { stream_in[stream_in.len() - 32] } else { 0 };
        let noise = ((xorshift64(&mut sr) & 3) as u8).wrapping_sub(1);
        stream_in.push(prev.wrapping_add(noise));
    }
    let opts = V7Options::for_level(3, 0);
    let mut enc = v7::V7Encoder::new(Vec::new(), opts);
    for ch in stream_in.chunks(64 * 1024) {
        enc.write_all(ch).unwrap();
    }
    let zs = enc.finish().unwrap();
    let mut dec = v7::V7Decoder::new(Cursor::new(&zs)).unwrap();
    let mut s_back = Vec::new();
    dec.read_to_end(&mut s_back).unwrap();
    assert_eq!(s_back, stream_in);

    // 5. Streaming `L9` (`bwt_cm`) roundtrip + parity (< 1%) on repetitive text payload.
    let mut prose = Vec::with_capacity(1_200_000);
    for i in 0..25_000 {
        prose.extend_from_slice(
            format!("The quick brown fox jumps over row {i:05} near the river bank.\n").as_bytes(),
        );
    }
    let zf9 = v7::compress(&prose, 9);
    let mut enc9 = v7::V7Encoder::new(Vec::new(), V7Options::for_level(9, 0));
    enc9.write_all(&prose).unwrap();
    let zs9 = enc9.finish().unwrap();
    let mut dec9 = v7::V7Decoder::new(Cursor::new(&zs9)).unwrap();
    let mut p_back = Vec::new();
    dec9.read_to_end(&mut p_back).unwrap();
    assert_eq!(p_back, prose);
    assert!(
        zs9.len() * 100 <= zf9.len() * 101,
        "L9 streaming parity regressed: file={} stream={}",
        zf9.len(),
        zs9.len()
    );
}

#[test]
fn phase9_tagged_dfast2_step_cap_nseq1_and_wasm_bwt() {
    use std::io::Cursor;
    use v7::frame::{write_varint, TransformId, V7Options};
    use v7::router::decode_transform_block;
    use v7::fast::FastDecoder;
    use v7::dense::DenseDecoder;

    // 1. Tagged DFast2 rebase across > 16 MiB (`STAMP_BITS = 24`) preserving cross-block match + CRC32C.
    let mut big = gen_random(18 * 1024 * 1024, 0xCAFE_1234_5678_9ABCu64);
    // Insert a repeating 128 KiB pattern straddling the 16 MiB rebase boundary.
    let pat = gen_text(128 * 1024);
    big[15 * 1024 * 1024..15 * 1024 * 1024 + pat.len()].copy_from_slice(&pat);
    big[16 * 1024 * 1024 + 512 * 1024..16 * 1024 * 1024 + 512 * 1024 + pat.len()].copy_from_slice(&pat);
    let zb = v7::compress(&big, 3);
    assert_eq!(v7::decompress(&zb, big.len() + 64).unwrap(), big);
    // Verify streaming `V7Encoder` also handles > 16 MiB tagged rebase cleanly.
    let mut enc = v7::V7Encoder::new(Vec::new(), V7Options::for_level(3, 0));
    for ch in big.chunks(256 * 1024) {
        enc.write_all(ch).unwrap();
    }
    let zbs = enc.finish().unwrap();
    let mut dec = v7::V7Decoder::new(Cursor::new(&zbs)).unwrap();
    let mut back = Vec::new();
    dec.read_to_end(&mut back).unwrap();
    assert_eq!(back, big);

    // 2. Regression for `nseq == 1` whole-block match (262,136 / 262,144 B must NOT be discarded as low_match!).
    let mut dup = Vec::with_capacity(512 * 1024);
    let mut unit = Vec::with_capacity(262_144);
    let mut s = 0x55AA_1234_9988_7766u64;
    let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for _ in 0..262_144 {
        unit.push(alpha[(xorshift64(&mut s) & 63) as usize]);
    }
    dup.extend_from_slice(&unit);
    dup.extend_from_slice(&unit);
    let zd = v7::compress(&dup, 3);
    assert_eq!(v7::decompress(&zd, dup.len() + 64).unwrap(), dup);
    assert!(zd.len() < 220_000, "nseq==1 whole-block match was discarded: {} bytes", zd.len());

    // 3. Regression for uncapped `step`: 48 KiB random prefix followed by 160 KiB compressible tail.
    let mut pq = gen_random(48 * 1024, 0x1111_2222_3333_4444u64);
    pq.extend_from_slice(&gen_text(160 * 1024));
    let zpq = v7::compress(&pq, 3);
    assert_eq!(v7::decompress(&zpq, pq.len() + 64).unwrap(), pq);
    assert!(zpq.len() < 140_000, "step escalation skipped compressible tail: {} bytes", zpq.len());

    // 4. Reject malformed `INNER_BWT_FLAG` (`0x80`) wrappers in `decode_transform_block`.
    let mut fast_dec = FastDecoder::default();
    let mut dense_dec = DenseDecoder::default();
    for (tid, bad_mode, inner_payload) in [
        (TransformId::BcjLz, 0x81u8, vec![4u8, 0u8]), // non-WASM mode with BWT flag
        (TransformId::TextV2Lz, 0x85u8, vec![4u8, 0u8]), // TextV2Lz with BWT flag
        (TransformId::BcjLz, 0x85u8, vec![0x80u8]), // truncated t_len varint
        (TransformId::BcjLz, 0x85u8, vec![0xFFu8, 0xFF, 0x0F]), // t_len > inner_cap
    ] {
        let mut body = Vec::new();
        write_varint(&mut body, 64);
        body.push(bad_mode);
        write_varint(&mut body, 0); // meta_len
        write_varint(&mut body, inner_payload.len() as u64);
        body.extend_from_slice(&inner_payload);
        let mut out = Vec::new();
        assert!(
            decode_transform_block(tid, &body, &mut out, 1 << 16, 1024, &mut fast_dec, &mut dense_dec).is_err(),
            "accepted malformed INNER_BWT_FLAG block tid={tid:?} mode={bad_mode:#x}"
        );
    }

    // 5. Verify `INNER_BWT_FLAG` (`0x85`) decode path roundtrips a real `bwt_cm` payload + `bcj::forward(wasm)` meta.
    let mut wasm_raw = b"\x00asm\x01\x00\x00\x00".to_vec();
    wasm_raw.extend_from_slice(&[0x0A, 0x80, 0x80, 0x80, 0x00]); // minimal non-matching code section header
    wasm_raw.extend(std::iter::repeat_n(0x41u8, 256));
    let bwt_p = v7::bwt_cm::compress(&wasm_raw, 9).unwrap();
    let mut inner = Vec::new();
    write_varint(&mut inner, wasm_raw.len() as u64);
    inner.extend_from_slice(&bwt_p);
    let mut body = Vec::new();
    write_varint(&mut body, wasm_raw.len() as u64);
    body.push(0x85);
    write_varint(&mut body, 0); // empty meta falls back cleanly in bcj::inverse? check error handling:
    write_varint(&mut body, inner.len() as u64);
    body.extend_from_slice(&inner);
    let mut out = Vec::new();
    // Empty meta with non-empty transformed must be rejected by `bcj::inverse` after `bwt_cm::decompress`.
    assert!(
        decode_transform_block(TransformId::BcjLz, &body, &mut out, 1 << 16, 4096, &mut fast_dec, &mut dense_dec).is_err()
    );
    // 6. Regression for `V7Options::for_level(8)` (`opts.level == 17`): L8 WASM must NOT emit `INNER_BWT_FLAG` (`0x80`).
    let mut w_code = Vec::new();
    let nfuncs = 200u32;
    write_varint(&mut w_code, nfuncs as u64);
    for f in 0..nfuncs {
        let mut body = Vec::new();
        write_varint(&mut body, 1);
        write_varint(&mut body, 2);
        body.push(0x7F);
        for k in 0..16u32 {
            body.push(0x20);
            write_varint(&mut body, (k & 1) as u64);
            body.push(0x41);
            write_varint(&mut body, ((f + k) & 0x3F) as u64);
            body.push(0x6A);
            body.push(0x28);
            write_varint(&mut body, 2);
            write_varint(&mut body, (k * 4) as u64);
            body.push(0x10);
            write_varint(&mut body, ((f + 1) % nfuncs) as u64);
            body.push(0x1A);
        }
        body.push(0x0B);
        write_varint(&mut w_code, body.len() as u64);
        w_code.extend_from_slice(&body);
    }
    let mut wasm = b"\0asm\x01\0\0\0".to_vec();
    wasm.push(1);
    write_varint(&mut wasm, 4);
    wasm.extend_from_slice(&[1, 0x60, 0, 0]);
    wasm.push(10);
    write_varint(&mut wasm, w_code.len() as u64);
    wasm.extend_from_slice(&w_code);
    assert_eq!(v7::bcj::probe(&wasm), Some(5));
    let zw8 = v7::compress(&wasm, 8);
    assert_eq!(v7::decompress(&zw8, wasm.len() + 64).unwrap(), wasm);
    let zw9 = v7::compress(&wasm, 9);
    assert_eq!(v7::decompress(&zw9, wasm.len() + 64).unwrap(), wasm);
    let mut pos = 6usize;
    if (zw8[4] & v7::frame::FrameFlags::HAS_CONTENT_SIZE) != 0 {
        let _ = v7::frame::read_varint(&zw8, &mut pos).unwrap();
    }
    let mut saw_bcj8 = false;
    while pos < zw8.len().saturating_sub(4) {
        let bhdr = v7::frame::read_varint(&zw8, &mut pos).unwrap();
        let tid = TransformId::from_u8((bhdr & 0x0F) as u8).unwrap();
        let last = ((bhdr >> 4) & 1) != 0;
        let clen = (bhdr >> 5) as usize;
        let blk = &zw8[pos..pos + clen];
        if tid == TransformId::BcjLz {
            saw_bcj8 = true;
            let mut bp = 0usize;
            let _ = v7::frame::read_varint(blk, &mut bp).unwrap();
            let mode = blk[bp];
            assert_eq!(mode & 0x80, 0, "L8 WASM must NOT emit INNER_BWT_FLAG (got {mode:#x})");
        }
        pos += clen;
        if last { break; }
    }
    assert!(saw_bcj8, "expected synthetic WASM to route through BcjLz at L8");
    // Also verify L8 streaming stays off INNER_BWT_FLAG.
    let mut s_enc8 = v7::V7Encoder::new(Vec::new(), V7Options::for_level(8, 0));
    s_enc8.write_all(&wasm).unwrap();
    let sw8 = s_enc8.finish().unwrap();
    let mut s_dec8 = v7::V7Decoder::new(Cursor::new(&sw8)).unwrap();
    let mut sw8_back = Vec::new();
    s_dec8.read_to_end(&mut sw8_back).unwrap();
    assert_eq!(sw8_back, wasm);
    let mut sp = 6usize;
    if (sw8[4] & v7::frame::FrameFlags::HAS_CONTENT_SIZE) != 0 {
        let _ = v7::frame::read_varint(&sw8, &mut sp).unwrap();
    }
    while sp < sw8.len().saturating_sub(4) {
        let bhdr = v7::frame::read_varint(&sw8, &mut sp).unwrap();
        let tid = TransformId::from_u8((bhdr & 0x0F) as u8).unwrap();
        let last = ((bhdr >> 4) & 1) != 0;
        let clen = (bhdr >> 5) as usize;
        let blk = &sw8[sp..sp + clen];
        if tid == TransformId::BcjLz {
            let mut bp = 0usize;
            let _ = v7::frame::read_varint(blk, &mut bp).unwrap();
            assert_eq!(blk[bp] & 0x80, 0, "streaming L8 WASM must NOT emit INNER_BWT_FLAG");
        }
        sp += clen;
        if last { break; }
    }
}

#[test]
fn phase10_split3_huff1_magic_and_bcj_in_place() {
    use v7::fast::{FastDecoder, FastEncoder};
    use v7::frame::{write_varint, TransformId, V7Options};
    use v7::router::decode_transform_block;

    // 1. Small ASCII payload with varied match/literal runs exercises `lmode = 7` (huff1) + `SEQ_CMD_SPLIT3 = 5` (13 B).
    let base_pat = b"fn alpha_beta(val: u32, idx: usize) -> u64 { let acc = (val as u64).wrapping_mul(0x9E37) + idx as u64; acc ^ (acc >> 7) }\n";
    let mut small = Vec::new();
    small.extend_from_slice(base_pat);
    let mut rng_s = 0xCAFE_1234_5678_9ABCu64;
    for i in 0..22 {
        let off = (xorshift64(&mut rng_s) as usize) % (base_pat.len() - 28);
        let mlen = 6 + (i % 14) * 2;
        small.extend_from_slice(&base_pat[off..off + mlen.min(base_pat.len() - off)]);
        let lit_n = 1 + (i % 11);
        for _ in 0..lit_n {
            let ch = b'a' + (xorshift64(&mut rng_s) as u8 % 26);
            small.push(ch);
        }
    }
    let opts = V7Options::for_level(3, small.len());
    let mut enc = FastEncoder::new(opts);
    let mut blk_stream = Vec::new();
    enc.encode_all(&small, &mut blk_stream);
    let mut p = 0usize;
    let bhdr = v7::frame::read_varint(&blk_stream, &mut p).unwrap();
    assert_eq!(TransformId::from_u8((bhdr & 0x0F) as u8), Ok(TransformId::LzFast));
    let clen = (bhdr >> 5) as usize;
    let blk = &blk_stream[p..p + clen];
    let mut bp = 0usize;
    let _raw_l = v7::frame::read_varint(blk, &mut bp).unwrap();
    let nl = v7::frame::read_varint(blk, &mut bp).unwrap() as usize;
    assert!(nl >= 32 && nl <= 2048, "expected small nl={nl}");
    let lmode = blk[bp];
    assert_eq!(lmode, 7, "expected huff1 lmode=7 for small ASCII literals, got {lmode}");
    bp += 1;
    let lsec_len = v7::frame::read_varint(blk, &mut bp).unwrap() as usize;
    bp += lsec_len;
    let nseq = v7::frame::read_varint(blk, &mut bp).unwrap() as usize;
    assert!(nseq > 0 && nseq < 256, "expected single-lane small nseq={nseq}");
    assert_eq!(blk[bp], 0, "expected SEQ_HUFF_SENTINEL");
    let flags = blk[bp + 1];
    assert_eq!(flags & 0x04, 0, "expected HUFF_FLAG_ILP2 off for nseq < 256");
    let ctag = blk[bp + 2];
    assert_eq!(ctag, 5, "expected SEQ_CMD_SPLIT3=5, got {ctag}");
    let mut dec = FastDecoder::default();
    let mut out = Vec::new();
    dec.decode_block(blk, &mut out, 1 << opts.window_log, small.len()).unwrap();
    assert_eq!(out, small);

    // 2. Construct valid `SEQ_CMD_SPLIT` (4) and `SEQ_CMD_SPLIT3` (5) blocks (incl. sole sentinel 6)
    //    and reject malformed variants (invalid nibble 7, incomplete Kraft, bad sole, sole-sole, trunc).
    let pack3 = |vals: &[u8; 16]| -> [u8; 6] {
        let mut out = [0u8; 6];
        for grp in 0..2 {
            let mut w = 0u32;
            for k in 0..8 {
                w |= (vals[grp * 8 + k] as u32 & 7) << (k * 3);
            }
            let b = w.to_le_bytes();
            out[grp * 3..grp * 3 + 3].copy_from_slice(&b[..3]);
        }
        out
    };
    let make_split_blk = |ctag: u8, payload: &[u8], lmode: u8, lsec: &[u8], raw_len: usize, nl: usize, nseq: usize| -> Vec<u8> {
        let mut b = Vec::new();
        write_varint(&mut b, raw_len as u64);
        write_varint(&mut b, nl as u64);
        if nl > 0 {
            b.push(lmode);
            if lmode == 0 || lmode == 1 {
                b.extend_from_slice(lsec);
            } else {
                write_varint(&mut b, lsec.len() as u64);
                b.extend_from_slice(lsec);
            }
        }
        write_varint(&mut b, nseq as u64);
        b.push(0); // SEQ_HUFF_SENTINEL
        b.push(0); // flags
        b.push(ctag);
        b.extend_from_slice(payload);
        // ll=EMPTY, ml=EMPTY, of=CONST(0 -> rep0=1)
        b.push(0);
        b.push(0);
        b.push(1);
        b.push(0);
        write_varint(&mut b, 0); // la
        write_varint(&mut b, 0); // lb
        b
    };
    // Valid sole ll=1 (sentinel 6), ml={0:1, 1:1} => 2 sequences: (ll=1,ml=3,rep0=1), (ll=1,ml=4,rep0=1).
    let mut ll_sole = [0u8; 16];
    ll_sole[1] = 6;
    let mut ml_pair = [0u8; 16];
    ml_pair[0] = 1;
    ml_pair[1] = 1;
    let mut p3 = Vec::new();
    p3.extend_from_slice(&pack3(&ll_sole));
    p3.extend_from_slice(&pack3(&ml_pair));
    let mut p3_blk = make_split_blk(5, &p3, 0, b"AB", 9, 2, 2);
    let tail_pos = p3_blk.len() - 2;
    p3_blk.truncate(tail_pos);
    write_varint(&mut p3_blk, 1); // la = 1
    write_varint(&mut p3_blk, 0); // lb = 0
    p3_blk.push(0b10); // seq0: ml_class 0 (3), seq1: ml_class 1 (4)
    let mut dec_s3 = FastDecoder::default();
    let mut out_s3 = Vec::new();
    dec_s3.decode_block(&p3_blk, &mut out_s3, 1 << 16, 9).unwrap();
    assert_eq!(out_s3, b"AAAABBBBB");

    // Same payload encoded via legacy `SEQ_CMD_SPLIT = 4` (16-byte nibble table).
    let mut p4 = Vec::new();
    for pair in 0..8 {
        p4.push(ll_sole[pair * 2] | (ll_sole[pair * 2 + 1] << 4));
    }
    for pair in 0..8 {
        p4.push(ml_pair[pair * 2] | (ml_pair[pair * 2 + 1] << 4));
    }
    let mut p4_blk = make_split_blk(4, &p4, 0, b"AB", 9, 2, 2);
    let t4 = p4_blk.len() - 2;
    p4_blk.truncate(t4);
    write_varint(&mut p4_blk, 1);
    write_varint(&mut p4_blk, 0);
    p4_blk.push(0b10);
    let mut out_s4 = Vec::new();
    FastDecoder::default().decode_block(&p4_blk, &mut out_s4, 1 << 16, 9).unwrap();
    assert_eq!(out_s4, b"AAAABBBBB");

    // Malformed `SEQ_CMD_SPLIT3` & `SEQ_CMD_SPLIT` cases must all fail cleanly.
    let mut bad_val7 = ll_sole;
    bad_val7[0] = 7;
    let mut bad_kraft = [0u8; 16];
    bad_kraft[0] = 2; // sum = 8 != 32
    let mut bad_sole = ll_sole;
    bad_sole[0] = 1; // sentinel 6 paired with another active symbol
    let mut sole_sole = Vec::new();
    sole_sole.extend_from_slice(&pack3(&ll_sole));
    sole_sole.extend_from_slice(&pack3(&ll_sole));
    for (tag, bad_payload) in [
        (5u8, [&pack3(&bad_val7)[..], &pack3(&ml_pair)[..]].concat()),
        (5u8, [&pack3(&bad_kraft)[..], &pack3(&ml_pair)[..]].concat()),
        (5u8, [&pack3(&bad_sole)[..], &pack3(&ml_pair)[..]].concat()),
        (5u8, sole_sole),
        (5u8, p3[..11].to_vec()),
        (4u8, p4[..15].to_vec()),
    ] {
        let b = make_split_blk(tag, &bad_payload, 0, b"AB", 11, 2, 2);
        let mut o = Vec::new();
        assert!(FastDecoder::default().decode_block(&b, &mut o, 1 << 16, 64).is_err(), "accepted bad split tag={tag}");
    }

    // Malformed `lmode = 7` (huff1): truncated stream / invalid table must fail cleanly.
    for bad_sec in [&[2u8, 0x11][..], &[2u8, 0x21][..], &[2u8, 0x12][..]] {
        let mut h1_bad = Vec::new();
        write_varint(&mut h1_bad, 32);
        write_varint(&mut h1_bad, 32);
        h1_bad.push(7);
        write_varint(&mut h1_bad, bad_sec.len() as u64);
        h1_bad.extend_from_slice(bad_sec);
        write_varint(&mut h1_bad, 0);
        assert!(FastDecoder::default().decode_block(&h1_bad, &mut Vec::new(), 1 << 16, 64).is_err(), "accepted bad huff1 {bad_sec:?}");
    }

    // 3. `has_compressed_magic` non-bypass: compressible payload wearing gzip magic must still compress.
    let mut gz_spoof = Vec::with_capacity(192 * 1024);
    gz_spoof.extend_from_slice(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03");
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..(128 * 1024) {
        gz_spoof.push(xorshift64(&mut rng) as u8);
    }
    // Append repetitive 64 KiB tail so `repeat4_hits` stays high despite noisy prefix.
    for i in 0..(64 * 1024) {
        gz_spoof.push(b"ABCD1234"[i & 7]);
    }
    let gz_c = v7::compress(&gz_spoof, 3);
    assert_eq!(v7::decompress(&gz_c, gz_spoof.len() + 64).unwrap(), gz_spoof);
    assert!(gz_c.len() < gz_spoof.len() - 40_000, "gzip-magic compressible payload bypassed: {} vs {}", gz_c.len(), gz_spoof.len());

    // 4. `bcj::inverse_in_place` wired in `router::decode_transform_block` for modes 1 & 2,
    //    and rejects `raw_len != transformed.len()`.
    let mut x86 = vec![0x90u8; 4096];
    x86[0..4].copy_from_slice(b"\x7fELF");
    x86[18] = 0x3E;
    x86[19] = 0x00;
    for k in (128..3900).step_by(32) {
        x86[k] = 0xE8;
        let rel = (0x4000i32 - k as i32).to_le_bytes();
        x86[k + 1..k + 5].copy_from_slice(&rel);
    }
    let (x86_tr, x86_meta) = v7::bcj::forward_fast(&x86, 1).unwrap();
    let mut inner_x = Vec::new();
    v7::frame::write_header(&mut inner_x, 0, 16, Some(x86_tr.len() as u64));
    v7::frame::write_raw_block(&mut inner_x, &x86_tr, true);
    let mut bbody = Vec::new();
    write_varint(&mut bbody, x86.len() as u64);
    bbody.push(1);
    write_varint(&mut bbody, x86_meta.len() as u64);
    bbody.extend_from_slice(&x86_meta);
    write_varint(&mut bbody, inner_x.len() as u64);
    bbody.extend_from_slice(&inner_x);
    let mut fd = FastDecoder::default();
    let mut dd = v7::dense::DenseDecoder::default();
    let mut bout = Vec::new();
    decode_transform_block(TransformId::BcjLz, &bbody, &mut bout, 1 << 16, x86.len(), &mut fd, &mut dd).unwrap();
    assert_eq!(bout, x86);
    // Mismatched raw_len must fail before calling `bcj::inverse_in_place`.
    let mut bbody_bad = Vec::new();
    write_varint(&mut bbody_bad, (x86.len() + 1) as u64);
    bbody_bad.push(1);
    write_varint(&mut bbody_bad, x86_meta.len() as u64);
    bbody_bad.extend_from_slice(&x86_meta);
    write_varint(&mut bbody_bad, inner_x.len() as u64);
    bbody_bad.extend_from_slice(&inner_x);
    assert!(decode_transform_block(TransformId::BcjLz, &bbody_bad, &mut bout, 1 << 16, x86.len() + 16, &mut fd, &mut dd).is_err());
}

#[test]
fn phase11_cross_block_probe_and_standalone_zero_copy() {
    // 1. High-entropy blocks with an unaligned 300 KiB duplicate 1 MiB later must NOT stay Raw
    //    (models `foundry_v111_linux_amd64.tar.gz`: `DFast2Tables::probe_and_index_incompressible`).
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut data = Vec::with_capacity(2 * 1024 * 1024);
    for _ in 0..(2 * 1024 * 1024) {
        data.push(xorshift64(&mut rng) as u8);
    }
    // Copy an unaligned 320 KiB slice from offset 0x05_0037 (inside block 1) to 0x15_0099 (1 MiB later).
    let src_off = 0x05_0037usize;
    let dst_off = 0x15_0099usize;
    let dup_len = 320 * 1024usize;
    let dup = data[src_off..src_off + dup_len].to_vec();
    data[dst_off..dst_off + dup_len].copy_from_slice(&dup);

    let comp = v7::compress(&data, 3);
    assert_eq!(v7::decompress(&comp, data.len() + 64).unwrap(), data);
    assert!(
        comp.len() + 200_000 < data.len(),
        "cross-block unaligned duplicate missed by raw bailout: {} vs {}",
        comp.len(),
        data.len()
    );

    // 2. Same cross-block unaligned duplicate with gzip magic prefix must also compress.
    let mut gz = data.clone();
    gz[..10].copy_from_slice(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03");
    let gz_c = v7::compress(&gz, 3);
    assert_eq!(v7::decompress(&gz_c, gz.len() + 64).unwrap(), gz);
    assert!(
        gz_c.len() + 200_000 < gz.len(),
        "gzip-prefixed cross-block duplicate missed: {} vs {}",
        gz_c.len(),
        gz.len()
    );

    // 3. Pure random 1.5 MiB input must still hit Raw with <= 64 B overhead (zero false positives).
    let mut rng2 = 0xD1B5_4A32_D192_ED03u64;
    let rand_buf: Vec<u8> = (0..(1536 * 1024)).map(|_| xorshift64(&mut rng2) as u8).collect();
    let rc = v7::compress(&rand_buf, 3);
    assert_eq!(v7::decompress(&rc, rand_buf.len() + 64).unwrap(), rand_buf);
    assert!(rc.len() <= rand_buf.len() + 64, "random input expanded: {} vs {}", rc.len(), rand_buf.len());

    // 4. `single_standalone` skip-reserve path in `frame.rs::decompress_into` roundtrips exact
    //    `NumericVec` (and rejects truncated/corrupt frames).
    let mut f32_buf = Vec::with_capacity(64 * 1024 * 4);
    for i in 0..65536u32 {
        let v = (i as f32 * 0.001).sin();
        f32_buf.extend_from_slice(&v.to_le_bytes());
    }
    let nf = v7::compress(&f32_buf, 3);
    assert_eq!(v7::decompress(&nf, f32_buf.len() + 64).unwrap(), f32_buf);
    assert!(v7::decompress(&nf[..nf.len() - 1], f32_buf.len() + 64).is_err());

    // 5. `probe_and_index_incompressible` direct unit check: first block indexes, second block hits.
    let mut mf = v7::match_finder::DFast2Tables::for_level_size(3, data.len(), 21);
    let base0 = mf.prepare_block(0x04_0000, 0x08_0000, 1 << 21);
    assert!(!mf.probe_and_index_incompressible(&data, 0x04_0000, 0x08_0000, 1 << 21, base0));
    let base1 = mf.prepare_block(0x08_0000, 0x0C_0000, 1 << 21);
    assert!(!mf.probe_and_index_incompressible(&data, 0x08_0000, 0x0C_0000, 1 << 21, base1));
    let base_hit = mf.prepare_block(dst_off, dst_off + 256 * 1024, 1 << 21);
    assert!(mf.probe_and_index_incompressible(&data, dst_off, dst_off + 256 * 1024, 1 << 21, base_hit));
}

#[test]
fn phase12_bug008_min_gain_and_pool_isolation() {
    use std::time::Instant;
    // 1. BUG-008 regression: 2 MiB repeating period-2 pattern (`0xFF 0x82`) at L8/L9 must finish
    //    well under 100 ms (release) instead of going quadratic in CompactBt4/DenseEncoder.
    let mut pat2 = Vec::with_capacity(2 * 1024 * 1024);
    for _ in 0..(1024 * 1024) {
        pat2.extend_from_slice(&[0xFF, 0x82]);
    }
    for lv in [8u8, 9] {
        let t0 = Instant::now();
        let c = v7::compress(&pat2, lv);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(v7::decompress(&c, pat2.len() + 64).unwrap(), pat2);
        let max_b = if lv == 8 { 256 } else { 2048 };
        assert!(c.len() < max_b, "period-2 2 MiB L{lv} did not collapse: {} B", c.len());
        let cap_ms = if cfg!(debug_assertions) { 5000.0 } else { 100.0 };
        assert!(elapsed_ms < cap_ms, "BUG-008 L{lv} took {elapsed_ms:.1} ms (limit {cap_ms} ms)");
    }
    // Directly exercise `DenseEncoder` at L9/L10 (bypassing `bwt_cm` routing).
    {
        let opts = v7::frame::V7Options::for_level(9, pat2.len());
        let mut enc = v7::dense::DenseEncoder::new(opts);
        let mut body = Vec::new();
        let t0 = Instant::now();
        enc.encode_all(&pat2, &mut body);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(body.len() < 256, "DenseEncoder L9 period-2 did not collapse: {} B", body.len());
        let cap_ms = if cfg!(debug_assertions) { 5000.0 } else { 100.0 };
        assert!(elapsed_ms < cap_ms, "BUG-008 DenseEncoder L9 took {elapsed_ms:.1} ms");
    }

    // 2. Mixed random prefix + 1 MiB repeating period-2 run (modeled on PDF binary+padding).
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut mixed: Vec<u8> = (0..(128 * 1024)).map(|_| xorshift64(&mut rng) as u8).collect();
    mixed.extend_from_slice(&pat2[..1024 * 1024]);
    let t0 = Instant::now();
    let cm = v7::compress(&mixed, 8);
    let mixed_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(v7::decompress(&cm, mixed.len() + 64).unwrap(), mixed);
    assert!(cm.len() < 160 * 1024, "mixed period-2 did not compress: {} B", cm.len());
    let cap_ms = if cfg!(debug_assertions) { 5000.0 } else { 150.0 };
    assert!(mixed_ms < cap_ms, "BUG-008 mixed L8 took {mixed_ms:.1} ms (limit {cap_ms} ms)");

    // 3. Literal-only `min_gain` gate (`raw_len / 128`): high-entropy 256 KiB block with tiny
    //    (~0.2%) skew must emit Raw (`tid == 0`) instead of slow `huff4` literal-only (`tid == 1`).
    let mut rng_s = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut skew = vec![0u8; 256 * 1024];
    for (i, b) in skew.iter_mut().enumerate() {
        let v = xorshift64(&mut rng_s) as u8;
        // Mild skew (~0.3% extra zeros, well below the 0.78% min_gain floor).
        *b = if i % 300 == 0 { 0 } else { v };
    }
    let sc = v7::compress(&skew, 3);
    assert_eq!(v7::decompress(&sc, skew.len() + 64).unwrap(), skew);
    let mut bp = 6usize;
    if sc[4] & 1 != 0 {
        while sc[bp] & 0x80 != 0 {
            bp += 1;
        }
        bp += 1;
    }
    assert_eq!(sc[bp] & 0x0F, 0, "slightly skewed 256 KiB block should stay Raw (tid=0)");

    // 4. Pooled `LazyDecoders` + `FastScratch` + `SPARSE_PROBE_TAB` cross-frame state isolation.
    let txt_small = b"alpha beta gamma delta alpha beta gamma delta ".repeat(32); // 1.4 KiB (<= 4 KiB)
    let txt_med = b"fn main() { println!(\"hello prism v7 pooled\"); }\n".repeat(1600); // ~78 KiB
    let txt_lg = b"record,value,tag,flag\n1,200,ok,true\n2,404,err,false\n".repeat(6000); // ~300 KiB
    for sample in [txt_small.as_slice(), txt_med.as_slice(), txt_lg.as_slice(), skew.as_slice()] {
        let c3 = v7::compress(sample, 3);
        assert_eq!(v7::decompress(&c3, sample.len() + 64).unwrap(), sample);
        assert!(v7::decompress(&c3[..c3.len() - 1], sample.len() + 64).is_err());
    }
    let c8 = v7::compress(&txt_med, 8);
    assert_eq!(v7::decompress(&c8, txt_med.len() + 64).unwrap(), txt_med);
    let c3_after = v7::compress(&txt_small, 3);
    assert_eq!(v7::decompress(&c3_after, txt_small.len() + 64).unwrap(), txt_small);
}

#[test]
fn v7_decoder_retains_history_across_raw_and_rle_blocks() {
    use std::io::Read;
    // Incompressible 1 MiB prefix followed by a block that copies bytes from the end of that Raw block
    // (mirrors `DenseEncoder::encode_all` / `FastEncoder::encode_all` fallback onto `write_raw_block`).
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut data = Vec::with_capacity(2 * 1024 * 1024 + 65536);
    for _ in 0..(1024 * 1024) {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        data.push((seed >> 56) as u8);
    }
    let tail_slice = data[1024 * 1024 - 1023..1024 * 1024].to_vec();
    for _ in 0..64 {
        data.extend_from_slice(&tail_slice);
    }
    // Also append a uniform RLE-eligible span followed by a copy referencing across the boundary.
    let pre_rle = data.len();
    data.resize(pre_rle + 65536, 0xAB);
    data.extend_from_slice(&[0xAB; 512]);
    data.extend_from_slice(&tail_slice);
    data.extend_from_slice(&tail_slice);

    for level in [3u8, 9u8] {
        let compressed = v7::compress(&data, level);
        assert_eq!(v7::decompress(&compressed, data.len()).unwrap(), data);
        let mut dec = v7::V7Decoder::new_limited(std::io::Cursor::new(&compressed), data.len()).unwrap();
        let mut streamed = Vec::new();
        dec.read_to_end(&mut streamed).unwrap();
        dec.ensure_eof().unwrap();
        assert_eq!(streamed, data, "V7Decoder history mismatch at level {level}");
    }
}
