#[path = "../src/v7/bwt_cm.rs"]
mod bwt_cm;
#[path = "../src/v7/text_v2.rs"]
mod text_v2;

use std::fs;
use std::path::Path;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn brute_bwt(input: &[u8]) -> (Vec<u8>, u32) {
    let n = input.len();
    let mut order: Vec<usize> = (0..=n).collect();
    order.sort_by(|&a, &b| match input[a..].cmp(&input[b..]) {
        std::cmp::Ordering::Equal => b.cmp(&a),
        ord => ord,
    });
    let mut bwt = Vec::with_capacity(n);
    let mut pid = 0u32;
    for (r, &pos) in order.iter().enumerate() {
        if pos == 0 {
            pid = r as u32;
        } else {
            bwt.push(input[pos - 1]);
        }
    }
    (bwt, pid)
}

#[test]
fn sais_bwt_matches_brute_force_and_inverts() {
    let cases: &[&[u8]] = &[
        b"a",
        b"aa",
        b"ab",
        b"ba",
        b"aba",
        b"bab",
        b"aaa",
        b"banana",
        b"abracadabra",
        b"mississippi",
        b"aaaaabaaaaab",
        b"abababababab",
        b"\x00\x00\x00\x01\x00\x00\x00\x02\x00",
        b"\xff\xfe\xff\xfe\xff\x00\xff",
    ];
    for &c in cases {
        let (bwt, pid, ckpts) = bwt_cm::bwt_forward(c);
        let (want_bwt, want_pid) = brute_bwt(c);
        assert_eq!(bwt, want_bwt, "bwt mismatch on {c:?}");
        assert_eq!(pid, want_pid, "pid mismatch on {c:?}");
        let back = bwt_cm::bwt_inverse(&bwt, pid, &ckpts).unwrap();
        assert_eq!(back, c, "inverse mismatch on {c:?}");
    }

    // Fibonacci string (adversarial LMS recursion depth).
    let mut f0 = b"a".to_vec();
    let mut f1 = b"b".to_vec();
    for _ in 0..9 {
        let mut next = f1.clone();
        next.extend_from_slice(&f0);
        f0 = f1;
        f1 = next;
    }
    let (bwt, pid, ckpts) = bwt_cm::bwt_forward(&f1);
    let (want_bwt, want_pid) = brute_bwt(&f1);
    assert_eq!(bwt, want_bwt);
    assert_eq!(pid, want_pid);
    assert_eq!(bwt_cm::bwt_inverse(&bwt, pid, &ckpts).unwrap(), f1);

    // Check >= 64 KiB 32-way checkpointed BWT path directly with randomized input.
    let mut big_chk = Vec::with_capacity(70_000);
    let mut r2 = Rng(0x7777_8888_9999_AAAA);
    for _ in 0..70_000 {
        big_chk.push(r2.usize(8) as u8);
    }
    let (bw, pid, ckpts) = bwt_cm::bwt_forward(&big_chk);
    assert_eq!(ckpts.len(), 31);
    assert_eq!(bwt_cm::bwt_inverse(&bw, pid, &ckpts).unwrap(), big_chk);

    // 400 randomized tests over 2, 3, 8, and 256-symbol alphabets.
    let mut rng = Rng(0xC0DE_B071_5EED_1234);
    for case in 0..400usize {
        let len = 1 + rng.usize(if case < 200 { 48 } else { 280 });
        let alpha = match case % 4 {
            0 => 2usize,
            1 => 3usize,
            2 => 8usize,
            _ => 256usize,
        };
        let data: Vec<u8> = (0..len).map(|_| rng.usize(alpha) as u8).collect();
        let (bwt, pid, ckpts) = bwt_cm::bwt_forward(&data);
        if len <= 128 {
            let (want_bwt, want_pid) = brute_bwt(&data);
            assert_eq!(bwt, want_bwt, "case {case}");
            assert_eq!(pid, want_pid, "case {case}");
        }
        let back = bwt_cm::bwt_inverse(&bwt, pid, &ckpts).unwrap();
        assert_eq!(back, data, "inverse case {case}");
    }
}

#[test]
fn bwt_cm_edges_and_multiblock() {
    assert!(bwt_cm::compress(b"", 9).is_none());
    assert!(bwt_cm::compress(b"tiny", 9).is_none());
    assert!(bwt_cm::compress(&vec![b'Z'; 64], 6).is_none());

    // Uniform blocks crossing RLE and multi-block thresholds.
    for &len in &[65usize, 1024, 65536, 1_100_000] {
        let data = vec![b'Z'; len];
        let packed = bwt_cm::compress(&data, 6).expect("uniform should compress");
        let back = bwt_cm::decompress(&packed, len).unwrap();
        assert_eq!(back, data);
    }

    // Binary 2-symbol alphabet edge case (alpha == 2 path in cm_encode/decode).
    let mut bin2 = Vec::with_capacity(4096);
    let mut rng = Rng(0x2222_3333_4444_5555);
    for _ in 0..4096 {
        bin2.push(if rng.usize(8) == 0 { 1 } else { 0 });
    }
    let packed2 = bwt_cm::compress(&bin2, 9).unwrap();
    assert_eq!(bwt_cm::decompress(&packed2, bin2.len()).unwrap(), bin2);

    // Repeating pattern triggering LZP matches >= 64 B + embedded escape bytes.
    let mut pat = Vec::new();
    for i in 0..4000usize {
        pat.extend_from_slice(
            b"{\"k\":\"the quick brown fox jumps over the lazy dog and repeats cleanly\",\"n\":",
        );
        pat.extend_from_slice(i.to_string().as_bytes());
        pat.push(0);
        pat.extend_from_slice(b"}\n");
    }
    let packed = bwt_cm::compress(&pat, 9).unwrap();
    assert!(packed.len() < pat.len() / 10);
    assert_eq!(bwt_cm::decompress(&packed, pat.len()).unwrap(), pat);

    // Multi-block input crossing level-6 (1 MiB) block boundary.
    let mut big = Vec::with_capacity(1_250_000);
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    while big.len() < 1_250_000 {
        match rng.usize(4) {
            0 => big.extend_from_slice(b"function renderItem(x){return x.className+' '+x.id;}\n"),
            1 => big.extend_from_slice(
                b".btn-primary{color:#fff;background-color:#0d6efd;border-color:#0d6efd}",
            ),
            2 => big.extend_from_slice(
                b"<div class=\"container\"><span data-idx=\"12\">ok</span></div>\n",
            ),
            _ => big.extend_from_slice(b"\"created_at\":\"2026-12-20T12:00:00Z\",\"lang\":\"en\","),
        }
    }
    big.truncate(1_250_000);
    let packed = bwt_cm::compress(&big, 6).unwrap();
    assert_eq!(bwt_cm::decompress(&packed, big.len()).unwrap(), big);

    // Incompressible random data (splitmix64) returns None cleanly and probe rejects it.
    let mut z = 0x9E37_79B9_7F4A_7C15u64;
    let rand_buf: Vec<u8> = (0..32_768)
        .map(|_| {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (x ^ (x >> 31)) as u8
        })
        .collect();
    assert!(!bwt_cm::probe(&rand_buf));
    assert!(bwt_cm::compress(&rand_buf, 9).is_none());

    // Probe guards: tiny, uniform, and already-compressed magics rejected.
    assert!(!bwt_cm::probe(b"short text"));
    assert!(!bwt_cm::probe(&vec![b'A'; 4096]));
    for magic in [
        &b"\x89PNG\r\n\x1a\n"[..],
        &[0xFF, 0xD8, 0xFF, 0xE0],
        &b"PK\x03\x04"[..],
        &[0x1F, 0x8B, 0x08, 0x00],
        &[0x28, 0xB5, 0x2F, 0xFD],
    ] {
        let mut m = magic.to_vec();
        m.extend(std::iter::repeat(b'a').take(4096));
        assert!(!bwt_cm::probe(&m));
    }
}

#[test]
fn bwt_cm_adversarial_and_fuzz_5000() {
    assert!(bwt_cm::decompress(&[], 10).is_err());
    assert!(bwt_cm::decompress(&[1, 1], 10).is_err()); // old v1 rejected
    assert!(bwt_cm::decompress(&[3, 1], 10).is_err()); // bad version
    assert!(bwt_cm::decompress(&[2, 0x81, 0x00], 10).is_err()); // non-canonical varint
    assert!(bwt_cm::decompress(&[2, 0], 10).is_err()); // 0 blocks
    assert!(bwt_cm::decompress(&[2, 1, 0x80], 10).is_err()); // unknown flag
    assert!(bwt_cm::decompress(&[2, 1, 0, 0x80, 0x80, 0x80, 0x04], 100_000_000).is_err()); // OOM bomb
    assert!(bwt_cm::decompress(&[2, 1, 0, 10, 1, 2, 3], 10).is_err()); // truncated raw

    // Crafted 4 MiB BLK_BWT_EMA payload with 5-byte range stream must reject immediately (no 4 MiB spin/alloc).
    let mut dos = vec![2u8, 1, 2, 0x80, 0x80, 0x80, 0x02]; // version=2, nblocks=1, BLK_BWT_EMA, raw_len=4MiB
    dos.push(1); // pid=1
    dos.extend_from_slice(&[0u8; 31]); // 31 checkpoints for >= 64 KiB
    let mut present = [0u8; 32];
    present[0] = 0x03; // alpha=2
    dos.extend_from_slice(&present);
    dos.push(5); // rc_len=5
    dos.extend_from_slice(&[0u8; 5]);
    let t_dos = Instant::now();
    assert!(bwt_cm::decompress(&dos, bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(
        t_dos.elapsed().as_millis() < 50,
        "truncated 4 MiB BWT_EMA took {:?}",
        t_dos.elapsed()
    );

    let sample = b"hello world! ".repeat(500);
    let valid = bwt_cm::compress(&sample, 9).unwrap();
    assert!(bwt_cm::decompress(&valid, sample.len() + 1).is_err());
    assert!(bwt_cm::decompress(&valid, sample.len() - 1).is_err());

    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(bwt_cm::decompress(&trailing, sample.len()).is_err());

    for cut in 0..valid.len() {
        assert!(bwt_cm::decompress(&valid[..cut], sample.len()).is_err());
    }

    // 5,500 mutation + random fuzz checks: zero panics, exact length invariant on Ok.
    let mut rng = Rng(0xF022_F022_DEAD_BEEF);
    let mut buf = Vec::with_capacity(valid.len() + 16);
    for i in 0..5500usize {
        buf.clear();
        if i < 4500 {
            buf.extend_from_slice(&valid);
            let nmut = 1 + rng.usize(3);
            for _ in 0..nmut {
                let idx = rng.usize(buf.len());
                buf[idx] ^= 1u8 << rng.usize(8);
            }
        } else {
            let len = rng.usize(128);
            for _ in 0..len {
                buf.push(rng.u8());
            }
        }
        if let Ok(decoded) = bwt_cm::decompress(&buf, sample.len()) {
            assert_eq!(decoded.len(), sample.len());
        }
    }
}

#[test]
#[ignore]
fn bench_web_bwt_vs_baselines() {
    // Reference bytes from EXP-003 (target/w-inmem/v7-p4/*.csv).
    let files: &[(&str, &str, usize, usize, usize)] = &[
        ("web_dev", "target/text.uZhazno8/web/bootstrap.bundle.js", 75339, 78381, 78397),
        ("web_dev", "target/text.uZhazno8/web/bootstrap.bundle.min.js", 61226, 64374, 64211),
        ("web_dev", "target/text.uZhazno8/web/bootstrap.css", 40743, 44755, 43859),
        ("web_dev", "target/text.uZhazno8/web/bootstrap.min.css", 38921, 43003, 42450),
        ("web_dev", "target/text.uZhazno8/web/citm_catalog.json", 9090, 9677, 9895),
        ("web_dev", "target/text.uZhazno8/web/three.module.js", 106685, 111819, 112430),
        ("web_dev", "target/text.uZhazno8/web/twitter.json", 33339, 37389, 34406),
        ("web_dev", "target/text.uZhazno8/web/whatwg-html-spec.html", 1022951, 1047777, 996863),
        ("web_hold", "target/text.uZhazno8/hold/bulma.min.css", 36238, 40348, 39937),
        ("web_hold", "target/text.uZhazno8/hold/countries.json", 103082, 108111, 98441),
        ("web_hold", "target/text.uZhazno8/hold/html.html", 152518, 163649, 158236),
        ("web_hold", "target/text.uZhazno8/hold/jquery.min.js", 27445, 28896, 29509),
        ("web_hold", "target/text.uZhazno8/hold/lodash.js", 74460, 77751, 76109),
        ("web_hold", "target/text.uZhazno8/hold/vue.global.prod.js", 51424, 53756, 53923),
        ("nontable", "target/nontable/pg1342.txt", 219371, 226028, 218347),
        ("source_code", "target/w-inmem/dev-extra/rust_source.rs", 401534, 419536, 404456),
        ("executable", "target/nontable/sqlite3.exe", 1257975, 1318809, 1213608),
    ];

    println!("suite,file,raw,probe,br11,zstd22,v7_p4,bwt_cm,bwt_vs_br11,bwt_enc_mbs,bwt_dec_mbs,tv2_bwt,tv2_vs_br11,tv2_enc_mbs,tv2_dec_mbs");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dev_ex_bwt = 0usize;
    let mut dev_ex_best = 0usize;
    let mut dev_ex_br11 = 0usize;
    let mut hold_bwt = 0usize;
    let mut hold_best = 0usize;
    let mut hold_br11 = 0usize;
    let mut web_wins_raw = 0usize;
    let mut web_wins_tv2 = 0usize;

    for &(suite, rel, br11, z22, v7p4) in files {
        let path = root.join(rel);
        let data = fs::read(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let name = path.file_name().unwrap().to_str().unwrap();
        let probed = bwt_cm::probe(&data);

        let t0 = Instant::now();
        let packed = bwt_cm::compress(&data, 9).unwrap();
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let back = bwt_cm::decompress(&packed, data.len()).unwrap();
        let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(back, data, "roundtrip failed on {name}");

        let raw_mb = data.len() as f64 / 1_000_000.0;
        let bwt_enc = raw_mb / (enc_ms / 1000.0);
        let bwt_dec = raw_mb / (dec_ms / 1000.0);
        let d_raw = (packed.len() as f64 - br11 as f64) * 100.0 / br11 as f64;

        let (tv2_bytes, tv2_enc, tv2_dec) = if probed {
            if let Some(m) = text_v2::probe(&data) {
                let te0 = Instant::now();
                if let Some((tr, meta)) = text_v2::forward(&data, m) {
                    if let Some(p2) = bwt_cm::compress(&tr, 9) {
                        let e2 = te0.elapsed().as_secs_f64() * 1000.0;
                        let td0 = Instant::now();
                        let tr_back = bwt_cm::decompress(&p2, tr.len()).unwrap();
                        let orig = text_v2::inverse(&tr_back, &meta, data.len()).unwrap();
                        let d2 = td0.elapsed().as_secs_f64() * 1000.0;
                        assert_eq!(orig, data, "text_v2+bwt roundtrip failed on {name}");
                        (p2.len() + meta.len() + 4, raw_mb / (e2 / 1000.0), raw_mb / (d2 / 1000.0))
                    } else {
                        (packed.len(), bwt_enc, bwt_dec)
                    }
                } else {
                    (packed.len(), bwt_enc, bwt_dec)
                }
            } else {
                (packed.len(), bwt_enc, bwt_dec)
            }
        } else {
            (packed.len(), bwt_enc, bwt_dec)
        };
        let d_tv2 = (tv2_bytes as f64 - br11 as f64) * 100.0 / br11 as f64;

        if suite == "web_dev" || suite == "web_hold" {
            if packed.len() < br11 {
                web_wins_raw += 1;
            }
            if packed.len().min(tv2_bytes) < br11 {
                web_wins_tv2 += 1;
            }
        }
        if suite == "web_dev" && name != "whatwg-html-spec.html" {
            dev_ex_bwt += packed.len();
            dev_ex_best += packed.len().min(tv2_bytes);
            dev_ex_br11 += br11;
        } else if suite == "web_hold" {
            hold_bwt += packed.len();
            hold_best += packed.len().min(tv2_bytes);
            hold_br11 += br11;
        }

        println!(
            "{suite},{name},{},{probed},{br11},{z22},{v7p4},{},{d_raw:+.2}%,{bwt_enc:.2},{bwt_dec:.2},{tv2_bytes},{d_tv2:+.2}%,{tv2_enc:.2},{tv2_dec:.2}",
            data.len(),
            packed.len()
        );
    }
    println!(
        "web_wins_vs_br11: raw={web_wins_raw}/14 min(raw,tv2+bwt)={web_wins_tv2}/14"
    );
    println!(
        "TOTAL web_dev ex-WHATWG: raw={dev_ex_bwt} ({:+.2}%) min(raw,tv2)={dev_ex_best} ({:+.2}%) br11={dev_ex_br11}",
        (dev_ex_bwt as f64 - dev_ex_br11 as f64) * 100.0 / dev_ex_br11 as f64,
        (dev_ex_best as f64 - dev_ex_br11 as f64) * 100.0 / dev_ex_br11 as f64
    );
    println!(
        "TOTAL web_hold:          raw={hold_bwt} ({:+.2}%) min(raw,tv2)={hold_best} ({:+.2}%) br11={hold_br11}",
        (hold_bwt as f64 - hold_br11 as f64) * 100.0 / hold_br11 as f64,
        (hold_best as f64 - hold_br11 as f64) * 100.0 / hold_br11 as f64
    );
}
