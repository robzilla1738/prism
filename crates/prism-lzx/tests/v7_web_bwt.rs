#[path = "../src/v7/grammar.rs"]
mod grammar;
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

    // Binary 2-symbol alphabet edge case (alpha == 2 path in L9 rANS and L10 EMA).
    let mut bin2 = Vec::with_capacity(4096);
    let mut rng = Rng(0x2222_3333_4444_5555);
    for _ in 0..4096 {
        bin2.push(if rng.usize(8) == 0 { 1 } else { 0 });
    }
    for lvl in [9u8, 10u8] {
        let packed2 = bwt_cm::compress(&bin2, lvl).unwrap();
        assert_eq!(bwt_cm::decompress(&packed2, bin2.len()).unwrap(), bin2);
    }

    // Skewed 3-symbol alphabet forcing norm==1 and zero-bit tail edge cases.
    let mut skewed = vec![b'a'; 5000];
    skewed[123] = b'b';
    skewed[4500] = b'c';
    for lvl in [9u8, 10u8] {
        let p = bwt_cm::compress(&skewed, lvl).unwrap();
        assert_eq!(bwt_cm::decompress(&p, skewed.len()).unwrap(), skewed);
    }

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
    for lvl in [9u8, 10u8] {
        let packed = bwt_cm::compress(&pat, lvl).unwrap();
        assert!(packed.len() < pat.len() / 10);
        assert_eq!(bwt_cm::decompress(&packed, pat.len()).unwrap(), pat);
    }

    // Multi-block input crossing level-6 (1 MiB - 1021) block boundary and checking exact rem_bits 0..=7.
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
    assert_eq!(bwt_cm::decompress_mt(&packed, big.len(), 4).unwrap(), big);
    let packed10 = bwt_cm::compress(&big, 10).unwrap();
    assert_eq!(bwt_cm::decompress(&packed10, big.len()).unwrap(), big);
    assert_eq!(bwt_cm::decompress_mt(&packed10, big.len(), 3).unwrap(), big);
    assert_eq!(bwt_cm::decompress_mt(&packed10, big.len(), 4).unwrap(), big);

    // Coordinate/polygon-like payload (~90 KiB <= 128 KiB and ~200 KiB > 128 KiB) exercising
    // BT4, PriceCache spec_p[slot - 4][rem], both d3_cap branches, and L9/L10 parity.
    let mut poly = Vec::with_capacity(200_000);
    let mut r_p = Rng(0x55AA_1234_9988_7766);
    let mut x = -730_000i32;
    let mut y = 407_000i32;
    while poly.len() < 200_000 {
        x = x.wrapping_add((r_p.usize(19) as i32) - 9);
        y = y.wrapping_add((r_p.usize(19) as i32) - 9);
        poly.extend_from_slice(
            format!("[{}.{:04},{}.{:04}],", x / 10000, (x % 10000).abs(), y / 10000, (y % 10000).abs())
                .as_bytes(),
        );
        if r_p.usize(32) == 0 {
            poly.extend_from_slice(b"{\"type\":\"Polygon\",\"coordinates\":[[");
        }
    }
    for &sz in &[90_000usize, 200_000usize] {
        let sl = &poly[..sz];
        for lvl in [9u8, 10u8] {
            let p = bwt_cm::compress(sl, lvl).unwrap();
            assert_eq!(bwt_cm::decompress(&p, sl.len()).unwrap(), sl);
        }
    }

    // High-entropy ~2 MiB block exercising u64 Viterbi DP (would overflow u32 on >4.29e9 Q8 cost).
    let mut he = Vec::with_capacity(2 * 1024 * 1024 - 1021);
    let mut r_he = Rng(0xA1B2_C3D4_E5F6_0718);
    for _ in 0..(2 * 1024 * 1024 - 1021) {
        let v = r_he.usize(1000);
        he.push(if v < 300 {
            b'a' + (v % 32) as u8
        } else {
            r_he.u8() % 200
        });
    }
    if let Some(p_he) = bwt_cm::compress(&he, 9) {
        assert_eq!(bwt_cm::decompress(&p_he, he.len()).unwrap(), he);
    }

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

    // Phase 11 probe: NUL-padded ASCII structured records accepted; high-byte binary rejected.
    let mut nul_rec = Vec::with_capacity(8192);
    for i in 0..64u32 {
        let mut rec = [0u8; 128];
        let s = format!("table_row_{i:04}|alpha|beta|gamma");
        rec[..s.len()].copy_from_slice(s.as_bytes());
        nul_rec.extend_from_slice(&rec);
    }
    assert!(bwt_cm::probe(&nul_rec));
    let mut hi_bin = vec![0u8; 8192];
    for (i, b) in hi_bin.iter_mut().enumerate() {
        *b = if i % 4 == 0 { 0 } else if i % 3 == 0 { 0xC0 | (i as u8 & 0x3F) } else { b'a' + (i as u8 % 26) };
    }
    assert!(!bwt_cm::probe(&hi_bin));

    // Phase 11 v6 single-block BLK_LZRC (> 4 MiB, <= 8 MiB) + strict v5/v6 cap enforcement.
    // Build a 4.5 MiB stream with >= 25% 12-byte exact repeats (passes has_mid_lz_density)
    // and long-range copies across the 4 MiB boundary so v6 single-block BLK_LZRC wins over BWT.
    let mut big_lz = Vec::with_capacity(4_500_000);
    let mut rng = Rng(0x5A17_C0DE_11A1_BEEF);
    while big_lz.len() < 4_500_000 {
        let pick = rng.next_u64() & 3;
        if big_lz.len() >= 1024 && pick == 0 {
            let max_off = big_lz.len() - 64;
            let back = if big_lz.len() > 2_500_000 {
                2_100_000 + ((rng.next_u64() as usize) % (big_lz.len() - 2_200_000))
            } else {
                64 + ((rng.next_u64() as usize) % (max_off.min(24_000)))
            };
            let off = big_lz.len() - back;
            let len = 24 + ((rng.next_u64() as usize) % 24);
            let slice = big_lz[off..off + len].to_vec();
            big_lz.extend_from_slice(&slice);
        } else {
            let v = rng.next_u64();
            let s = format!("k{:x}={:x};", v & 0xFFFFF, (v >> 20) & 0xFFFFFF);
            big_lz.extend_from_slice(s.as_bytes());
        }
    }
    big_lz.truncate(4_500_000);
    let p_v6 = bwt_cm::compress(&big_lz, 9).expect("4.5 MiB LZ-dense should compress");
    assert_eq!(p_v6[0], bwt_cm::VERSION);
    assert_eq!(bwt_cm::decompress(&p_v6, big_lz.len()).unwrap(), big_lz);
    assert_eq!(bwt_cm::decompress_mt(&p_v6, big_lz.len(), 2).unwrap(), big_lz);

    // Downgrading v6 > 4 MiB BLK_LZRC header to v5 must be rejected.
    let mut bad_v5 = p_v6.clone();
    bad_v5[0] = bwt_cm::VERSION_V5;
    assert!(bwt_cm::decompress(&bad_v5, big_lz.len()).is_err());

    // v6 must still reject non-LZRC blocks > 4 MiB and LZRC blocks > 8 MiB.
    let enc_vi = |v: &mut Vec<u8>, mut x: u64| {
        while x >= 0x80 {
            v.push((x as u8) | 0x80);
            x >>= 7;
        }
        v.push(x as u8);
    };
    let mut bad_rle = vec![bwt_cm::VERSION, 0, 1, 1];
    enc_vi(&mut bad_rle, (bwt_cm::MAX_BLOCK_SIZE + 1) as u64);
    bad_rle.push(b'A');
    assert!(bwt_cm::decompress(&bad_rle, bwt_cm::MAX_BLOCK_SIZE + 1).is_err());

    let mut bad_lz8 = vec![bwt_cm::VERSION, 0, 1, 4];
    enc_vi(&mut bad_lz8, (bwt_cm::MAX_LZRC_BLOCK_SIZE + 1) as u64);
    enc_vi(&mut bad_lz8, 5);
    bad_lz8.extend_from_slice(&[0; 5]);
    assert!(bwt_cm::decompress(&bad_lz8, bwt_cm::MAX_LZRC_BLOCK_SIZE + 1).is_err());

    // Phase 12: high-entropy L9 bailout (>= 65% ratio returns None so LzDense handles it fast);
    // L10 still compresses strictly < raw.
    let mut hi_ent = Vec::with_capacity(32_768);
    let mut hr = Rng(0xC0FF_EE12_CAFE_BABE);
    for _ in 0..32_768 {
        hi_ent.push((hr.next_u64() as u8) & 0x7F); // ~87.5% entropy, zero-free ASCII
    }
    assert!(bwt_cm::compress(&hi_ent, 9).is_none());
    if let Some(p10) = bwt_cm::compress(&hi_ent, 10) {
        assert_eq!(bwt_cm::decompress(&p10, hi_ent.len()).unwrap(), hi_ent);
    }
    // Phase 12: repair_inverse tiny output (< 8 B) boundary check (safe checked_sub(8)).
    assert_eq!(grammar::repair_inverse(b"x", &[2, 1, b'x', b'a', b'a'], 2).unwrap(), b"aa");
    let r_meta = [2, 1, 200, b'a', b'b'];
    assert_eq!(grammar::repair_inverse(&[200, 200, 200, 200], &r_meta, 8).unwrap(), b"abababab");
    assert_eq!(grammar::repair_inverse(&[200, b'a', b'b'], &r_meta, 4).unwrap(), b"abab");
}

#[test]
fn grammar_utf8_and_repair_adversarial() {
    // Valid UTF-8 multilingual text roundtrips through MODE_UTF8_CP and bwt_cm::probe accepts it.
    let multi = "Привет мир! 日本語のテスト。中文测试。Ελληνικό κείμενο. مرحبا بالعالم.\n".repeat(250);
    assert!(grammar::is_utf8_text(multi.as_bytes()));
    assert!(bwt_cm::probe(multi.as_bytes()));
    let (tr, meta) = grammar::utf8_cp_forward(multi.as_bytes()).expect("utf8_cp shrinks multilingual");
    assert_eq!(grammar::utf8_cp_inverse(&tr, &meta, multi.len()).unwrap(), multi.as_bytes());
    let packed = bwt_cm::compress(multi.as_bytes(), 9).unwrap();
    assert_eq!(bwt_cm::decompress(&packed, multi.len()).unwrap(), multi.as_bytes());
    assert_eq!(bwt_cm::decompress_mt(&packed, multi.len(), 4).unwrap(), multi.as_bytes());

    // Malformed UTF-8 meta checks: surrogate, invalid lead, trailing bytes, unassigned code, trunc escape/pair.
    assert!(grammar::inverse(&[], &[], 0).is_err());
    assert!(grammar::inverse(&[], &[99], 0).is_err());
    assert!(grammar::inverse(&[], &[grammar::MODE_UTF8_CP, 49, 0], 0).is_err()); // n_lead > 48
    assert!(grammar::inverse(&[], &[grammar::MODE_UTF8_CP, 0, 1, 0x80, 0xB0], 2).is_err()); // surrogate 0xD800
    assert!(grammar::inverse(&[0xFF], &[grammar::MODE_UTF8_CP, 0, 1, 0x80, 0x02], 1).is_err()); // trunc escape
    assert!(grammar::inverse(&[0xFE], &[grammar::MODE_UTF8_CP, 0, 1, 0x80, 0x02], 2).is_err()); // unassigned code
    assert!(grammar::inverse(&[0xFE], &[grammar::MODE_UTF8_CP, 1, 0, 1, 0x80, 0x02], 2).is_err()); // trunc pair

    // Hierarchical Re-Pair roundtrip + adversarial rule rejection.
    let rep_in = b"{\"description\":\"application/json schema property\",\"type\":\"string\"}\n".repeat(700);
    let (rtr, rmeta) = grammar::repair_forward(&rep_in, 64).expect("repair shrinks repetitive json");
    assert!(rtr.len() < rep_in.len());
    assert_eq!(grammar::repair_inverse(&rtr, &rmeta, rep_in.len()).unwrap(), rep_in);
    assert!(grammar::repair_inverse(&[], &[grammar::MODE_REPAIR, 0], 0).is_err()); // 0 rules
    assert!(grammar::repair_inverse(&[], &[grammar::MODE_REPAIR, 1, 0x80, 0x80, b'a'], 2).is_err()); // self-cycle
    assert!(grammar::repair_inverse(&[], &[grammar::MODE_REPAIR, 2, 0x80, 0x80, b'a', b'a', b'b', b'b'], 4).is_err()); // dup code
    assert!(grammar::repair_inverse(&[0x80], &[grammar::MODE_REPAIR, 1, 0x80, b'a', b'b'], 1).is_err()); // overrun
    // Chain exceeding MAX_RULE_LEN (64): 2->4->8->16->32->64->128.
    let mut bomb = vec![grammar::MODE_REPAIR, 7];
    bomb.extend_from_slice(&[200, 201, 202, 203, 204, 205, 206]);
    bomb.extend_from_slice(&[b'a', 200, 201, 202, 203, 204, 205]);
    bomb.extend_from_slice(&[b'a', 200, 201, 202, 203, 204, 205]);
    assert!(grammar::repair_inverse(&[206], &bomb, 128).is_err());
}

#[test]
fn bwt_cm_adversarial_and_fuzz_5000() {
    assert!(bwt_cm::decompress(&[], 10).is_err());
    assert!(bwt_cm::decompress(&[1, 0, 1], 10).is_err()); // old v1 rejected
    assert!(bwt_cm::decompress(&[2, 0, 1], 10).is_err()); // old v2 rejected
    assert!(bwt_cm::decompress(&[3, 0, 1], 10).is_err()); // old v3 rejected
    assert!(bwt_cm::decompress(&[4, 0, 1], 10).is_err()); // old v4 rejected
    assert!(bwt_cm::decompress(&[6, 0, 1], 10).is_err()); // bad version
    assert!(bwt_cm::decompress(&[5, 3, 1], 10).is_err()); // bad wrap mode
    assert!(bwt_cm::decompress(&[5, 0, 0x81, 0x00], 10).is_err()); // non-canonical varint
    assert!(bwt_cm::decompress(&[5, 0, 0], 10).is_err()); // 0 blocks
    assert!(bwt_cm::decompress(&[5, 0, 1, 0x80], 10).is_err()); // unknown flag
    assert!(bwt_cm::decompress(&[5, 0, 1, 0, 0x80, 0x80, 0x80, 0x04], 100_000_000).is_err()); // OOM bomb
    assert!(bwt_cm::decompress(&[5, 0, 1, 0, 10, 1, 2, 3], 10).is_err()); // truncated raw
    // BLK_LZRC malformed checks: FLAG_LZP set, raw_len=0, bad RC header, truncated RC, 4 MiB bomb.
    assert!(bwt_cm::decompress(&[5, 0, 1, 0x0C, 10, 5, 0, 0, 0, 0, 0], 10).is_err());
    assert!(bwt_cm::decompress(&[5, 0, 1, 4, 0, 5, 0, 0, 0, 0, 0], 0).is_err());
    assert!(bwt_cm::decompress(&[5, 0, 1, 4, 10, 5, 1, 0, 0, 0, 0], 10).is_err());
    let t_lz = Instant::now();
    assert!(bwt_cm::decompress(&[5, 0, 1, 4, 0x80, 0x80, 0x80, 0x02, 5, 0, 0, 0, 0, 0], bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(t_lz.elapsed().as_millis() < 50, "truncated 4 MiB BLK_LZRC took {:?}", t_lz.elapsed());

    // Crafted 4 MiB BLK_BWT_EMA payload with 5-byte range stream must reject immediately (no 4 MiB spin/alloc).
    let mut dos = vec![5u8, 0, 1, 2, 0x80, 0x80, 0x80, 0x02]; // version=5, wrap=0, nblocks=1, BLK_BWT_EMA, raw_len=4MiB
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

    // Crafted 4 MiB BLK_BWT_RANS payloads: truncated stream, bad nt, empty mask, bad off norm sum, bad init_st, n_toks > raw_len.
    let rans_wrap = |body: &[u8]| {
        let mut p = vec![5u8, 0, 1, 3, 0x80, 0x80, 0x80, 0x02, 1];
        p.extend_from_slice(&[0u8; 31]);
        let mut pres = [0u8; 32];
        pres[0] = 0x03;
        p.extend_from_slice(&pres);
        p.push(body.len() as u8);
        p.extend_from_slice(body);
        p
    };
    let t_dos2 = Instant::now();
    // nt=1, mask=0x0001 (norm[0]=1024), valid 21B off norms, sel_len=0, init_st=[RANS_L; 4], stream_len=0, n_toks=100
    let mut trunc_body = vec![100, 1, 1, 0];
    trunc_body.extend_from_slice(&[0u8; 21]);
    trunc_body.extend_from_slice(&[0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]);
    assert!(bwt_cm::decompress(&rans_wrap(&trunc_body), bwt_cm::MAX_BLOCK_SIZE).is_err());
    // nt=0, nt=25, empty mask, bad off norm sum (65 > 64), init_st=0 (< RANS_L), bad norm sum, n_toks > raw_len
    assert!(bwt_cm::decompress(&rans_wrap(&[10, 0]), bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(bwt_cm::decompress(&rans_wrap(&[10, 25]), bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(bwt_cm::decompress(&rans_wrap(&[10, 1, 0, 0]), bwt_cm::MAX_BLOCK_SIZE).is_err());
    let mut bad_off = vec![10, 1, 1, 0];
    bad_off.extend_from_slice(&[30, 30, 5]);
    bad_off.extend_from_slice(&[0u8; 18]);
    assert!(bwt_cm::decompress(&rans_wrap(&bad_off), bwt_cm::MAX_BLOCK_SIZE).is_err());
    let mut bad_init = vec![10, 1, 1, 0];
    bad_init.extend_from_slice(&[0u8; 21]);
    bad_init.extend_from_slice(&[0; 14]);
    assert!(bwt_cm::decompress(&rans_wrap(&bad_init), bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(bwt_cm::decompress(&rans_wrap(&[10, 1, 3, 0, 0x80, 0x08]), bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(bwt_cm::decompress(&rans_wrap(&[0x81, 0x80, 0x80, 0x02, 1]), bwt_cm::MAX_BLOCK_SIZE).is_err());
    assert!(
        t_dos2.elapsed().as_millis() < 50,
        "crafted 4 MiB BWT_RANS DoS took {:?}",
        t_dos2.elapsed()
    );

    let sample = b"hello world! ".repeat(500);
    let valid = bwt_cm::compress(&sample, 9).unwrap();
    let valid10 = bwt_cm::compress(&sample, 10).unwrap();
    assert_eq!(bwt_cm::decompress(&valid, sample.len()).unwrap(), sample);
    assert_eq!(bwt_cm::decompress(&valid10, sample.len()).unwrap(), sample);
    assert!(bwt_cm::decompress(&valid, sample.len() + 1).is_err());
    assert!(bwt_cm::decompress(&valid, sample.len() - 1).is_err());

    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(bwt_cm::decompress(&trailing, sample.len()).is_err());

    for cut in 0..valid.len() {
        assert!(bwt_cm::decompress(&valid[..cut], sample.len()).is_err());
    }

    // 6,000 mutation + random fuzz checks across L9 (rANS) and L10 (EMA/rANS): zero panics, exact length invariant on Ok.
    let mut rng = Rng(0xF022_F022_DEAD_BEEF);
    let mut buf = Vec::with_capacity(valid.len().max(valid10.len()) + 16);
    for i in 0..6000usize {
        buf.clear();
        if i < 3000 {
            buf.extend_from_slice(&valid);
            let nmut = 1 + rng.usize(3);
            for _ in 0..nmut {
                let idx = rng.usize(buf.len());
                buf[idx] ^= 1u8 << rng.usize(8);
            }
        } else if i < 5000 {
            buf.extend_from_slice(&valid10);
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

    println!("suite,file,raw,probe,br11,zstd22,v7_p4,l9_rans,l9_vs_br11,l9_enc_mbs,l9_st_dec,l9_mt_dec,l10_max,l10_vs_br11,l10_dec_mbs,tv2_bwt,tv2_vs_br11");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dev_ex_bwt = 0usize;
    let mut dev_ex_l10 = 0usize;
    let mut dev_ex_br11 = 0usize;
    let mut hold_bwt = 0usize;
    let mut hold_l10 = 0usize;
    let mut hold_br11 = 0usize;
    let mut web_wins_l9 = 0usize;
    let mut web_wins_l10 = 0usize;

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
        assert_eq!(back, data, "roundtrip L9 failed on {name}");

        let tm = Instant::now();
        let back_mt = bwt_cm::decompress_mt(&packed, data.len(), 4).unwrap();
        let mt_ms = tm.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(back_mt, data, "roundtrip L9 MT failed on {name}");

        let packed10 = bwt_cm::compress(&data, 10).unwrap();
        let t10 = Instant::now();
        let back10 = bwt_cm::decompress(&packed10, data.len()).unwrap();
        let dec10_ms = t10.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(back10, data, "roundtrip L10 failed on {name}");

        let raw_mb = data.len() as f64 / 1_000_000.0;
        let bwt_enc = raw_mb / (enc_ms / 1000.0);
        let bwt_dec = raw_mb / (dec_ms / 1000.0);
        let bwt_mt = raw_mb / (mt_ms / 1000.0);
        let l10_dec = raw_mb / (dec10_ms / 1000.0);
        let d_raw = (packed.len() as f64 - br11 as f64) * 100.0 / br11 as f64;
        let d_l10 = (packed10.len() as f64 - br11 as f64) * 100.0 / br11 as f64;

        let tv2_bytes = if probed {
            if let Some(m) = text_v2::probe(&data) {
                if let Some((tr, meta)) = text_v2::forward(&data, m) {
                    if let Some(p2) = bwt_cm::compress(&tr, 9) {
                        let tr_back = bwt_cm::decompress(&p2, tr.len()).unwrap();
                        let orig = text_v2::inverse(&tr_back, &meta, data.len()).unwrap();
                        assert_eq!(orig, data, "text_v2+bwt roundtrip failed on {name}");
                        p2.len() + meta.len() + 4
                    } else {
                        packed.len()
                    }
                } else {
                    packed.len()
                }
            } else {
                packed.len()
            }
        } else {
            packed.len()
        };
        let d_tv2 = (tv2_bytes as f64 - br11 as f64) * 100.0 / br11 as f64;

        if suite == "web_dev" || suite == "web_hold" {
            if packed.len() < br11 {
                web_wins_l9 += 1;
            }
            if packed10.len() < br11 {
                web_wins_l10 += 1;
            }
        }
        if suite == "web_dev" && name != "whatwg-html-spec.html" {
            dev_ex_bwt += packed.len();
            dev_ex_l10 += packed10.len();
            dev_ex_br11 += br11;
        } else if suite == "web_hold" {
            hold_bwt += packed.len();
            hold_l10 += packed10.len();
            hold_br11 += br11;
        }

        println!(
            "{suite},{name},{},{probed},{br11},{z22},{v7p4},{},{d_raw:+.2}%,{bwt_enc:.2},{bwt_dec:.2},{bwt_mt:.2},{},{d_l10:+.2}%,{l10_dec:.2},{tv2_bytes},{d_tv2:+.2}%",
            data.len(),
            packed.len(),
            packed10.len()
        );
    }
    println!("web_wins_vs_br11: l9_rans={web_wins_l9}/14 l10_max={web_wins_l10}/14");
    println!(
        "TOTAL web_dev ex-WHATWG: l9_rans={dev_ex_bwt} ({:+.2}%) l10_max={dev_ex_l10} ({:+.2}%) br11={dev_ex_br11}",
        (dev_ex_bwt as f64 - dev_ex_br11 as f64) * 100.0 / dev_ex_br11 as f64,
        (dev_ex_l10 as f64 - dev_ex_br11 as f64) * 100.0 / dev_ex_br11 as f64
    );
    println!(
        "TOTAL web_hold:          l9_rans={hold_bwt} ({:+.2}%) l10_max={hold_l10} ({:+.2}%) br11={hold_br11}",
        (hold_bwt as f64 - hold_br11 as f64) * 100.0 / hold_br11 as f64,
        (hold_l10 as f64 - hold_br11 as f64) * 100.0 / hold_br11 as f64
    );
}
