#[allow(dead_code)]
#[path = "../src/v7/col_entropy.rs"]
mod col_entropy;
#[allow(dead_code)]
#[path = "../src/v7/numeric_vec.rs"]
mod numeric_vec;
#[allow(dead_code)]
#[path = "../src/v7/records.rs"]
mod records;
#[allow(dead_code)]
#[path = "../src/v7/table_v2.rs"]
mod table_v2;
#[allow(dead_code)]
#[path = "../src/v7/tensor.rs"]
mod tensor;

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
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
}

#[test]
fn col_entropy_roundtrip_and_fuzz() {
    let mut rng = Rng(0xC01E_0701_2026_0001);
    let cases: Vec<Vec<u8>> = vec![
        vec![],
        vec![7],
        vec![42; 10_000],
        vec![0; 50_000],
        (0..2000).map(|i| if i % 137 == 0 { 1 } else { 0 }).collect(),
        (0..4096).map(|i| (i % 4) as u8).collect(),
        (0..4099).map(|i| (i % 3) as u8).collect(),
        (0..4097).map(|i| (i % 5) as u8).collect(),
        (0..4099).map(|i| (i % 6) as u8).collect(),
        (0..4096).map(|i| (i % 16) as u8).collect(),
        (0..8192).map(|_| (rng.next_u64() & 0xFF) as u8).collect(),
        (0..8192).map(|_| ((rng.next_u64() % 11) + (rng.next_u64() % 5)) as u8).collect(),
        b"repeated string repeated string repeated string repeated string repeated string ".repeat(80),
    ];
    let mut sc = col_entropy::Scratch::new();
    for c in &cases {
        let mut enc = Vec::new();
        col_entropy::encode_bytes_scratch(c, false, false, &mut sc, &mut enc);
        let dec = col_entropy::decode_bytes(&enc, c.len()).expect("decode_bytes");
        assert_eq!(&dec, c);

        let mut blob = Vec::new();
        col_entropy::encode_bytes_scratch(c, true, false, &mut sc, &mut blob);
        let bdec = col_entropy::decode_blob(&blob, c.len()).expect("decode_blob");
        assert_eq!(&bdec, c);
    }

    let ints: Vec<i64> = (0..5000)
        .map(|i| match i % 5 {
            0 => i as i64 * 60,
            1 => -(i as i64),
            2 => (rng.next_u64() as i64) >> 12,
            3 => i64::MIN / 4,
            _ => 0,
        })
        .collect();
    let mut enc_i = Vec::new();
    col_entropy::encode_i64_series_scratch(&ints, 3, &mut sc, &mut enc_i);
    let mut pos = 0;
    let dec_i = col_entropy::decode_i64_series(&enc_i, &mut pos, ints.len()).expect("decode_i64");
    assert_eq!(pos, enc_i.len());
    assert_eq!(dec_i, ints);

    // Arithmetic progression and constant.
    for series in [vec![123i64; 1000], (0..1000).map(|i| -500 + i * 900).collect()] {
        let mut e = Vec::new();
        col_entropy::encode_i64_series_scratch(&series, 3, &mut sc, &mut e);
        assert!(e.len() < 20, "const/arith should be tiny: {}", e.len());
        let mut p = 0;
        assert_eq!(col_entropy::decode_i64_series(&e, &mut p, series.len()).unwrap(), series);
        assert_eq!(p, e.len());
    }

    // Extremes including i64::MIN / i64::MAX wrapping delta.
    let extremes = vec![i64::MIN, i64::MAX, 0, -1, 1, i64::MIN, i64::MAX];
    let mut e = Vec::new();
    col_entropy::encode_i64_series_scratch(&extremes, 3, &mut sc, &mut e);
    let mut p = 0;
    assert_eq!(col_entropy::decode_i64_series(&e, &mut p, extremes.len()).unwrap(), extremes);

    // Adversarial u64::MAX / oversized varint headers must return Err without panicking.
    let max_vi = [0xFFu8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
    let mut pos = 0;
    assert_eq!(col_entropy::read_varint(&max_vi, &mut pos).unwrap(), u64::MAX);
    let mut bad_tbl = vec![0u8, b','];
    bad_tbl.extend_from_slice(&max_vi);
    assert!(table_v2::decompress(&bad_tbl, 1024).is_err());
    let mut bad_rec = vec![1u8, 2];
    bad_rec.extend_from_slice(&max_vi);
    bad_rec.push(1);
    assert!(records::decompress(&bad_rec, 1024).is_err());
    let mut bad_num = vec![4u8];
    bad_num.extend_from_slice(&max_vi);
    assert!(numeric_vec::decompress(&bad_num, 1024).is_err());
    let mut bad_rz = vec![4u8];
    bad_rz.extend_from_slice(&max_vi);
    assert!(col_entropy::decode_bytes(&bad_rz, 1024).is_err());
    let mut bad_blk = Vec::new();
    bad_blk.extend_from_slice(&max_vi);
    let mut bp = 0;
    assert!(col_entropy::read_block(&bad_blk, &mut bp, 1024).is_err());

    // Non-canonical overlong varint ([0x80, 0x00]) must be rejected.
    let mut np = 0;
    assert_eq!(col_entropy::read_varint(&[0x80, 0x00], &mut np).unwrap_err(), "invalid varint");
    assert!(table_v2::decompress(&[0, b',', 0x80, 0x00], 64).is_err());
    assert!(records::decompress(&[1, 2, 0x80, 0x00, 1], 64).is_err());
    assert!(numeric_vec::decompress(&[4, 0x80, 0x00], 64).is_err());

    // Regression tests for verifier #40 DoS/recursion/OOM guards.
    // 1) Chained TAG_RLE_ZERO_TANS4 must reject nesting cleanly (no stack overflow / 2^N OOM).
    let mut rz_chain = Vec::new();
    for _ in 0..20 {
        rz_chain.push(4u8); // TAG_RLE_ZERO_TANS4
        col_entropy::write_varint(&mut rz_chain, 32);
    }
    rz_chain.extend_from_slice(&[1u8, 0]);
    assert!(col_entropy::decode_bytes(&rz_chain, 16).is_err());

    // 2) Nested COL_EQ_MASK must reject nesting cleanly (no stack overflow).
    let mut eq_chain = vec![0u8, b',', 0, 16, 3, 1, 0]; // header len 0, 16 rows, 3 cols, col0=const ""
    for _ in 0..2 {
        eq_chain.push(4); // COL_EQ_MASK
        eq_chain.push(0); // src=0
        col_entropy::write_varint(&mut eq_chain, 2);
        eq_chain.extend_from_slice(&[1, 0]); // TAG_CONST 0 mask
    }
    eq_chain.extend_from_slice(&[1, 0]);
    assert!(table_v2::decompress(&eq_chain, 1024).is_err());

    // 3) Huge u64::MAX / 2 raw_len / verb_raw_len / vb_len must fail before allocating.
    let mut huge_vi = Vec::new();
    col_entropy::write_varint(&mut huge_vi, u64::MAX / 2);
    let mut bad_vb = vec![6u8]; // mode 6 = order-0 vb+lz
    bad_vb.extend_from_slice(&huge_vi);
    let mut vp = 0;
    assert!(col_entropy::decode_i64_series(&bad_vb, &mut vp, 32).is_err());

    let mut bad_tbl_raw = vec![0u8, b',', 0, 16, 2, 0]; // hdr="", 16 rows, 2 cols, col0=RAW
    bad_tbl_raw.extend_from_slice(&huge_vi);
    bad_tbl_raw.push(0);
    assert!(table_v2::decompress(&bad_tbl_raw, 1024).is_err());

    let mut bad_rec_verb = vec![1u8, 2, 16, 1, 2, 1, 1]; // total=16, nschemas=1, schema_ids=CONST(1)
    bad_rec_verb.extend_from_slice(&huge_vi);
    assert!(records::decompress(&bad_rec_verb, 1024).is_err());

    // 4) records total_lines > expected_len + 1 must fail before allocating.
    let mut bad_rec_lines = vec![1u8, 2];
    col_entropy::write_varint(&mut bad_rec_lines, 1000);
    bad_rec_lines.push(1);
    assert!(records::decompress(&bad_rec_lines, 50).is_err());

    // 5) Nested COL_SPLIT and COL_MAP plus huge COL_MAP raw_len must fail cleanly.
    let nested_split = [0u8, b',', 0, 16, 2, 9, 1, 9, 1, 1, 0, 1, 0];
    assert!(table_v2::decompress(&nested_split, 1024).is_err());
    let mut bad_map = vec![0u8, b',', 0, 16, 2, 1, 0, 10, 0];
    bad_map.extend_from_slice(&huge_vi);
    assert!(table_v2::decompress(&bad_map, 1024).is_err());
    let bad_split_dict = [0u8, b',', 0, 16, 2, 11, 1, 17, 1, 0];
    assert!(table_v2::decompress(&bad_split_dict, 1024).is_err());
    // Nested COL_DICT_RLE_SPLIT must reject nesting cleanly (no stack overflow / fanout).
    let nested_split_dict = [0u8, b',', 0, 16, 2, 11, 16, 1, 11, 16, 1, 1, 0, 0, 0, 0];
    assert!(table_v2::decompress(&nested_split_dict, 1024).is_err());
}

#[test]
fn table_v2_edge_cases_and_fuzz() {
    // Edge cases: empty, 1 row, irregular columns, quotes, CRLF, no trailing newline, bad calendar dates, trailing zeros.
    assert!(!table_v2::probe(b""));
    assert!(!table_v2::probe(b"a,b\n1,2\n"));
    assert!(table_v2::compress(b"a,b\n1,2\n", 3).is_none());

    let mut tricky = String::from("site,ts,date,sec,space_ts,val,opt,note,dup_sec\r\n");
    for i in 0..80 {
        let note = if i % 3 == 0 { r#""a,""b,c""""# } else { "ok" };
        let val = ["-0.0", "1.20", "1.2", "-3.456", "0.001", "12.345"][i % 6];
        let opt = if i % 4 == 0 { "NA".to_string() } else { format!("{i}") };
        let day = if i % 20 == 0 { 30 } else { (i % 28) + 1 };
        let sec = format!("25:{:02}:{:02}", i % 60, (i * 7) % 60);
        tricky.push_str(&format!(
            "\"S1\",2024-02-{day:02}T23:59:{:02},2024-02-{day:02},{sec},2024-02-{day:02} 12:{:02}:00,{val},{opt},{note},{sec}\r\n",
            i % 60, i % 60
        ));
    }
    let bytes = tricky.as_bytes();
    assert!(table_v2::probe(bytes));
    let packed = table_v2::compress(bytes, 3).expect("compress tricky csv");
    assert_eq!(table_v2::decompress(&packed, bytes.len()).unwrap(), bytes);
    // Without trailing newline.
    let no_nl = &bytes[..bytes.len() - 2];
    let packed_no_nl = table_v2::compress(no_nl, 3).expect("compress no_nl");
    assert_eq!(table_v2::decompress(&packed_no_nl, no_nl.len()).unwrap(), no_nl);

    // Real leap year transition.
    let mut leap = String::from("dt,val,c1,c2,flag\n");
    for i in 0..3000 {
        let day = if i < 1440 { "2024-02-28" } else if i < 2880 { "2024-02-29" } else { "2024-03-01" };
        let m = i % 1440;
        leap.push_str(&format!(
            "{day} {:02}:{:02},{:.3},0,0,{}\n",
            m / 60, m % 60, (i as f64 - 1500.0) * 0.003, usize::from(i % 50 == 0)
        ));
    }
    let lb = leap.as_bytes();
    let lp = table_v2::compress(lb, 3).expect("compress leap");
    assert_eq!(table_v2::decompress(&lp, lb.len()).unwrap(), lb);

    // Fixed-width space-separated table.
    let mut fw = String::new();
    for i in 0..200 {
        fw.push_str(&format!("12345 20240101 {:04} {:>7.1} {:>7.3} C {:>4}\n", (i % 24) * 100, -4.4 + (i as f64) * 0.1, 2.514, i));
    }
    let fwb = fw.as_bytes();
    assert!(table_v2::probe(fwb));
    let fwp = table_v2::compress(fwb, 3).expect("compress fixed width");
    assert_eq!(table_v2::decompress(&fwp, fwb.len()).unwrap(), fwb);

    // Corrupt / truncation + mutation fuzz (2,000 cases).
    for cut in 0..lp.len().min(300) {
        assert!(table_v2::decompress(&lp[..cut], lb.len()).is_err());
    }
    let mut rng = Rng(0x7AB1_E002_DEAD_BEEF);
    for _ in 0..2000 {
        let mut bad = packed.clone();
        let flips = 1 + rng.usize(4);
        for _ in 0..flips {
            let idx = rng.usize(bad.len());
            bad[idx] ^= (1 + rng.usize(255)) as u8;
        }
        let _ = table_v2::decompress(&bad, bytes.len());
        if rng.usize(5) == 0 {
            let _ = table_v2::decompress(&bad, bytes.len().saturating_add(rng.usize(64)));
        }
    }
}

#[test]
fn records_edge_cases_and_fuzz() {
    let mut jsonl = String::new();
    for i in 0..400 {
        if i % 37 == 0 {
            // Nested object + escaped string -> verbatim fallback.
            jsonl.push_str(&format!(
                "{{\"ts\":\"2024-05-01T00:{:02}:{:02}Z\",\"nested\":{{\"a\":{i}}},\"msg\":\"hi\\\"there\"}}\n",
                (i / 60) % 60, i % 60
            ));
        } else {
            let val = if i % 10 == 0 { "-0" } else if i % 10 == 1 { "1.0" } else { "2.35" };
            jsonl.push_str(&format!(
                "{{\"ts\":\"2024-05-01T00:{:02}:{:02}Z\",\"svc\":\"api-gw\",\"level\":\"INFO\",\"status\":{},\"lat\":{val},\"ok\":true}}\n",
                (i / 60) % 60, i % 60, if i % 9 == 0 { 500 } else { 200 }
            ));
        }
    }
    let jb = jsonl.as_bytes();
    assert!(records::probe(jb));
    let jp = records::compress(jb, 3).expect("compress jsonl");
    assert_eq!(records::decompress(&jp, jb.len()).unwrap(), jb);

    let mut logs = String::new();
    for i in 0..400 {
        logs.push_str(&format!(
            "2024-05-01T00:{:02}:{:02}Z host=web-{} method=GET path=\"/api/v1/items\" status={} bytes={}\n",
            (i / 60) % 60, i % 60, i % 4, if i % 11 == 0 { 404 } else { 200 }, 512 + (i % 7) * 32
        ));
    }
    let lb = logs.as_bytes();
    assert!(records::probe(lb));
    let lp = records::compress(lb, 3).expect("compress logs");
    assert_eq!(records::decompress(&lp, lb.len()).unwrap(), lb);

    let mut rng = Rng(0x1065_ABCD_1234_5678);
    for _ in 0..1500 {
        let mut bad = jp.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = records::decompress(&bad, jb.len());
    }
}

#[test]
fn numeric_vec_edge_cases_and_fuzz() {
    // Random bytes must NOT trigger probe!
    let mut rng = Rng(0x9876_5432_10FE_DCBA);
    let random: Vec<u8> = (0..65536).map(|_| (rng.next_u64() >> 32) as u8).collect();
    assert!(!numeric_vec::probe(&random));
    assert!(numeric_vec::compress(&random, 3).is_none());

    // Float32 with NaN, Inf, -0.0, smooth sine + tail bytes.
    let mut f32_bytes = Vec::new();
    for i in 0..20_000 {
        let v: f32 = match i {
            10 => f32::NAN,
            11 => f32::INFINITY,
            12 => f32::NEG_INFINITY,
            13 => -0.0,
            _ => (i as f32 * 0.002).sin() * 100.0,
        };
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    f32_bytes.extend_from_slice(&[0xDE, 0xAD, 0xBE]); // unaligned tail
    assert!(numeric_vec::probe(&f32_bytes));
    let fp = numeric_vec::compress(&f32_bytes, 6).expect("compress f32");
    assert_eq!(numeric_vec::decompress(&fp, f32_bytes.len()).unwrap(), f32_bytes);

    // Float64 telemetry.
    let mut f64_bytes = Vec::new();
    for i in 0..10_000 {
        let v = 1013.25 + (i as f64 * 0.01).cos() * 0.5;
        f64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert!(numeric_vec::probe(&f64_bytes));
    let dp = numeric_vec::compress(&f64_bytes, 3).expect("compress f64");
    assert_eq!(numeric_vec::decompress(&dp, f64_bytes.len()).unwrap(), f64_bytes);

    // Mutation fuzz (1,500 cases -> total 5,000+ across suite).
    for _ in 0..1500 {
        let mut bad = fp.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = numeric_vec::decompress(&bad, f32_bytes.len());
    }
    for cut in 0..dp.len().min(150) {
        assert!(numeric_vec::decompress(&dp[..cut], f64_bytes.len()).is_err());
    }

    // ALP f64 (4-ch mixed precision + exceptions: -0.0, NaN payload, +-Inf, subnormal, unaligned tail).
    let mut alp64 = Vec::new();
    for i in 0..8_192usize {
        let v: f64 = match (i / 4, i % 4) {
            (10, 0) => -0.0,
            (20, 1) => f64::from_bits(0x7ff8_0000_0000_1234),
            (30, 2) => f64::INFINITY,
            (40, 3) => f64::NEG_INFINITY,
            (50, 0) => f64::from_bits(1),
            (k, 0) => ((2000 + (k % 100)) as f64) / 100.0,
            (k, 1) => ((10132500 + (k % 500) * 3) as f64) / 10000.0,
            (k, 2) => ((480 + (k % 20)) as f64) / 10.0,
            (k, _) => ((100000 + (k % 1000)) as f64) / 1_000_000.0,
        };
        alp64.extend_from_slice(&v.to_le_bytes());
    }
    alp64.extend_from_slice(&[0xCA, 0xFE, 0x01]);
    assert!(numeric_vec::probe(&alp64));
    let ap64 = numeric_vec::compress(&alp64, 3).expect("compress alp64");
    assert_eq!(ap64[0], 0x88, "expected FMT_ALP_F64");
    assert!(ap64.len() * 4 < alp64.len(), "expected >4x ALP f64 compression, got {}", ap64.len());
    assert_eq!(numeric_vec::decompress(&ap64, alp64.len()).unwrap(), alp64);
    for _ in 0..1000 {
        let mut bad = ap64.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = numeric_vec::decompress(&bad, alp64.len());
    }
    for cut in 0..ap64.len().min(120) {
        assert!(numeric_vec::decompress(&ap64[..cut], alp64.len()).is_err());
    }
    // Adversarial ALP headers.
    assert!(numeric_vec::decompress(&[0x88, 3, 0, 4, 4, 4, 0, 0], 64).is_err()); // ch=3 invalid
    assert!(numeric_vec::decompress(&[0x88, 1, 0, 16, 0, 0], 64).is_err()); // exp=16 invalid

    // ALP f32 (decimal-rounded + exceptions + unaligned tail).
    let mut alp32 = Vec::new();
    for i in 0..8_192usize {
        let v: f32 = match i {
            5 => -0.0,
            17 => f32::from_bits(0x7fc0_0055),
            29 => f32::INFINITY,
            _ => ((10000 + (i % 200)) as f32) / 1000.0,
        };
        alp32.extend_from_slice(&v.to_le_bytes());
    }
    alp32.extend_from_slice(&[0x77]);
    let ap32 = numeric_vec::compress(&alp32, 3).expect("compress alp32");
    assert_eq!(ap32[0], 0x84, "expected FMT_ALP_F32");
    assert_eq!(numeric_vec::decompress(&ap32, alp32.len()).unwrap(), alp32);

    // Records CLF timestamp rollover (leap day + midnight) & invalid-month fallback.
    let mut clf_log = String::new();
    for i in 0..120usize {
        let day = if i < 60 { "29/Feb/2024" } else { "01/Mar/2024" };
        let hh = if i < 60 { 23 } else { 0 };
        let mm = i % 60;
        clf_log.push_str(&format!(
            "10.0.0.{} - - [{day}:{hh:02}:{mm:02}:59 +0000] \"GET /ok HTTP/1.1\" 200 {}\n",
            i % 4,
            100 + i
        ));
    }
    let cb = clf_log.as_bytes();
    let cp = records::compress(cb, 3).expect("compress clf");
    assert_eq!(records::decompress(&cp, cb.len()).unwrap(), cb);

    // Pre-1970 CLF timestamps must fall back cleanly instead of failing decode on `secs < 0`.
    let mut clf_old = String::new();
    for i in 0..40usize {
        clf_old.push_str(&format!(
            "10.0.0.1 - - [31/Dec/1969:23:59:{:02} +0000] \"GET /old HTTP/1.1\" 200 {}\n",
            i % 60,
            50 + i
        ));
    }
    let cob = clf_old.as_bytes();
    if let Some(cop) = records::compress(cob, 3) {
        assert_eq!(records::decompress(&cop, cob.len()).unwrap(), cob);
    }

    // Table v2 binary01 (both sparse runs<=64 and dense runs>64) + affix midnight rollover.
    let mut tbl = String::from("ts,a,b\n");
    for i in 0..300usize {
        let sparse = if i == 150 { 1 } else { 0 };
        let dense = (i ^ (i >> 1)) & 1;
        let hh = 23 + (i >= 180) as usize;
        let day = if hh >= 24 { 2 } else { 1 };
        let hh = hh % 24;
        tbl.push_str(&format!("2024-01-{day:02} {hh:02}:{:02},{sparse},{dense}\n", i % 60));
    }
    let tb = tbl.as_bytes();
    let tp = table_v2::compress(tb, 3).expect("compress binary01");
    assert_eq!(table_v2::decompress(&tp, tb.len()).unwrap(), tb);
    let tp9 = table_v2::compress(tb, 9).expect("compress binary01 L9");
    assert_eq!(table_v2::decompress(&tp9, tb.len()).unwrap(), tb);

    // Heterogeneous concatenated segment (XML text + 16-bit image + binary) must NOT trip numeric_vec::probe.
    let mut mixed = Vec::new();
    for _ in 0..800 {
        mixed.extend_from_slice(b"<record id=\"123\" type=\"chemical\"><formula>C6H12O6</formula></record>\n");
    }
    for i in 0..32_768usize {
        let px = ((i as u32 * 3) % 4096) as u16;
        mixed.extend_from_slice(&px.to_le_bytes());
    }
    for _ in 0..800 {
        mixed.extend_from_slice(b"PK\x03\x04xml text payload inside mixed archive segment 1234567890\n");
    }
    assert!(!numeric_vec::probe(&mixed), "mixed segment must not false-positive in numeric_vec::probe");

    // JSONL must yield to `records`, not be hijacked by `table_v2::probe`.
    let mut jsonl_sample = String::new();
    for i in 0..32 {
        jsonl_sample.push_str(&format!("{{\"ts\":{i},\"svc\":\"api\",\"ok\":true}}\n"));
    }
    assert!(!table_v2::probe(jsonl_sample.as_bytes()));
    assert!(records::probe(jsonl_sample.as_bytes()));
}

fn bench_cli(cmd: &str, args_enc: &[&str], args_dec: &[&str], data: &[u8], rounds: usize) -> Option<(usize, f64, f64)> {
    let mut enc_times = Vec::with_capacity(rounds);
    let mut dec_times = Vec::with_capacity(rounds);
    let mut packed = Vec::new();
    for r in 0..=rounds {
        let t0 = Instant::now();
        let mut child = Command::new(cmd)
            .args(args_enc)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut stdin = child.stdin.take()?;
        let out = std::thread::scope(|s| {
            let writer = s.spawn(move || {
                let _ = stdin.write_all(data);
                drop(stdin);
            });
            let res = child.wait_with_output();
            let _ = writer.join();
            res
        })
        .ok()?;
        let enc_s = t0.elapsed().as_secs_f64();
        if !out.status.success() {
            return None;
        }
        packed = out.stdout;

        let t1 = Instant::now();
        let mut dchild = Command::new(cmd)
            .args(args_dec)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut dstdin = dchild.stdin.take()?;
        let pslice = packed.as_slice();
        let dout = std::thread::scope(|s| {
            let writer = s.spawn(move || {
                let _ = dstdin.write_all(pslice);
                drop(dstdin);
            });
            let res = dchild.wait_with_output();
            let _ = writer.join();
            res
        })
        .ok()?;
        let dec_s = t1.elapsed().as_secs_f64();
        if !dout.status.success() || dout.stdout != data {
            return None;
        }
        if r > 0 {
            enc_times.push(enc_s);
            dec_times.push(dec_s);
        }
    }
    enc_times.sort_by(|a, b| a.total_cmp(b));
    dec_times.sort_by(|a, b| a.total_cmp(b));
    Some((packed.len(), enc_times[rounds / 2], dec_times[rounds / 2]))
}

fn bench_inmem<F, G>(data: &[u8], rounds: usize, mut enc: F, mut dec: G) -> Option<(usize, f64, f64)>
where
    F: FnMut(&[u8]) -> Option<Vec<u8>>,
    G: FnMut(&[u8], usize) -> Result<Vec<u8>, String>,
{
    let mut et = Vec::with_capacity(rounds);
    let mut dt = Vec::with_capacity(rounds);
    let mut packed = Vec::new();
    for r in 0..=rounds {
        let t0 = Instant::now();
        packed = enc(data)?;
        let e = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let restored = dec(&packed, data.len()).ok()?;
        let d = t1.elapsed().as_secs_f64();
        assert_eq!(restored, data, "roundtrip mismatch!");
        if r > 0 {
            et.push(e);
            dt.push(d);
        }
    }
    et.sort_by(|a, b| a.total_cmp(b));
    dt.sort_by(|a, b| a.total_cmp(b));
    Some((packed.len(), et[rounds / 2], dt[rounds / 2]))
}

fn mbs(bytes: usize, secs: f64) -> f64 {
    (bytes as f64 / 1_000_000.0) / secs.max(1e-9)
}

#[test]
fn benchmark_realworld_tables_and_structured() {
    if cfg!(debug_assertions) {
        return; // Benchmarks only run meaningfully under --release.
    }
    let mut paths = Vec::new();
    for dir in ["../../target/field-fresh", "../../target/more-stations"] {
        let p = Path::new(dir);
        if p.is_dir() {
            if let Ok(rd) = fs::read_dir(p) {
                for entry in rd.flatten() {
                    let ep = entry.path();
                    if ep.is_file() {
                        paths.push(ep);
                    }
                }
            }
        }
    }
    paths.sort();

    println!("\n=== table_v2 vs legacy table:6 (in-memory) vs zstd:3/22 & brotli:11 (CLI, incl. fork overhead) ===");
    println!(
        "{:<36} {:>9} | {:>8} {:>7} {:>7} | {:>8} {:>7} {:>7} | {:>8} {:>8} {:>8}",
        "File", "RawB", "v2B", "v2Enc", "v2Dec", "v5B", "v5Enc", "v5Dec", "zstd3B", "zstd22B", "br11B"
    );
    let mut sum_v2 = 0usize;
    let mut sum_v5 = 0usize;
    let mut sum_z3 = 0usize;
    let mut sum_z22 = 0usize;
    let mut sum_br11 = 0usize;
    let mut faster_v5_enc = 0usize;
    let mut faster_v5_dec = 0usize;
    let mut smaller_v5 = 0usize;
    let mut smaller_z22 = 0usize;
    let mut smaller_br11 = 0usize;
    let slow_cli = std::env::var("BENCH_SLOW_CLI").is_ok();
    let v2_level = std::env::var("TABLE_V2_LEVEL")
        .ok()
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(3);
    println!("(table_v2 level={v2_level}, numeric_vec level=3)");
    for path in &paths {
        let data = fs::read(path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy();
        let probe_ok = table_v2::probe(&data);
        let v2 = bench_inmem(&data, 7, |d| table_v2::compress(d, v2_level), table_v2::decompress);
        let v5 = bench_inmem(
            &data,
            7,
            |d| Some(prism_lzx::table::compress(d)),
            |b, n| prism_lzx::table::decompress(b, n).map_err(|e| e.to_string()),
        )
        .unwrap();
        let z3 = bench_cli("zstd", &["-3", "-q", "-c"], &["-d", "-q", "-c"], &data, 3);
        let z22 = if slow_cli {
            bench_cli("zstd", &["-22", "--ultra", "-q", "-c"], &["-d", "-q", "-c"], &data, 1)
        } else {
            None
        };
        let br11 = if slow_cli {
            bench_cli("brotli", &["-q", "11", "-c"], &["-d", "-c"], &data, 1)
        } else {
            None
        };

        let (v2b, v2e, v2d) = match v2 {
            Some(x) => x,
            None => {
                println!("{:<36} {:>9} | FALLBACK (probe={probe_ok})", name, data.len());
                continue;
            }
        };
        let z3b = z3.map(|x| x.0).unwrap_or(0);
        let z22b = z22.map(|x| x.0).unwrap_or(0);
        let br11b = br11.map(|x| x.0).unwrap_or(0);
        sum_v2 += v2b;
        sum_v5 += v5.0;
        sum_z3 += z3b;
        sum_z22 += z22b;
        sum_br11 += br11b;
        if v2b < v5.0 { smaller_v5 += 1; }
        if v2e < v5.1 { faster_v5_enc += 1; }
        if v2d < v5.2 { faster_v5_dec += 1; }
        if z22b > 0 && v2b < z22b { smaller_z22 += 1; }
        if br11b > 0 && v2b < br11b { smaller_br11 += 1; }
        println!(
            "{:<36} {:>9} | {:>8} {:>7.0} {:>7.0} | {:>8} {:>7.0} {:>7.0} | {:>8} {:>8} {:>8}{}",
            name,
            data.len(),
            v2b,
            mbs(data.len(), v2e),
            mbs(data.len(), v2d),
            v5.0,
            mbs(data.len(), v5.1),
            mbs(data.len(), v5.2),
            z3b,
            z22b,
            br11b,
            if !probe_ok { " [PROBE=FALSE]" } else { "" }
        );
    }
    if !paths.is_empty() {
        println!(
            "TOTAL ({} files): v2={}B v5={}B zstd3={}B zstd22={}B br11={}B | vs v5: smaller={} enc+={} dec+={} | vs z22 smaller={} | vs br11 smaller={}",
            paths.len(), sum_v2, sum_v5, sum_z3, sum_z22, sum_br11, smaller_v5, faster_v5_enc, faster_v5_dec, smaller_z22, smaller_br11
        );
    }

    // Synthetic-realistic JSONL, Server Logs, Float32/Float64 Telemetry & Int32 arrays (4-5 MB each).
    println!("\n=== records & numeric_vec synthetic-realistic benchmarks (in-memory vs CLI size/enc/dec) ===");
    let mut jsonl = String::with_capacity(5_000_000);
    let mut rng = Rng(0x2026_1220_0000_0001);
    let svcs = ["auth-api", "billing", "edge-gw", "search-idx", "worker"];
    let lvls = ["INFO", "INFO", "INFO", "WARN", "ERROR"];
    let routes = ["/v1/users", "/v1/orders", "/v1/search", "/healthz", "/v1/tokens"];
    for i in 0..42_000usize {
        let day = 1 + (i / 1440) % 28;
        let m = i % 1440;
        let lat = 1.2 + ((rng.next_u64() % 400) as f64) * 0.05;
        let status = if i % 29 == 0 { 500 } else if i % 13 == 0 { 404 } else { 200 };
        jsonl.push_str(&format!(
            "{{\"ts\":\"2026-03-{day:02}T{:02}:{:02}:00Z\",\"service\":\"{}\",\"level\":\"{}\",\"route\":\"{}\",\"status\":{status},\"latency_ms\":{lat:.2},\"bytes\":{}}}\n",
            m / 60, m % 60, svcs[rng.usize(svcs.len())], lvls[rng.usize(lvls.len())], routes[rng.usize(routes.len())], 256 + (rng.next_u64() % 4096)
        ));
    }
    let mut logs = String::with_capacity(5_000_000);
    for i in 0..55_000usize {
        let day = 1 + (i / 3600) % 28;
        let s = i % 3600;
        let status = if i % 40 == 0 { 502 } else if i % 15 == 0 { 404 } else { 200 };
        logs.push_str(&format!(
            "2026-03-{day:02}T{:02}:{:02}:{:02}Z host=web-{:02} method=GET path=\"{}\" status={status} bytes={}\n",
            (s / 3600) % 24, (s / 60) % 60, s % 60, i % 8, routes[i % routes.len()], 1024 + (i % 64) * 16
        ));
    }
    let mut f64_sensor = Vec::with_capacity(4_000_000);
    for i in 0..500_000usize {
        let v = 21.5 + (i as f64 * 0.0005).sin() * 2.5 + ((i % 7) as f64) * 0.0001;
        f64_sensor.extend_from_slice(&v.to_le_bytes());
    }
    let mut f32_wave = Vec::with_capacity(4_000_000);
    for i in 0..1_000_000usize {
        let v = (i as f32 * 0.001).sin() * 100.0;
        f32_wave.extend_from_slice(&v.to_le_bytes());
    }
    let mut i32_ts = Vec::with_capacity(4_000_000);
    for i in 0..1_000_000usize {
        let v: i32 = 1_700_000_000i32.wrapping_add((i as i32) * 60 + (i % 3) as i32);
        i32_ts.extend_from_slice(&v.to_le_bytes());
    }

    for (label, data, is_rec) in [
        ("synth_jsonl_5M", jsonl.as_bytes(), true),
        ("synth_logs_5M", logs.as_bytes(), true),
        ("synth_f64_sensor_4M", f64_sensor.as_slice(), false),
        ("synth_f32_wave_4M", f32_wave.as_slice(), false),
        ("synth_i32_ts_4M", i32_ts.as_slice(), false),
    ] {
        let res = if is_rec {
            assert!(records::probe(data), "records probe failed on {label}");
            bench_inmem(data, 5, |d| records::compress(d, v2_level), records::decompress)
        } else {
            assert!(numeric_vec::probe(data), "numeric_vec probe failed on {label}");
            bench_inmem(data, 5, |d| numeric_vec::compress(d, v2_level), numeric_vec::decompress)
        }
        .unwrap();
        let z3 = bench_cli("zstd", &["-3", "-q", "-c"], &["-d", "-q", "-c"], data, 2).unwrap();
        let z22 = if slow_cli {
            bench_cli("zstd", &["-22", "--ultra", "-q", "-c"], &["-d", "-q", "-c"], data, 1)
        } else {
            None
        };
        let br11 = if slow_cli {
            bench_cli("brotli", &["-q", "11", "-c"], &["-d", "-c"], data, 1)
        } else {
            None
        };
        println!(
            "{:<22} raw={:>7} | v7={:>7} ({:>6.0}/{:>6.0} MB/s) | z3={:>7} ({:>6.0}/{:>6.0}) | z22={:>7} | br11={:>7}",
            label, data.len(),
            res.0, mbs(data.len(), res.1), mbs(data.len(), res.2),
            z3.0, mbs(data.len(), z3.1), mbs(data.len(), z3.2),
            z22.map(|x| x.0).unwrap_or(0),
            br11.map(|x| x.0).unwrap_or(0),
        );
    }
}

#[test]
fn table_v2_transitive_eq_mask_map_and_stateful_src_roundtrip() {
    // 4-column table where c1 differs from c0 on 10% of rows (EqMask(0)),
    // c2 differs from c1 on 10% (different rows) and from c0 on 20% (previously
    // triggered EqMask(1) -> EqMask(0) crash!), and c3 is a copy of c2.
    let mut csv = String::from("a,b,c,d,label,flag\n");
    for i in 0..1000usize {
        let a = format!("v{:04}", i % 50);
        let b = if i % 10 == 0 {
            format!("x{:04}", i)
        } else {
            a.clone()
        };
        let c = if i % 10 == 5 {
            format!("y{:04}", i)
        } else {
            b.clone()
        };
        let d = c.clone();
        let label = format!("lbl_{}", i % 50);
        let flag = if i % 7 == 0 { "1" } else { "0" };
        csv.push_str(&format!("{a},{b},{c},{d},{label},{flag}\n"));
    }
    let bytes = csv.as_bytes();
    assert!(table_v2::probe(bytes));
    for level in [3u8, 6, 9] {
        let packed = table_v2::compress(bytes, level).expect("compress chained eqmask");
        let back = table_v2::decompress(&packed, bytes.len()).expect("decompress chained eqmask");
        assert_eq!(back, bytes, "mismatch at level {level}");
    }

    // Raw / NullableTyped source column referenced by EqMask must NOT double-advance state.
    let mut raw_eq = String::from("k,m,n,q\n");
    for i in 0..600usize {
        let k = format!("row_{i}_{}", (i * 17) % 97);
        let m = if i % 12 == 0 { "override".to_string() } else { k.clone() };
        let n = if i % 15 == 0 { String::new() } else { format!("{}.25", i * 3) };
        let q = if i % 11 == 0 { "99.99".to_string() } else { n.clone() };
        raw_eq.push_str(&format!("{k},{m},{n},{q}\n"));
    }
    let rbytes = raw_eq.as_bytes();
    assert!(table_v2::probe(rbytes));
    for level in [3u8, 6] {
        let packed = table_v2::compress(rbytes, level).expect("compress raw/nullable eqmask");
        let back = table_v2::decompress(&packed, rbytes.len()).expect("decompress raw/nullable eqmask");
        assert_eq!(back, rbytes, "raw/nullable mismatch at level {level}");
    }

    // Crafted stream with chained EqMask -> EqMask must be rejected cleanly at header decode.
    // Header: flags=0, sep=',', hdr_len=0, rows=16, ncols=3.
    let mut crafted = vec![0x00, b',', 0x00, 16, 3];
    // c0: COL_CONST(1), len=1, b'a'
    crafted.extend_from_slice(&[1, 1, b'a']);
    // Mask block of 16 zeros (all equal to src): len=17, mode=0 (raw), 16 zero bytes.
    let mut mask_block = vec![17, 0];
    mask_block.extend_from_slice(&[0u8; 16]);
    // c1: COL_EQ_MASK(4), src=0, mask=16 zeros, diff=COL_CONST(1) len=0
    crafted.push(4);
    crafted.push(0);
    crafted.extend_from_slice(&mask_block);
    crafted.extend_from_slice(&[1, 0]);
    // c2: COL_EQ_MASK(4), src=1 (chained onto c1!), mask=16 zeros, diff=COL_CONST(1) len=0
    crafted.push(4);
    crafted.push(1);
    crafted.extend_from_slice(&mask_block);
    crafted.extend_from_slice(&[1, 0]);
    let err = table_v2::decompress(&crafted, 256).unwrap_err();
    assert_eq!(err, "chained eq_mask/map reference rejected");
}

#[test]
fn records_copy_prev_from_raw_roundtrip() {
    // JSONL where two fields hold identical high-cardinality raw strings (CopyPrev -> Raw).
    // Previously emit_dec_col re-dispatched Raw and double-advanced Raw::pos ("truncated varint").
    let mut jsonl = String::new();
    for i in 0..200usize {
        let u = format!("u-{i:04}-{:06x}", (i.wrapping_mul(2654435761)) & 0xFF_FFFF);
        jsonl.push_str(&format!(
            "{{\"ts\":\"2025-01-24T21:00:{:02}Z\",\"a\":\"{u}\",\"b\":\"{u}\",\"c\":\"{u}\"}}\n",
            i % 60
        ));
    }
    let jb = jsonl.as_bytes();
    assert!(records::probe(jb));
    for level in [3u8, 9] {
        let p = records::compress(jb, level).expect("compress records copy_prev raw");
        let back = records::decompress(&p, jb.len()).expect("decompress records copy_prev raw");
        assert_eq!(back, jb, "mismatch at level {level}");
    }

    // Log lines where k=v repeats a raw timestamp-like token with non-uniform suffix.
    let mut logs = String::new();
    for i in 0..200usize {
        let tok = format!("tok_{i}_{}", (i * 131) % 997);
        logs.push_str(&format!(
            "2025-01-24T21:07:{:02}.{:03}Z id={tok} ref={tok} status=200\n",
            i % 60, (i * 37) % 1000
        ));
    }
    let lb = logs.as_bytes();
    assert!(records::probe(lb));
    for level in [3u8, 9] {
        let p = records::compress(lb, level).expect("compress logs copy_prev raw");
        let back = records::decompress(&p, lb.len()).expect("decompress logs copy_prev raw");
        assert_eq!(back, lb, "logs mismatch at level {level}");
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn f32_to_fp16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = b & 0x7F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn build_npy(ver: u8, descr: &str, payload: &[u8]) -> Vec<u8> {
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({},), }}", payload.len() / 4);
    let hdr_prefix = if ver == 1 { 10usize } else { 12usize };
    while (hdr_prefix + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = Vec::with_capacity(hdr_prefix + dict.len() + payload.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(ver);
    out.push(0);
    if ver == 1 {
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    } else {
        out.extend_from_slice(&(dict.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(dict.as_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn tensor_lossless_roundtrip_and_fuzz() {
    let mut rng = Rng(0x7E45_0220_2026_0001);
    let n = 16_384 + 3; // non-multiple of 8 exercises fp16 sm2 tail packing

    // BF16 ML-like weights + special IEEE bit patterns (-0.0, +Inf, -Inf, NaN payloads, subnormal).
    let mut bf16 = Vec::with_capacity(n * 2);
    for i in 0..n {
        let u: u16 = match i {
            0 => 0x8000, // -0.0
            1 => 0x7F80, // +Inf
            2 => 0xFF80, // -Inf
            3 => 0x7FC1, // quiet NaN payload
            4 => 0x7F81, // signaling NaN payload
            5 => 0x0001, // subnormal
            _ => {
                let r = rng.next_u64();
                let exp = 120u16 + ((r % 11) as u16); // concentrated neural-weight exponents
                let mant = ((r >> 16) & 0x7F) as u16;
                let sign = (((r >> 31) & 1) as u16) << 15;
                sign | (exp << 7) | mant
            }
        };
        bf16.extend_from_slice(&u.to_le_bytes());
    }
    assert!(tensor::probe(&bf16));
    let bp = tensor::compress(&bf16).expect("compress bf16");
    assert!(bp.len() * 100 < bf16.len() * 80, "bf16 ratio too weak: {}/{}", bp.len(), bf16.len());
    assert_eq!(tensor::decompress(&bp, bf16.len()).unwrap(), bf16);
    // Wired through numeric_vec FMT_TENSOR = 0x90.
    assert!(numeric_vec::probe(&bf16));
    let nbp = numeric_vec::compress(&bf16, 3).expect("numeric_vec bf16");
    assert_eq!(nbp[0], 0x90, "expected FMT_TENSOR=0x90");
    assert_eq!(numeric_vec::decompress(&nbp, bf16.len()).unwrap(), bf16);

    // FP16 weights with non-multiple-of-8 length (tail = 3 elems).
    let mut fp16 = Vec::with_capacity(n * 2);
    for i in 0..n {
        let u: u16 = match i {
            0 => 0x8000,
            1 => 0x7C00,
            2 => 0xFC00,
            3 => 0x7E05,
            4 => 0x7C01,
            5 => 0x0001,
            _ => {
                let r = rng.next_u64();
                let exp = 10u16 + ((r % 6) as u16);
                let mant = ((r >> 12) & 0x3FF) as u16;
                let sign = (((r >> 31) & 1) as u16) << 15;
                sign | (exp << 10) | mant
            }
        };
        fp16.extend_from_slice(&u.to_le_bytes());
    }
    assert!(tensor::probe(&fp16));
    let hp = tensor::compress(&fp16).expect("compress fp16");
    assert_eq!(tensor::decompress(&hp, fp16.len()).unwrap(), fp16);

    // FP32 and FP64 ML weights.
    let mut fp32 = Vec::with_capacity(16_384 * 4);
    for i in 0..16_384 {
        let u: u32 = match i {
            0 => 0x8000_0000,
            1 => 0x7F80_0000,
            2 => 0x7FC0_1234,
            3 => 0x0000_0001,
            _ => {
                let r = rng.next_u64();
                let exp = 121u32 + ((r % 9) as u32);
                let mant = ((r >> 10) & 0x7F_FFFF) as u32;
                let sign = (((r >> 40) & 1) as u32) << 31;
                sign | (exp << 23) | mant
            }
        };
        fp32.extend_from_slice(&u.to_le_bytes());
    }
    assert!(tensor::probe(&fp32));
    let f32p = tensor::compress(&fp32).expect("compress fp32");
    assert_eq!(tensor::decompress(&f32p, fp32.len()).unwrap(), fp32);

    let mut fp64 = Vec::with_capacity(8_192 * 8);
    for i in 0..8_192 {
        let u: u64 = match i {
            0 => 0x8000_0000_0000_0000,
            1 => 0x7FF0_0000_0000_0000,
            2 => 0x7FF8_0000_0000_BEEF,
            3 => 0x0000_0000_0000_0001,
            _ => {
                let r = rng.next_u64();
                let exp = 1018u64 + (r % 9);
                let mant = rng.next_u64() & ((1u64 << 52) - 1);
                let sign = (r & 1) << 63;
                sign | (exp << 52) | mant
            }
        };
        fp64.extend_from_slice(&u.to_le_bytes());
    }
    assert!(tensor::probe(&fp64));
    let f64p = tensor::compress(&fp64).expect("compress fp64");
    assert_eq!(tensor::decompress(&f64p, fp64.len()).unwrap(), fp64);

    // .safetensors container with __metadata__, mixed BF16 + F32 + U8, and alignment gap bytes.
    let gap = [0xAAu8, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
    let raw_u8: Vec<u8> = (0..1024).map(|i| (i % 7) as u8).collect();
    let s0 = 0usize;
    let e0 = bf16.len();
    let s1 = e0 + gap.len();
    let e1 = s1 + fp32.len();
    let s2 = e1;
    let e2 = s2 + raw_u8.len();
    let hdr_json = format!(
        r#"{{"__metadata__":{{"format":"pt","note":"hi"}},"w0":{{"dtype":"BF16","shape":[{}],"data_offsets":[{s0},{e0}]}},"w1":{{"dtype":"F32","shape":[16384],"data_offsets":[{s1},{e1}]}},"idx":{{"dtype":"U8","shape":[1024],"data_offsets":[{s2},{e2}]}}}}"#,
        n
    );
    let mut st = Vec::new();
    st.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    st.extend_from_slice(hdr_json.as_bytes());
    st.extend_from_slice(&bf16);
    st.extend_from_slice(&gap);
    st.extend_from_slice(&fp32);
    st.extend_from_slice(&raw_u8);
    assert!(tensor::probe(&st));
    let stp = tensor::compress(&st).expect("compress safetensors");
    assert_eq!(tensor::decompress(&stp, st.len()).unwrap(), st);

    // Reject overlapping safetensors offsets cleanly.
    let bad_hdr = r#"{"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[4,12]}}"#;
    let mut bad_st = Vec::new();
    bad_st.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
    bad_st.extend_from_slice(bad_hdr.as_bytes());
    bad_st.extend_from_slice(&[0u8; 32]);
    assert!(!tensor::probe(&bad_st));
    assert!(tensor::compress(&bad_st).is_none());

    // .npy v1 and v2 roundtrips.
    for ver in [1u8, 2u8] {
        let npy = build_npy(ver, "<f4", &fp32);
        assert!(tensor::probe(&npy));
        let npyp = tensor::compress(&npy).expect("compress npy");
        assert_eq!(tensor::decompress(&npyp, npy.len()).unwrap(), npy);
    }
    // Sanity helper coverage for f32->bf16/fp16 conversions.
    assert_eq!(f32_to_bf16(1.0), 0x3F80);
    assert_eq!(f32_to_fp16_bits(1.0), 0x3C00);

    // Random bytes and smooth low-entropy integers must NOT trigger raw tensor probe.
    let random: Vec<u8> = (0..65_536).map(|_| (rng.next_u64() >> 24) as u8).collect();
    assert!(!tensor::probe(&random));
    assert!(tensor::compress(&random).is_none());
    let smooth_u16: Vec<u8> = (0..32_768u32)
        .flat_map(|i| ((i % 256) as u16).to_le_bytes())
        .collect();
    assert!(!tensor::probe(&smooth_u16));

    // FP32 widened-FP16-like tensor exercises PLANE_PACK_PAL (1-bit p0, 2-bit p1) AND PLANE_HUFF8 (p3).
    let mut f32_pal = Vec::with_capacity(65_536 * 4);
    for _ in 0..65_536usize {
        let r = rng.next_u64();
        let sign = ((r & 1) as u32) << 31;
        let exp = 119u32 + ((r >> 1) % 9) as u32;
        let mant_top = (((r >> 8) & 3) as u32) << 21; // 4-value p1 plane after rotl(1)
        let mant_hi = (((r >> 16) & 0xFF) as u32) << 13;
        f32_pal.extend_from_slice(&(sign | (exp << 23) | mant_top | mant_hi).to_le_bytes());
    }
    assert!(tensor::probe(&f32_pal));
    let pp = tensor::compress(&f32_pal).expect("compress f32_pal");
    assert_eq!(tensor::decompress(&pp, f32_pal.len()).unwrap(), f32_pal);
    // Mutation fuzz over PACK_PAL + HUFF8 stream (1,000 cases).
    for _ in 0..1000 {
        let mut bad = pp.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = tensor::decompress(&bad, f32_pal.len());
    }
    // Crafted invalid PACK_PAL (k=3 with idx==3) and invalid HUFF8 (bad Kraft sum) must return Err.
    let mut bad_pal = b"PTN\x01\x01".to_vec(); // BF16
    bad_pal.extend_from_slice(&[5, 6, 2, 3, 0, 1, 2, 0xFF]); // PLANE_PACK_PAL, len=6, bits=2, k=3, pal=[0,1,2], byte=0xFF (idx=3 OOB!)
    assert!(tensor::decompress(&bad_pal, 8).is_err());
    let mut bad_huff = b"PTN\x01\x01".to_vec();
    bad_huff.extend_from_slice(&[4, 5, 1, 0, 1, 1, 1]); // PLANE_HUFF8, invalid Kraft sum
    assert!(tensor::decompress(&bad_huff, 2048).is_err());

    // Truncation + 1,000-case mutation fuzz (zero panics!).
    for cut in 0..hp.len().min(120) {
        assert!(tensor::decompress(&hp[..cut], fp16.len()).is_err());
    }
    for _ in 0..1000 {
        let mut bad = stp.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = tensor::decompress(&bad, st.len());
    }
}

#[test]
fn query_compressed_domain_exactness_and_skip() {
    use prism_lzx::v7::compress as v7_compress;
    use prism_lzx::v7::query::{
        aggregate_table, count_table_where, filter_table_rows, project_table_columns,
        query_numeric_f64, query_numeric_i32, AggOp, AggResult, Predicate,
    };

    // Build a CSV exercising Const, TypedArith, Typed, NullableTyped, Dict, Binary01, EqMask, Map, Raw, Copy, Prefix.
    let mut csv = String::from("site,ts,date_copy,id,temp,flag,opt,note,id_eq,region,raw_id\n");
    let sites = ["ALPHA", "BETA", "GAMMA", "DELTA"];
    let regions = ["NORTH", "SOUTH", "EAST", "WEST"];
    let n_rows = 600usize;
    for i in 0..n_rows {
        let sidx = i % 4;
        let site = sites[sidx];
        let region = if i % 25 == 0 { "OVR" } else { regions[sidx] };
        let day = 1 + (i / 60);
        let mm = i % 60;
        let ts = format!("2025-02-{day:02}T12:{mm:02}:00");
        let date_copy = &ts[..10];
        let id = 1000 + i as i64;
        let temp = (i % 50) as f64 * 0.25 - 2.0;
        let flag = if i % 6 == 0 { 1 } else { 0 };
        let opt = if i % 10 == 0 { String::new() } else { format!("{}", (i * 3) % 100) };
        let note = "FIXED";
        let id_eq = if i % 20 == 0 { id + 9000 } else { id };
        let raw_id = format!("rid_{i}_{:04x}", (i.wrapping_mul(2654435761)) & 0xFFFF);
        csv.push_str(&format!(
            "{site},{ts},{date_copy},{id},{temp:.2},{flag},{opt},{note},{id_eq},{region},{raw_id}\n"
        ));
    }
    let bytes = csv.as_bytes();
    let frame = v7_compress(bytes, 3);

    let raw_rows: Vec<Vec<&str>> = csv
        .lines()
        .skip(1)
        .map(|l| l.split(',').collect())
        .collect();
    assert_eq!(raw_rows.len(), n_rows);

    // 1) Projection across mixed column types (Const, Prefix, EqMask, Map, Raw).
    let proj_cols = [0usize, 2, 7, 8, 9, 10];
    let proj = project_table_columns(&frame, &proj_cols).expect("project cols");
    assert_eq!(proj.len(), n_rows);
    for (r, row) in proj.iter().enumerate() {
        for (k, &ci) in proj_cols.iter().enumerate() {
            assert_eq!(row[k].as_slice(), raw_rows[r][ci].as_bytes(), "proj mismatch r={r} ci={ci}");
        }
    }

    // 2) Out-of-range column must error cleanly.
    assert!(project_table_columns(&frame, &[99]).is_err());

    // 3) Count & filter on Dict, Binary01, Typed, EqMask, Map.
    let p_site = Predicate::EqBytes { col: 0, value: b"BETA".to_vec() };
    let exp_beta = raw_rows.iter().filter(|r| r[0] == "BETA").count();
    assert_eq!(count_table_where(&frame, &p_site).unwrap(), exp_beta);
    let filt = filter_table_rows(&frame, &p_site, &[3, 9]).unwrap();
    let exp_filt: Vec<Vec<Vec<u8>>> = raw_rows
        .iter()
        .filter(|r| r[0] == "BETA")
        .map(|r| vec![r[3].as_bytes().to_vec(), r[9].as_bytes().to_vec()])
        .collect();
    assert_eq!(filt, exp_filt);

    assert_eq!(
        count_table_where(&frame, &Predicate::EqI64 { col: 5, value: 1 }).unwrap(),
        raw_rows.iter().filter(|r| r[5] == "1").count()
    );
    assert_eq!(
        count_table_where(&frame, &Predicate::GeI64 { col: 3, value: 1400 }).unwrap(),
        raw_rows.iter().filter(|r| r[3].parse::<i64>().unwrap() >= 1400).count()
    );
    assert_eq!(
        count_table_where(&frame, &Predicate::LeF64 { col: 4, value: 1.5 }).unwrap(),
        raw_rows.iter().filter(|r| r[4].parse::<f64>().unwrap() <= 1.5).count()
    );

    // 4) O(1) TypedArith shortcuts (col 3: id = 1000..1599).
    let exp_sum_id: i128 = raw_rows.iter().map(|r| r[3].parse::<i128>().unwrap()).sum();
    assert_eq!(
        aggregate_table(&frame, &Predicate::All, 3, AggOp::SumI64).unwrap(),
        AggResult::I64(Some(exp_sum_id))
    );
    assert_eq!(
        aggregate_table(&frame, &Predicate::All, 3, AggOp::MinI64).unwrap(),
        AggResult::I64(Some(1000))
    );
    assert_eq!(
        aggregate_table(&frame, &Predicate::All, 3, AggOp::MaxI64).unwrap(),
        AggResult::I64(Some(1599))
    );

    // 5) Filtered NullableTyped sum/min/max (col 6: opt).
    let exp_opt_vals: Vec<i128> = raw_rows
        .iter()
        .filter(|r| r[0] == "GAMMA")
        .filter_map(|r| r[6].parse::<i128>().ok())
        .collect();
    assert_eq!(
        aggregate_table(&frame, &Predicate::EqBytes { col: 0, value: b"GAMMA".to_vec() }, 6, AggOp::SumI64).unwrap(),
        AggResult::I64(Some(exp_opt_vals.iter().sum()))
    );
    assert_eq!(
        aggregate_table(&frame, &Predicate::EqBytes { col: 0, value: b"GAMMA".to_vec() }, 6, AggOp::MinI64).unwrap(),
        AggResult::I64(exp_opt_vals.iter().copied().min())
    );
    assert_eq!(
        aggregate_table(&frame, &Predicate::EqBytes { col: 0, value: b"GAMMA".to_vec() }, 6, AggOp::MaxI64).unwrap(),
        AggResult::I64(exp_opt_vals.iter().copied().max())
    );

    // 6) Float aggregation on Typed decimal col 4.
    let exp_sum_t: f64 = raw_rows.iter().map(|r| r[4].parse::<f64>().unwrap()).sum();
    match aggregate_table(&frame, &Predicate::All, 4, AggOp::SumF64).unwrap() {
        AggResult::F64(Some(got)) => assert!((got - exp_sum_t).abs() < 1e-6, "sumf64 {got} vs {exp_sum_t}"),
        other => panic!("unexpected {other:?}"),
    }

    // 7) Crafted chained EqMask -> EqMask must be rejected cleanly by selective skip too!
    let mut crafted = vec![0x00, b',', 0x00, 16, 3];
    crafted.extend_from_slice(&[1, 1, b'a']);
    let mut mask_block = vec![17, 0];
    mask_block.extend_from_slice(&[0u8; 16]);
    crafted.push(4);
    crafted.push(0);
    crafted.extend_from_slice(&mask_block);
    crafted.extend_from_slice(&[1, 0]);
    crafted.push(4);
    crafted.push(1);
    crafted.extend_from_slice(&mask_block);
    crafted.extend_from_slice(&[1, 0]);
    let err = match table_v2::decode_table_selective(&crafted, 256, &[2]) {
        Err(e) => e,
        Ok(_) => panic!("expected chained eq_mask/map rejection"),
    };
    assert_eq!(err, "chained eq_mask/map reference rejected");

    // 8) Streaming NumericVec queries (f64 ALP & i32 delta).
    let mut f64_data = Vec::with_capacity(12_000 * 8);
    let mut f64_vals = Vec::with_capacity(12_000);
    for i in 0..12_000usize {
        let v = ((1000 + (i % 500) * 3) as f64) / 100.0;
        f64_vals.push(v);
        f64_data.extend_from_slice(&v.to_le_bytes());
    }
    let f64_frame = v7_compress(&f64_data, 3);
    let ns = query_numeric_f64(&f64_frame, Some(15.0), Some(20.0)).expect("query_numeric_f64");
    let exp_f: Vec<f64> = f64_vals.iter().copied().filter(|&x| (15.0..=20.0).contains(&x)).collect();
    assert_eq!(ns.count, 12_000);
    assert_eq!(ns.matching, exp_f.len());
    assert!((ns.sum - exp_f.iter().sum::<f64>()).abs() < 1e-6);
    assert_eq!(ns.min, exp_f.iter().copied().reduce(f64::min));
    assert_eq!(ns.max, exp_f.iter().copied().reduce(f64::max));

    let mut i32_data = Vec::with_capacity(20_000 * 4);
    let mut i32_vals = Vec::with_capacity(20_000);
    for i in 0..20_000i32 {
        let v = 1_700_000_000i32.wrapping_add(i * 60);
        i32_vals.push(v);
        i32_data.extend_from_slice(&v.to_le_bytes());
    }
    let i32_frame = v7_compress(&i32_data, 3);
    let isum = query_numeric_i32(&i32_frame, Some(1_700_300_000), Some(1_700_900_000)).expect("query_numeric_i32");
    let exp_i: Vec<i32> = i32_vals.iter().copied().filter(|&x| (1_700_300_000..=1_700_900_000).contains(&x)).collect();
    assert_eq!(isum.count, 20_000);
    assert_eq!(isum.matching, exp_i.len());
    let exp_isum: f64 = exp_i.iter().map(|&x| x as f64).sum();
    assert!((isum.sum - exp_isum).abs() < 1.0);
}

#[test]
fn tensor_zero_strip_prefix_and_streaming() {
    let mut rng = Rng(0x2E10_571F_0010_A001);

    // 1) Sparse-zero FP32 and FP64 with non-multiple-of-8 lengths and special bit patterns.
    let mut fp32 = Vec::with_capacity(4_101 * 4);
    for i in 0..4_101usize {
        let u: u32 = match i {
            1 => (-0.0f32).to_bits(),
            2 => f32::INFINITY.to_bits(),
            3 => f32::NEG_INFINITY.to_bits(),
            4 => 0x7fc0_1234, // NaN payload
            5 => 1,           // subnormal
            _ if i % 4 == 0 => 0,
            _ => 0x3f80_0000 | ((rng.next_u64() as u32) & 0x007f_ffff),
        };
        fp32.extend_from_slice(&u.to_le_bytes());
    }
    let fp32_p = tensor::compress(&fp32).expect("compress sparse fp32");
    assert_eq!(fp32_p[4], 3, "expected FMT_FP32");
    assert_eq!(fp32_p[5], 0x80, "expected CHUNK_ZERO_STRIP prefix on sparse fp32");
    assert_eq!(tensor::decompress(&fp32_p, fp32.len()).unwrap(), fp32);

    let mut fp64 = Vec::with_capacity(4_103 * 8);
    for i in 0..4_103usize {
        let u: u64 = match i {
            1 => (-0.0f64).to_bits(),
            2 => f64::INFINITY.to_bits(),
            3 => f64::NEG_INFINITY.to_bits(),
            4 => 0x7ff8_0000_0000_5678, // NaN payload
            5 => 1,                     // subnormal
            _ if i % 5 == 0 => 0,
            _ => 0x3ff0_0000_0000_0000 | (rng.next_u64() & 0x000f_ffff_ffff_ffff),
        };
        fp64.extend_from_slice(&u.to_le_bytes());
    }
    let fp64_p = tensor::compress(&fp64).expect("compress sparse fp64");
    assert_eq!(fp64_p[5], 0x80, "expected CHUNK_ZERO_STRIP prefix on sparse fp64");
    assert_eq!(tensor::decompress(&fp64_p, fp64.len()).unwrap(), fp64);

    // Explicit .npy <f8 guarantees DType::Fp64 path hits CHUNK_ZERO_STRIP (0x80) directly.
    let mut npy = Vec::from(&b"\x93NUMPY\x01\x00"[..]);
    let mut hdr = b"{'descr': '<f8', 'fortran_order': False, 'shape': (4103,), }".to_vec();
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(b' ');
    }
    hdr.push(b'\n');
    npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    npy.extend_from_slice(&hdr);
    npy.extend_from_slice(&fp64);
    let npy_p = tensor::compress(&npy).expect("compress sparse npy fp64");
    assert_eq!(npy_p[4], 11, "expected FMT_NPY");
    assert_eq!(npy_p[5], 4, "expected FMT_FP64 inside npy");
    assert!(npy_p.contains(&0x80) && npy_p.len() < npy.len() - (fp64.len() / 8), "expected FP64 zero-strip savings");
    assert_eq!(tensor::decompress(&npy_p, npy.len()).unwrap(), npy);

    // 2) Crafted nonzero padding bit in zero-strip mask must be rejected (n=1029 -> rem=5).
    let n_pad = 1_029usize;
    let mlen = n_pad.div_ceil(8);
    let mut bad_zmask = vec![0u8; mlen];
    bad_zmask[mlen - 1] = 0x80; // illegal high padding bit (bits 5..7 must be 0)
    let mut bad_frame = Vec::from(&b"PTN\x01"[..]);
    bad_frame.push(3); // FMT_FP32
    bad_frame.push(0x80); // CHUNK_ZERO_STRIP
    bad_frame.push(0); // PLANE_RAW for zmask (no length prefix; caller knows mlen)
    bad_frame.extend_from_slice(&bad_zmask);
    assert_eq!(
        tensor::decompress(&bad_frame, n_pad * 4).unwrap_err(),
        "nonzero padding bits in zero mask"
    );

    // 3) Truncation + 500-case mutation fuzz across zero-stripped FP32/FP64.
    for cut in 0..fp64_p.len().min(120) {
        assert!(tensor::decompress(&fp64_p[..cut], fp64.len()).is_err());
    }
    for _ in 0..250 {
        let mut bad = fp32_p.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = tensor::decompress(&bad, fp32.len());
        let mut bad64 = fp64_p.clone();
        let idx64 = rng.usize(bad64.len());
        bad64[idx64] ^= (1 + rng.usize(255)) as u8;
        let _ = tensor::decompress(&bad64, fp64.len());
    }

    // 4) compress_with_prefix places the caller tag byte directly at index 0.
    let prefixed = tensor::compress_with_prefix(&fp64, 0x90).expect("compress_with_prefix");
    assert_eq!(prefixed[0], 0x90);
    assert_eq!(&prefixed[1..], fp64_p.as_slice());
    assert_eq!(tensor::decompress(&prefixed[1..], fp64.len()).unwrap(), fp64);

    // 5) compress_stream / decompress_stream match compress byte-for-byte on raw, .npy, .safetensors.
    let mut st_hdr = format!(
        "{{\"w\":{{\"dtype\":\"F32\",\"shape\":[4101],\"data_offsets\":[0,{}]}}}}" ,
        fp32.len()
    )
    .into_bytes();
    while st_hdr.len() % 8 != 0 {
        st_hdr.push(b' ');
    }
    let mut st = Vec::with_capacity(8 + st_hdr.len() + fp32.len());
    st.extend_from_slice(&(st_hdr.len() as u64).to_le_bytes());
    st.extend_from_slice(&st_hdr);
    st.extend_from_slice(&fp32);

    for raw in [&fp64, &npy, &st] {
        let inmem = tensor::compress(raw).expect("tensor::compress");
        let mut streamed = Vec::new();
        assert!(tensor::compress_stream(raw, &mut streamed).unwrap());
        assert_eq!(streamed, inmem);
        let mut back = Vec::new();
        tensor::decompress_stream(&streamed, raw.len(), &mut back).unwrap();
        assert_eq!(&back, raw);
    }
}

#[test]
fn records_nullable_split_i64min_and_adversarial() {
    let mut rng = Rng(0x11A0_2038_BEEF_0001);

    // 1) >50% nulls, late null, i64::MIN/MAX, 5-8 digit ints, variable decimal scale, sub-second timestamps, date.
    let mut jsonl = String::new();
    for i in 0..500usize {
        let big = if i % 5 < 3 { "null".to_string() } else { format!("{}", i64::MIN.wrapping_add(i as i64 * 17)) };
        let id = 10_000 + i * 137;
        let dec = if i % 4 == 0 {
            "null".to_string()
        } else if i % 3 == 0 {
            format!("{}.123", i as i64 - 200)
        } else {
            format!("{}.123{}", i as i64 - 200, (i % 9) + 1)
        };
        let frac = if i % 100 == 0 { "1".to_string() } else { format!("{}", 1000 + (i % 999)) };
        let year = 2038 + (i / 100);
        let late = if i == 499 { "null" } else { "true" };
        jsonl.push_str(&format!(
            "{{\"id\":{id},\"big\":{big},\"dec\":{dec},\"ts\":\"{year}-05-05 12:34:56.{frac}\",\"d\":\"{year}-12-25\",\"ok\":{late}}}\n"
        ));
    }
    let jb = jsonl.as_bytes();
    let jp = records::compress(jb, 3).expect("compress nullable+split jsonl");
    assert!(jp.len() * 10 < jb.len(), "expected >10x shrink, got {} / {}", jp.len(), jb.len());
    assert_eq!(records::decompress(&jp, jb.len()).unwrap(), jb);

    // CRLF, no trailing newline, and trailing empty line (`\n\n`).
    let crlf_str = jsonl.replace('\n', "\r\n");
    let cb = crlf_str.as_bytes();
    let cp = records::compress(cb, 3).expect("compress crlf jsonl");
    assert_eq!(records::decompress(&cp, cb.len()).unwrap(), cb);

    let no_nl = &jb[..jb.len() - 1];
    let np = records::compress(no_nl, 3).expect("compress no_nl jsonl");
    assert_eq!(records::decompress(&np, no_nl.len()).unwrap(), no_nl);

    let mut dbl_nl = jb.to_vec();
    dbl_nl.push(b'\n');
    let dp = records::compress(&dbl_nl, 3).expect("compress trailing empty line");
    assert_eq!(records::decompress(&dp, dbl_nl.len()).unwrap(), dbl_nl);

    // 2) Crafted nested/invalid COL_NULLABLE (9) and COL_SPLIT (10) headers must fail cleanly.
    // Header: mode=1, flags=2, total_lines=16, nschemas=1, schema_ids=block(len=2: CONST,1), verb_len=0, ncols=1, rows=16, tpl=[0,0].
    let base = vec![1u8, 2, 16, 1, 2, 1, 1, 0, 1, 16, 2, 0, 0];
    let mut nested_null = base.clone();
    nested_null.extend_from_slice(&[9, 0, 2, 1, 1, 9, 0, 2, 1, 1, 1, 0]);
    assert_eq!(records::decompress(&nested_null, 256).unwrap_err(), "nested nullable rejected");

    let mut nested_split = base.clone();
    nested_split.extend_from_slice(&[10, 2, 10, 2, 1, 0, 1, 0, 1, 0]);
    assert_eq!(records::decompress(&nested_split, 256).unwrap_err(), "nested split rejected");

    let mut bad_nparts = base.clone();
    bad_nparts.extend_from_slice(&[10, 1, 1, 0]);
    assert_eq!(records::decompress(&bad_nparts, 256).unwrap_err(), "invalid split nparts");

    let mut bad_mask = base.clone();
    bad_mask.extend_from_slice(&[9, 0, 2, 1, 2, 1, 0]);
    assert_eq!(records::decompress(&bad_mask, 256).unwrap_err(), "invalid null mask byte");

    let mut copy_in_null = base;
    copy_in_null.extend_from_slice(&[9, 0, 2, 1, 1, 7, 0]);
    assert_eq!(records::decompress(&copy_in_null, 256).unwrap_err(), "invalid copy src");

    // 3) Truncation + 500-case mutation fuzz on compressed nullable+split frame.
    for cut in 0..jp.len().min(120) {
        assert!(records::decompress(&jp[..cut], jb.len()).is_err());
    }
    for _ in 0..500 {
        let mut bad = jp.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = records::decompress(&bad, jb.len());
    }

    let mut bad_sqlite = Vec::from(&b"SQLite format 3\0"[..]);
    bad_sqlite.resize(4096, 0);
    assert!(!numeric_vec::probe(&bad_sqlite));
    assert!(numeric_vec::compress(&bad_sqlite, 3).is_none());

    // 4) FP16 8-elem u24 pack/unpack tail edge cases (rem = 1..7 + multi-chunk boundary) + FP32 4-wide exactness.
    for n in [1_025usize, 1_027, 1_031, 262_147] {
        let mut fp16 = Vec::with_capacity(n * 2);
        for i in 0..n {
            let exp = ((14 + (i % 3)) as u16) << 10;
            let sign = ((i & 1) as u16) << 15;
            let mant = (rng.next_u64() as u16) & 0x03FF;
            fp16.extend_from_slice(&(sign | exp | mant).to_le_bytes());
        }
        let mut npy = Vec::from(&b"\x93NUMPY\x01\x00"[..]);
        let mut hdr = format!("{{'descr': '<f2', 'fortran_order': False, 'shape': ({n},), }}").into_bytes();
        while (10 + hdr.len() + 1) % 64 != 0 {
            hdr.push(b' ');
        }
        hdr.push(b'\n');
        npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        npy.extend_from_slice(&hdr);
        npy.extend_from_slice(&fp16);
        let packed = tensor::compress(&npy).expect("compress fp16 npy");
        assert_eq!(tensor::decompress(&packed, npy.len()).unwrap(), npy);
        let mut back = Vec::new();
        tensor::decompress_stream(&packed, npy.len(), &mut back).unwrap();
        assert_eq!(back, npy);
    }
}

#[test]
fn fits_be_and_container_exclusions() {
    let mut rng = Rng(0xF175_BE00_2026_0012);

    // 1) Container magics must be excluded from numeric_vec probe & compress.
    for magic in [
        &b"SQLite format 3\0"[..],
        &b"II*\0"[..],
        &b"MM\0*"[..],
        &b"\x89HDF\r\n\x1a\n"[..],
    ] {
        let mut buf = magic.to_vec();
        buf.resize(4096, 0);
        assert!(!numeric_vec::probe(&buf));
        assert!(numeric_vec::compress(&buf, 3).is_none());
    }
    let mut parq = Vec::from(&b"PAR1"[..]);
    parq.resize(4092, 0);
    parq.extend_from_slice(b"PAR1");
    assert!(!numeric_vec::probe(&parq));
    assert!(numeric_vec::compress(&parq, 3).is_none());

    // 2) Build synthetic FITS: NAXIS=0 primary + BINTABLE (E=4, D=8, J=4) big-endian spans.
    let push_card = |hdr: &mut Vec<u8>, s: &str| {
        let mut card = [b' '; 80];
        let b = s.as_bytes();
        card[..b.len()].copy_from_slice(b);
        hdr.extend_from_slice(&card);
    };
    let mut fits = Vec::new();
    let mut h0 = Vec::new();
    push_card(&mut h0, "SIMPLE  =                    T");
    push_card(&mut h0, "BITPIX  =                    8");
    push_card(&mut h0, "NAXIS   =                    0");
    push_card(&mut h0, "EXTEND  =                    T");
    push_card(&mut h0, "END");
    h0.resize(2880, b' ');
    fits.extend_from_slice(&h0);

    let mut h1 = Vec::new();
    push_card(&mut h1, "XTENSION= 'BINTABLE'");
    push_card(&mut h1, "BITPIX  =                    8");
    push_card(&mut h1, "NAXIS   =                    2");
    push_card(&mut h1, "NAXIS1  =                 4096");
    push_card(&mut h1, "NAXIS2  =                    1");
    push_card(&mut h1, "PCOUNT  =                    0");
    push_card(&mut h1, "GCOUNT  =                    1");
    push_card(&mut h1, "TFIELDS =                    3");
    push_card(&mut h1, "TFORM1  = '256E'");
    push_card(&mut h1, "TFORM2  = '256D'");
    push_card(&mut h1, "TFORM3  = '256J'");
    push_card(&mut h1, "END");
    h1.resize(2880, b' ');
    fits.extend_from_slice(&h1);

    let mut body = Vec::with_capacity(4096);
    for i in 0..256usize {
        body.extend_from_slice(&(1.0f32 + i as f32 * 0.01).to_be_bytes());
    }
    for i in 0..256usize {
        body.extend_from_slice(&(100.0f64 + i as f64 * 0.1).to_be_bytes());
    }
    for i in 0..256i32 {
        body.extend_from_slice(&(1_000_000 + i * 3).to_be_bytes());
    }
    body.resize(5760, 0);
    fits.extend_from_slice(&body);

    assert!(numeric_vec::probe(&fits));
    let p3 = numeric_vec::compress(&fits, 3).expect("compress fits_be L3");
    assert_eq!(p3[0], 0x8C, "expected FMT_FITS_BE");
    assert_eq!(numeric_vec::decompress(&p3, fits.len()).unwrap(), fits);
    let p9 = numeric_vec::compress(&fits, 9).expect("compress fits_be L9");
    assert_eq!(numeric_vec::decompress(&p9, fits.len()).unwrap(), fits);

    // 3) Adversarial FMT_FITS_BE headers + 300-case mutation fuzz.
    assert!(numeric_vec::decompress(&[0x8C, 0], 5760).is_err()); // 0 spans
    assert!(numeric_vec::decompress(&[0x8C, 1, 0, 16, 3], 5760).is_err()); // invalid width 3
    assert!(numeric_vec::decompress(&[0x8C, 2, 0, 16, 4, 8, 24, 4], 5760).is_err()); // overlapping spans
    for cut in 0..p3.len().min(80) {
        assert!(numeric_vec::decompress(&p3[..cut], fits.len()).is_err());
    }
    for _ in 0..300 {
        let mut bad = p3.clone();
        let idx = rng.usize(bad.len());
        bad[idx] ^= (1 + rng.usize(255)) as u8;
        let _ = numeric_vec::decompress(&bad, fits.len());
    }
}
