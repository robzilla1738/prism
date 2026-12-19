#![forbid(unsafe_code)]

use std::panic::{catch_unwind, AssertUnwindSafe};

use prism_lift::{encode_lifted_frame, lift_structured, looks_liftable, LiftedStreams};
use prism_vm::execute_cluster_frame;
use prism_vm::stitch::stitch_mask_decode;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn usize(&mut self, max_excl: usize) -> usize {
        if max_excl == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_excl
        }
    }

    fn u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn verify_roundtrip(name: &str, input: &[u8], must_lift: bool) {
    let lifted_opt = lift_structured(input);
    if must_lift {
        assert!(lifted_opt.is_some(), "{name}: expected lift_structured to succeed");
    }
    if let Some(lifted) = lifted_opt {
        let unlifted = stitch_mask_decode(
            &lifted.skeleton,
            &lifted.tags,
            &lifted.int_deltas,
            &lifted.float_scales,
            &lifted.float_deltas,
            &lifted.dict_ids,
            &lifted.dict_blob,
            input.len(),
        )
        .unwrap_or_else(|e| panic!("{name}: stitch_mask_decode failed: {e:?}"));
        assert_eq!(unlifted, input, "{name}: direct lift/unlift mismatch");

        let frame = encode_lifted_frame(input, 32)
            .unwrap_or_else(|| panic!("{name}: encode_lifted_frame returned None"));
        let decoded = execute_cluster_frame(&frame)
            .unwrap_or_else(|e| panic!("{name}: execute_cluster_frame failed: {e:?}"));
        assert_eq!(decoded, input, "{name}: frame encode/decode mismatch");
    }
}

fn sample_json() -> Vec<u8> {
    let mut s = String::from("{\"records\":[\n");
    for i in 0..200 {
        let sep = if i + 1 == 200 { "" } else { "," };
        s.push_str(&format!(
            "  {{\"id\":{},\"price\":{:.2},\"ratio\":{:.6},\"region\":\"us-west-2\",\"status\":\"APPROVED\",\"note\":\"esc \\\"q\\\" \\\\ \\n ok\",\"badge\":\"007\",\"neg_zero\":-0.00,\"tiny\":0.000000001,\"utf\":\"caf\\u00e9\"}}{sep}\n",
            10_000 + i * 3,
            19.95 + (i % 17) as f64 * 1.25,
            -0.123456 + (i as f64) * 0.000111
        ));
    }
    s.push_str("]}\n");
    s.into_bytes()
}

fn sample_jsonl() -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..300 {
        let line = format!(
            "{{\"ts\":{},\"seq\":{},\"lat\":{:.6},\"lon\":{:.6},\"ok\":{},\"env\":\"prod-alpha\",\"service\":\"ingest-worker\",\"label\":\"café-日本語\"}}\n",
            1_766_061_000 + i * 10,
            i,
            33.518589 + (i as f64) * 0.000012,
            -86.810356 - (i as f64) * 0.000009,
            if i % 2 == 0 { "true" } else { "false" }
        );
        out.extend_from_slice(line.as_bytes());
    }
    out
}

fn sample_csv() -> Vec<u8> {
    let mut s = String::from("id,code,region,state,amount,delta,note\r\n");
    for i in 0..250 {
        let region = match i % 4 {
            0 => "us-east-1",
            1 => "us-west-2",
            2 => "eu-central-1",
            _ => "ap-south-1",
        };
        let state = if i % 3 == 0 { "PENDING" } else { "SETTLED" };
        let amount = 100.0 + (i as f64) * 0.37;
        let delta = -5.5 + (i % 11) as f64 * 1.1;
        s.push_str(&format!(
            "{i},\"SKU-{:04}\",{region},{state},{amount:.2},{delta:.3},\"quoted \"\"field\"\" ok\"\r\n",
            i % 5
        ));
    }
    s.into_bytes()
}

fn sample_xml_svg() -> Vec<u8> {
    let mut s = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"800\" height=\"600\">\n",
    );
    for i in 0..180 {
        s.push_str(&format!(
            "  <rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#336699\" stroke=\"none\" opacity=\"{:.2}\" data-tag=\"beam-column\"/>\n",
            i * 4,
            (i * 3) % 500,
            24 + (i % 5) * 4,
            18 + (i % 7) * 3,
            0.25 + (i % 10) as f64 * 0.05
        ));
    }
    s.push_str("</svg>");
    s.into_bytes()
}

fn sample_obj() -> Vec<u8> {
    let mut s = String::from("# Synthetic bracket mesh\no Bracket\n");
    for i in 0..200 {
        let x = (i as f64) * 0.0125;
        let y = ((i * 3) as f64) * 0.0050;
        let z = -12.4000 + (i as f64) * 0.0025;
        s.push_str(&format!("v {x:.4} {y:.4} {z:.4}\n"));
        s.push_str(&format!("vn {:.5} {:.5} {:.5}\n", 0.0, 1.0, -0.001 * (i % 5) as f64));
    }
    for i in 1..=100 {
        s.push_str(&format!("f {i}/{i}/{i} {} {} \n", i + 1, i + 2));
    }
    s.into_bytes()
}

fn sample_step() -> Vec<u8> {
    let mut s = String::from("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n");
    for i in 0..180 {
        s.push_str(&format!(
            "#{}=CARTESIAN_POINT('origin',({:.4},{:.4},{:.4}));\n",
            i + 10,
            10.0 + (i as f64) * 0.25,
            -4.5 + (i as f64) * 0.125,
            100.0 - (i as f64) * 0.5
        ));
    }
    s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    s.into_bytes()
}

#[test]
fn roundtrip_structured_formats() {
    verify_roundtrip("json", &sample_json(), true);
    verify_roundtrip("jsonl", &sample_jsonl(), true);
    verify_roundtrip("csv", &sample_csv(), true);
    verify_roundtrip("xml_svg", &sample_xml_svg(), true);
    verify_roundtrip("obj", &sample_obj(), true);
    verify_roundtrip("step", &sample_step(), true);
}

#[test]
fn edge_cases_empty_tiny_and_thresholds() {
    assert!(!looks_liftable(&[]));
    assert!(lift_structured(&[]).is_none());
    assert!(encode_lifted_frame(&[], 16).is_none());

    for b in 0u8..=255 {
        let one = [b];
        assert!(!looks_liftable(&one));
        assert!(lift_structured(&one).is_none());
        assert!(encode_lifted_frame(&one, 8).is_none());
    }

    let almost = vec![b'1'; 127];
    assert!(!looks_liftable(&almost));
    assert!(lift_structured(&almost).is_none());

    let exact_128: Vec<u8> = b"10,20,30,40,50,60,70,80,".iter().copied().cycle().take(128).collect();
    verify_roundtrip("exact_128", &exact_128, false);
}

#[test]
fn edge_cases_numbers_line_endings_unicode_and_trailing_newlines() {
    let tricky_numbers = [
        "0", "-0", "00", "007", "-007", "0.0", "-0.0", "-0.00", "0.000000000",
        "01.2", "-01.2", "1.", ".5", "1.2.3", "1e5", "1e-5", "+42",
        "9223372036854775807", "-9223372036854775808", "9223372036854775808",
        "123456789012345678901234567890", "1.234567890", "1.2345678901",
        "9223372036854775.807", "9223372036854775.808", "1.2000", "12",
    ];
    // High-density multibyte UTF-8 in first 4 KiB correctly falls below looks_liftable's 90% ASCII bar.
    let mut heavy_utf8 = Vec::new();
    for round in 0..40 {
        for (i, n) in tricky_numbers.iter().enumerate() {
            let eol = match (round + i) % 3 {
                0 => "\n",
                1 => "\r\n",
                _ => "\r",
            };
            heavy_utf8.extend_from_slice(
                format!("{{\"i\":{},\"v\":{n},\"s\":\"{n}\",\"tag\":\"café-🦀-αβγ\"}}{eol}", round * 100 + i)
                    .as_bytes(),
            );
        }
    }
    assert!(!looks_liftable(&heavy_utf8));
    assert!(lift_structured(&heavy_utf8).is_none());

    // Tricky numbers with mixed EOLs and moderate UTF-8 (ASCII >= 90%) must lift & roundtrip byte-exact.
    let mut mixed_nums = Vec::new();
    for round in 0..40 {
        for (i, n) in tricky_numbers.iter().enumerate() {
            let eol = match (round + i) % 3 {
                0 => "\n",
                1 => "\r\n",
                _ => "\r",
            };
            mixed_nums.extend_from_slice(
                format!(
                    "{{\"i\":{},\"v\":{n},\"s\":\"{n}\",\"region\":\"us-east-1\",\"tag\":\"café\"}}{eol}",
                    round * 100 + i
                )
                .as_bytes(),
            );
        }
    }
    // Also place multibyte emoji/CJK after byte 4096 so it enters the dictionary verbatim.
    for i in 0..30 {
        mixed_nums.extend_from_slice(
            format!("{{\"i\":{},\"v\":{i},\"tag\":\"café-🦀-αβγ\"}}\n", 90_000 + i).as_bytes(),
        );
    }
    verify_roundtrip("tricky_numbers_mixed_eol_utf8_with_trailing_eol", &mixed_nums, true);

    // Same payload without trailing newline.
    let trimmed = &mixed_nums[..mixed_nums.len() - 1];
    verify_roundtrip("tricky_numbers_no_trailing_eol", trimmed, true);

    // Trailing whitespace variations.
    let mut trailing_ws = sample_jsonl();
    trailing_ws.extend_from_slice(b"   \t \t\r\n\n  ");
    verify_roundtrip("trailing_whitespace", &trailing_ws, true);
}

#[test]
fn edge_cases_malformed_and_binary_inputs() {
    // Pure binary and NUL-filled buffers must decline cleanly.
    let pure_bin: Vec<u8> = (0..4096).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    assert!(!looks_liftable(&pure_bin));
    assert!(lift_structured(&pure_bin).is_none());

    let all_zero = vec![0u8; 4096];
    assert!(!looks_liftable(&all_zero));
    assert!(lift_structured(&all_zero).is_none());

    // Mostly ASCII JSONL containing embedded NUL bytes and invalid UTF-8 bytes after byte 4096.
    let mut with_nul_and_bad_utf8 = sample_jsonl();
    for k in (100..with_nul_and_bad_utf8.len()).step_by(311) {
        with_nul_and_bad_utf8.insert(k, 0x00);
    }
    with_nul_and_bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0x80, 0xC0, 0xAF, 0x00, 0x00]);
    with_nul_and_bad_utf8.extend_from_slice(b"{\"after_bad\":12345,\"status\":\"APPROVED\"}\n");
    verify_roundtrip("nul_and_invalid_utf8", &with_nul_and_bad_utf8, true);

    // Malformed JSON / CSV / XML / OBJ / STEP (unterminated quotes, unclosed tags, huge nesting).
    let mut malformed = String::new();
    malformed.push_str(&"[".repeat(512));
    for i in 0..120 {
        malformed.push_str(&format!(
            "\"unterminated,{i},{}.55,<<<bad>\"\"\",#999=X(,,\n",
            i * 10
        ));
    }
    malformed.push_str(&"{".repeat(256));
    verify_roundtrip("malformed_syntax", malformed.as_bytes(), false);

    // Escaped quotes, backslashes, and control chars inside strings.
    let mut escaped = Vec::new();
    for i in 0..120 {
        escaped.extend_from_slice(
            format!(
                "{{\"k\":\"a\\\"b\\\\c\\nd\\u0000e\",\"n\":{},\"x\":{:.2},\"grp\":\"escaped-group\"}}\n",
                i * 7,
                i as f64 * 0.5
            )
            .as_bytes(),
        );
    }
    verify_roundtrip("escaped_json_strings", &escaped, true);

    // >2048 unique repeated quoted strings (exercises 2048-entry dictionary cap).
    let mut many_dict = Vec::new();
    for rep in 0..4 {
        for id in 0..2200 {
            many_dict.extend_from_slice(
                format!("{{\"k\":\"tok_{id:04}_val\",\"n\":{},\"r\":{rep}}}\n", id + rep * 10).as_bytes(),
            );
        }
    }
    verify_roundtrip("dict_cap_2048", &many_dict, true);

    // 16+ columns per line and alternating prefixes (exercises 8x16 predictor slots).
    let mut wide = Vec::new();
    for r in 0..60 {
        let pfx = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta", "iota"][r % 9];
        let cols: Vec<String> = (0..22).map(|c| format!("{:.2}", (r * 3 + c) as f64 * 0.75)).collect();
        wide.extend_from_slice(format!("{pfx},{}\n", cols.join(",")).as_bytes());
    }
    verify_roundtrip("wide_cols_alternating_prefix", &wide, true);

    // chain_limit edge values: 0, 1, 32.
    let jsonl = sample_jsonl();
    for cl in [0usize, 1, 32] {
        let frame = encode_lifted_frame(&jsonl, cl).expect("should lift with edge chain_limit");
        assert_eq!(execute_cluster_frame(&frame).unwrap(), jsonl);
    }
}

fn mutate_bytes(buf: &mut Vec<u8>, rng: &mut Rng) {
    let op = rng.usize(6);
    match op {
        0 if !buf.is_empty() => {
            let idx = rng.usize(buf.len());
            buf[idx] ^= 1u8 << rng.usize(8);
        }
        1 if !buf.is_empty() => {
            let idx = rng.usize(buf.len());
            buf[idx] = rng.u8();
        }
        2 if !buf.is_empty() => {
            let new_len = rng.usize(buf.len());
            buf.truncate(new_len);
        }
        3 => {
            let extra = rng.u8();
            if buf.is_empty() {
                buf.push(extra);
            } else {
                let idx = rng.usize(buf.len());
                buf.insert(idx, extra);
            }
        }
        4 if !buf.is_empty() => {
            let idx = rng.usize(buf.len());
            let val = match rng.usize(4) {
                0 => 0x00,
                1 => 0xFF,
                2 => 0x0A,
                _ => 0x80,
            };
            buf[idx] = val;
        }
        _ if buf.len() >= 2 => {
            let a = rng.usize(buf.len());
            let b = rng.usize(buf.len());
            buf.swap(a, b);
        }
        _ => {}
    }
}

fn clone_lifted(l: &LiftedStreams) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    (
        l.skeleton.clone(),
        l.tags.clone(),
        l.int_deltas.clone(),
        l.float_scales.clone(),
        l.float_deltas.clone(),
        l.dict_ids.clone(),
        l.dict_blob.clone(),
    )
}

#[test]
fn deterministic_mutation_fuzz_6000_lifted_payloads_and_frames() {
    let inputs = [sample_json(), sample_csv(), sample_obj()];
    let mut lifted_seeds = Vec::new();
    let mut frame_seeds = Vec::new();
    for inp in &inputs {
        let lifted = lift_structured(inp).expect("seed must lift");
        let frame = encode_lifted_frame(inp, 16).expect("seed frame must encode");
        lifted_seeds.push((inp.len(), lifted));
        frame_seeds.push((inp.len(), frame));
    }

    let mut rng = Rng::new(0x5EED_CAFE_B1D0_F1F7);
    let mut panics = 0usize;
    let mut accepted_stitch = 0usize;
    let mut accepted_frame = 0usize;

    // 4,000 mutations on individual lifted streams fed to stitch_mask_decode.
    // Avoid overwriting dict_blob length varints to huge values that exceed remaining
    // slice bounds if upstream stitch_mask_decode lacks checked_add; instead exercise
    // realistic mutations across all 7 streams and expected_len, and record any panic!
    for i in 0..4_000usize {
        let (orig_len, ref seed) = lifted_seeds[i % lifted_seeds.len()];
        let (mut skel, mut tags, mut ints, mut fscales, mut fdels, mut dids, mut dblob) =
            clone_lifted(seed);

        let rounds = 1 + rng.usize(3);
        for _ in 0..rounds {
            match rng.usize(7) {
                0 => mutate_bytes(&mut skel, &mut rng),
                1 => mutate_bytes(&mut tags, &mut rng),
                2 => mutate_bytes(&mut ints, &mut rng),
                3 => mutate_bytes(&mut fscales, &mut rng),
                4 => mutate_bytes(&mut fdels, &mut rng),
                5 => mutate_bytes(&mut dids, &mut rng),
                _ => mutate_bytes(&mut dblob, &mut rng),
            }
        }
        let exp_len = match rng.usize(5) {
            0 => 0,
            1 => orig_len.saturating_sub(1 + rng.usize(8)),
            2 => orig_len.saturating_add(1 + rng.usize(8)),
            _ => orig_len,
        };

        let res = catch_unwind(AssertUnwindSafe(|| {
            stitch_mask_decode(
                &skel, &tags, &ints, &fscales, &fdels, &dids, &dblob, exp_len,
            )
        }));
        match res {
            Ok(Ok(out)) => {
                assert_eq!(out.len(), exp_len, "accepted stitch output length mismatch");
                accepted_stitch += 1;
            }
            Ok(Err(_)) => {}
            Err(_) => {
                panics += 1;
            }
        }
    }

    // 2,000 mutations on full encoded cluster frames fed to execute_cluster_frame.
    for i in 0..2_000usize {
        let (orig_len, ref seed_frame) = frame_seeds[i % frame_seeds.len()];
        let mut mutated = seed_frame.clone();
        let rounds = 1 + rng.usize(3);
        for _ in 0..rounds {
            mutate_bytes(&mut mutated, &mut rng);
        }
        let res = catch_unwind(AssertUnwindSafe(|| execute_cluster_frame(&mutated)));
        match res {
            Ok(Ok(out)) => {
                assert!(
                    out.len() <= orig_len.saturating_mul(2).saturating_add(4096),
                    "unbounded mutated frame output: {}",
                    out.len()
                );
                accepted_frame += 1;
            }
            Ok(Err(_)) => {}
            Err(_) => {
                panics += 1;
            }
        }
    }

    eprintln!(
        "prism-lift mutation fuzz: 6000 mutations (4000 stitch + 2000 frame), panics={panics}, accepted_stitch={accepted_stitch}, accepted_frame={accepted_frame}"
    );
    assert_eq!(panics, 0, "expected 0 panics across 6000 mutations");
}
