#![forbid(unsafe_code)]

//! End-to-end tests for `prism compress` / `prism decompress` (the `.pzs`
//! stream codec) using the compiled binary.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("prism_stream_cli_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn prism() -> Command {
    Command::new(env!("CARGO_BIN_EXE_prism"))
}

fn sample() -> Vec<u8> {
    let mut v = Vec::new();
    for i in 0..40_000u32 {
        v.extend_from_slice(format!("line {} value={} {}\n", i, i.wrapping_mul(2654435761) % 977, ["alpha", "beta", "gamma"][(i % 3) as usize]).as_bytes());
    }
    v
}

#[test]
fn compress_and_decompress_files_roundtrip() {
    let d = tmpdir("files");
    let data = sample();
    let input = d.join("data.txt");
    fs::write(&input, &data).unwrap();
    for level in ["-1", "-6", "-9"] {
        let st = prism().args(["compress", level, "-f", input.to_str().unwrap()]).status().unwrap();
        assert!(st.success());
        let packed = d.join("data.txt.pzs");
        assert!(fs::metadata(&packed).unwrap().len() < data.len() as u64 / 3);
        let out = d.join("out.txt");
        let st = prism().args(["decompress", "-f", packed.to_str().unwrap(), "-o", out.to_str().unwrap()]).status().unwrap();
        assert!(st.success());
        assert_eq!(fs::read(&out).unwrap(), data, "level {}", level);
    }
    // Refuses to overwrite without --force.
    let st = prism().args(["compress", input.to_str().unwrap()]).status().unwrap();
    assert_eq!(st.code(), Some(1));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn pipes_roundtrip_and_trailing_garbage_is_rejected() {
    let data = sample();
    let out = run_pipe(&["compress", "--level", "4", "--threads", "2"], &data);
    assert!(out.status.success());
    let z = out.stdout;
    assert_eq!(&z[..4], b"PZS\x01");

    let decode = |input: &[u8]| run_pipe(&["decompress"], input);
    let ok = decode(&z);
    assert!(ok.status.success());
    assert_eq!(ok.stdout, data);

    let mut junk = z.clone();
    junk.extend_from_slice(b"junk");
    assert_eq!(decode(&junk).status.code(), Some(1));
    let mut flipped = z.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0x40;
    assert_eq!(decode(&flipped).status.code(), Some(1));
    assert_eq!(decode(&z[..z.len() - 3]).status.code(), Some(1));
}

fn run_pipe(args: &[&str], data: &[u8]) -> std::process::Output {
    let mut child = prism()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    std::thread::scope(|scope| {
        let mut stdin = child.stdin.take().unwrap();
        let writer = scope.spawn(move || stdin.write_all(data));
        let output = child.wait_with_output().unwrap();
        if let Err(error) = writer.join().unwrap() {
            assert!(!output.status.success());
            assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
        }
        output
    })
}

#[test]
fn lzx_frames_are_opt_in_and_decode_automatically() {
    let data = b"test prism lzx automatic decoding\n".repeat(500);
    for level in ["-1", "-9", "-22"] {
        let packed = run_pipe(&["compress", level, "--lzx"], &data);
        assert!(packed.status.success());
        assert_eq!(&packed.stdout[..4], b"PZS\x03");
        let restored = run_pipe(&["decompress"], &packed.stdout);
        assert!(restored.status.success());
        assert_eq!(restored.stdout, data);
    }
    let large = data.repeat(150);
    let packed = run_pipe(&["compress", "--lzx", "-1", "--threads", "2"], &large);
    assert!(packed.status.success());
    let restored = run_pipe(&["decompress"], &packed.stdout);
    assert!(restored.status.success());
    assert_eq!(restored.stdout, large);
}

#[test]
fn lzx_rejects_invalid_options_and_frames() {
    for args in [
        &["compress", "--level", "10"][..],
        &["compress", "--lzx", "-23"],
        &["compress", "--lzx", "--block-log", "16"],
    ] {
        assert_eq!(prism().args(args).output().unwrap().status.code(), Some(2));
    }
    let mut frame = prism_lzx::enc::compress(b"test", 6);
    frame.push(0);
    let mut oversized = b"PZS\x03\x0a\x00".to_vec();
    prism_lzx::write_varint(&mut oversized, (1 << 30) + 1);
    oversized.resize(2048, 0);
    let rejected = run_pipe(&["decompress"], &oversized);
    assert_eq!(rejected.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("exceeds size limit"));
    for input in [&frame[..], &frame[..frame.len() - 2]] {
        let output = run_pipe(&["decompress"], input);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn text_preset_roundtrips() {
    let data = sample();
    for input in [&data[..64_000], b"\x00\xff\x01"] {
        let packed = run_pipe(&["compress", "--text"], input);
        assert!(packed.status.success());
        assert_eq!(packed.stdout, prism_lzx::text::compress(input));
        let restored = run_pipe(&["decompress"], &packed.stdout);
        assert!(restored.status.success());
        assert_eq!(restored.stdout, input);
    }
}

#[test]
fn table_preset_roundtrips_csv_and_falls_back_for_binary() {
    let mut csv = String::from("row,date,reading\r\n");
    for row in 0..1000 {
        csv.push_str(&format!("{row},2026-12-20,{row}.50\r\n"));
    }
    for (input, magic) in [(csv.as_bytes(), b"PZS\x05"), (b"\x00\xff\x01", b"PZS\x03")] {
        let packed = run_pipe(&["compress", "--table"], input);
        assert!(packed.status.success());
        assert_eq!(&packed.stdout[..4], magic);
        let restored = run_pipe(&["decompress"], &packed.stdout);
        assert!(restored.status.success());
        assert_eq!(restored.stdout, input);
    }
}

#[test]
fn fixed_presets_reject_overrides() {
    let presets = ["--text", "--table", "--raster"];
    for preset in presets {
        for other in presets.into_iter().filter(|&other| other != preset) {
            assert_eq!(prism().args(["compress", preset, other]).output().unwrap().status.code(), Some(2));
        }
        for args in [
            &["compress", preset, "--lzx"][..],
            &["compress", "--lzx", preset],
            &["compress", "-6", preset],
            &["compress", preset, "--level", "6"],
            &["compress", preset, "--threads", "1"],
            &["compress", "--block-log", "16", preset],
        ] {
            assert_eq!(prism().args(args).output().unwrap().status.code(), Some(2), "{args:?}");
        }
    }
}

#[test]
fn raster_preset_roundtrips_and_detects_v6() {
    let mut data = b"P6\n256 256\n255\n".to_vec();
    for y in 0..=255u8 {
        for x in 0..=255u8 {
            data.extend([x, y, x.wrapping_add(y)]);
        }
    }
    let packed = run_pipe(&["compress", "--raster"], &data);
    assert!(packed.status.success());
    assert_eq!(&packed.stdout[..4], b"PZS\x06");
    let restored = run_pipe(&["decompress"], &packed.stdout);
    assert!(restored.status.success());
    assert_eq!(restored.stdout, data);
}
