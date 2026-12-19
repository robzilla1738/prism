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
    let mut c = prism().args(["compress", "--level", "4", "--threads", "2"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = c.stdin.take().unwrap();
    let feed = data.clone();
    let writer = std::thread::spawn(move || stdin.write_all(&feed).unwrap());
    let out = c.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(out.status.success());
    let z = out.stdout;
    assert_eq!(&z[..3], b"PZS");

    let decode = |input: &[u8]| {
        let mut d = prism().args(["decompress"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let mut stdin = d.stdin.take().unwrap();
        let feed = input.to_vec();
        let w = std::thread::spawn(move || {
            let _ = stdin.write_all(&feed);
        });
        let o = d.wait_with_output().unwrap();
        w.join().unwrap();
        o
    };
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
