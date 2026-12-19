#![forbid(unsafe_code)]

//! End-to-end CLI tests for Wave 1 features: named profiles, conflict
//! rejection, hardened unpack, `cat --range --strict`, `serve` strict header,
//! `export`, and `compare --json --redact-paths`.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmpdir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("prism_cli_w1_{}_{}_{}", tag, std::process::id(), n));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn prism_bin() -> &'static str {
    env!("CARGO_BIN_EXE_prism")
}

fn synthetic_tar() -> Vec<u8> {
    let payload = b"cli-strict-range-tar-payload-0123456789abcdef\n".repeat(400);
    let mut tar = Vec::new();
    let mut hdr = [0u8; 512];
    hdr[..9].copy_from_slice(b"inner.txt");
    hdr[100..107].copy_from_slice(b"0000644");
    hdr[108..115].copy_from_slice(b"0000000");
    hdr[116..123].copy_from_slice(b"0000000");
    let sz_oct = format!("{:011o}", payload.len());
    hdr[124..135].copy_from_slice(sz_oct.as_bytes());
    hdr[136..147].copy_from_slice(b"14725100000");
    hdr[148..156].fill(b' ');
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    let csum: u32 = hdr.iter().map(|&b| b as u32).sum();
    let csum_oct = format!("{:06o}\0 ", csum);
    hdr[148..156].copy_from_slice(csum_oct.as_bytes());
    tar.extend_from_slice(&hdr);
    tar.extend_from_slice(&payload);
    let rem = payload.len() % 512;
    if rem != 0 {
        tar.resize(tar.len() + (512 - rem), 0);
    }
    tar.resize(tar.len() + 1024, 0);
    tar
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

fn http_get(addr: &str, raw_req: &str) -> String {
    let mut stream = None;
    for _ in 0..40 {
        match TcpStream::connect(addr) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(_) => thread::sleep(Duration::from_millis(25)),
        }
    }
    let mut s = stream.expect("could not connect to prism serve");
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(raw_req.as_bytes()).unwrap();
    let mut resp = Vec::new();
    let _ = s.read_to_end(&mut resp);
    String::from_utf8_lossy(&resp).into_owned()
}

fn wait_child(mut child: Child) {
    let status = child.wait().unwrap();
    assert!(status.success(), "child exited with {status}");
}

#[test]
fn cli_profiles_conflict_strict_cat_unpack_export() {
    let dir = tmpdir("all");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    let tar_bytes = synthetic_tar();
    fs::write(src.join("bundle.tar"), &tar_bytes).unwrap();
    fs::write(src.join("plain.txt"), b"Hello strict range world!").unwrap();

    // Conflicting --profile and --level must exit 2.
    let conflict = Command::new(prism_bin())
        .args([
            "pack",
            src.to_str().unwrap(),
            dir.join("bad.pzm").to_str().unwrap(),
            "--profile",
            "fast",
            "--level",
            "9",
        ])
        .output()
        .unwrap();
    assert_eq!(conflict.status.code(), Some(2));

    // Pack balanced (peels bundle.tar).
    let bal_pzm = dir.join("bal.pzm");
    let pack_bal = Command::new(prism_bin())
        .args([
            "pack",
            src.to_str().unwrap(),
            bal_pzm.to_str().unwrap(),
            "--profile",
            "balanced",
            "--verify",
        ])
        .output()
        .unwrap();
    assert!(pack_bal.status.success(), "{}", String::from_utf8_lossy(&pack_bal.stderr));
    assert!(
        String::from_utf8_lossy(&pack_bal.stdout).contains("Profile: balanced"),
        "expected resolved profile in pack output:\n{}",
        String::from_utf8_lossy(&pack_bal.stdout)
    );

    // Pack seekable (direct-chunks, no peeling).
    let seek_pzm = dir.join("seek.pzm");
    let pack_seek = Command::new(prism_bin())
        .args([
            "pack",
            src.to_str().unwrap(),
            seek_pzm.to_str().unwrap(),
            "--profile",
            "seekable",
            "--verify",
        ])
        .output()
        .unwrap();
    assert!(pack_seek.status.success(), "{}", String::from_utf8_lossy(&pack_seek.stderr));
    assert!(String::from_utf8_lossy(&pack_seek.stdout).contains("Profile: seekable"));
    assert!(String::from_utf8_lossy(&pack_seek.stdout).contains("direct-chunks"));

    // cat --strict without --range exits 2.
    let strict_no_range = Command::new(prism_bin())
        .args(["cat", bal_pzm.to_str().unwrap(), "plain.txt", "--strict"])
        .output()
        .unwrap();
    assert_eq!(strict_no_range.status.code(), Some(2));

    // cat --range --strict succeeds on DirectChunks (plain.txt and seekable bundle.tar).
    let ok_plain = Command::new(prism_bin())
        .args(["cat", bal_pzm.to_str().unwrap(), "plain.txt", "--range", "6:6", "--strict"])
        .output()
        .unwrap();
    assert!(ok_plain.status.success());
    assert_eq!(ok_plain.stdout, b"strict");

    let ok_seek_tar = Command::new(prism_bin())
        .args(["cat", seek_pzm.to_str().unwrap(), "bundle.tar", "--range", "0:9", "--strict"])
        .output()
        .unwrap();
    assert!(ok_seek_tar.status.success());
    assert_eq!(ok_seek_tar.stdout, b"inner.txt");

    // cat --range --strict fails with exit 1 on PeeledTar (balanced bundle.tar).
    let fail_tar = Command::new(prism_bin())
        .args(["cat", bal_pzm.to_str().unwrap(), "bundle.tar", "--range", "0:9", "--strict"])
        .output()
        .unwrap();
    assert_eq!(fail_tar.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&fail_tar.stderr).contains("strict range refused"),
        "stderr: {}",
        String::from_utf8_lossy(&fail_tar.stderr)
    );

    // unpack default refuses overwrite, --overwrite succeeds.
    let out_dir = dir.join("out");
    let u1 = Command::new(prism_bin())
        .args(["unpack", bal_pzm.to_str().unwrap(), out_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(u1.status.success());
    let u2 = Command::new(prism_bin())
        .args(["unpack", bal_pzm.to_str().unwrap(), out_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(u2.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&u2.stderr).contains("refusing to overwrite"));
    let u3 = Command::new(prism_bin())
        .args(["unpack", bal_pzm.to_str().unwrap(), out_dir.to_str().unwrap(), "--overwrite"])
        .output()
        .unwrap();
    assert!(u3.status.success());

    // export unknown extension exits 2.
    let bad_exp = Command::new(prism_bin())
        .args(["export", bal_pzm.to_str().unwrap(), dir.join("out.rar").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(bad_exp.status.code(), Some(2));

    // export .tar and .zip succeed.
    let exp_tar = Command::new(prism_bin())
        .args(["export", bal_pzm.to_str().unwrap(), dir.join("out.tar").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(exp_tar.status.success(), "{}", String::from_utf8_lossy(&exp_tar.stderr));
    let exp_zip = Command::new(prism_bin())
        .args(["export", bal_pzm.to_str().unwrap(), dir.join("out.zip").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(exp_zip.status.success(), "{}", String::from_utf8_lossy(&exp_zip.stderr));
    assert!(dir.join("out.tar").metadata().unwrap().len() > 0);
    assert!(dir.join("out.zip").metadata().unwrap().len() > 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_serve_strict_range_header_and_flag() {
    let dir = tmpdir("serve");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("bundle.tar"), synthetic_tar()).unwrap();
    fs::write(src.join("plain.txt"), b"0123456789abcdef").unwrap();

    let pzm = dir.join("bal.pzm");
    let ok = Command::new(prism_bin())
        .args(["pack", src.to_str().unwrap(), pzm.to_str().unwrap(), "--profile", "balanced"])
        .status()
        .unwrap();
    assert!(ok.success());

    // Normal server handling 3 requests: strict header on tar (422), normal on tar (206 full-reconstruction), strict on plain (206 partial).
    let port = free_port();
    let addr = format!("127.0.0.1:{}", port);
    let child = Command::new(prism_bin())
        .args(["serve", pzm.to_str().unwrap(), "--addr", &addr, "--once", "3"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let r1 = http_get(
        &addr,
        "GET /files/bundle.tar HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-8\r\nX-Prism-Strict-Range: 1\r\n\r\n",
    );
    assert!(r1.starts_with("HTTP/1.1 422 Unprocessable Entity"), "got:\n{r1}");
    assert!(r1.contains("X-Prism-Range: full-reconstruction-refused"), "got:\n{r1}");

    let r2 = http_get(
        &addr,
        "GET /files/bundle.tar HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-8\r\n\r\n",
    );
    assert!(r2.starts_with("HTTP/1.1 206 Partial Content"), "got:\n{r2}");
    assert!(r2.contains("X-Prism-Range: full-reconstruction"), "got:\n{r2}");
    assert!(r2.ends_with("inner.txt"), "got:\n{r2}");

    let r3 = http_get(
        &addr,
        "GET /files/plain.txt HTTP/1.1\r\nHost: localhost\r\nRange: bytes=2-5\r\nX-Prism-Strict-Range: 1\r\n\r\n",
    );
    assert!(r3.starts_with("HTTP/1.1 206 Partial Content"), "got:\n{r3}");
    assert!(r3.contains("X-Prism-Range: partial"), "got:\n{r3}");
    assert!(r3.ends_with("2345"), "got:\n{r3}");
    wait_child(child);

    // Server launched with --strict-range defaults to 422 without header.
    let port2 = free_port();
    let addr2 = format!("127.0.0.1:{}", port2);
    let child2 = Command::new(prism_bin())
        .args(["serve", pzm.to_str().unwrap(), "--addr", &addr2, "--once", "1", "--strict-range"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let r4 = http_get(
        &addr2,
        "GET /files/bundle.tar HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-8\r\n\r\n",
    );
    assert!(r4.starts_with("HTTP/1.1 422 Unprocessable Entity"), "got:\n{r4}");
    wait_child(child2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_compare_json_redacts_paths_and_reports_honestly() {
    let dir = tmpdir("cmp");
    let input = dir.join("sample.txt");
    let payload = b"The quick brown fox jumps over the lazy dog.\n".repeat(1000);
    fs::write(&input, &payload).unwrap();

    let out = Command::new(prism_bin())
        .args([
            "compare",
            input.to_str().unwrap(),
            "--profiles",
            "fast,balanced,seekable",
            "--json",
            "--redact-paths",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let json = String::from_utf8(out.stdout).unwrap();
    assert!(json.contains("\"input\":\"<redacted>\""), "json: {json}");
    assert!(!json.contains(dir.to_str().unwrap()), "path leaked in json: {json}");
    assert!(json.contains("\"all_prism_verified\":true"), "json: {json}");
    assert!(json.contains("\"label\":\"prism:fast\""), "json: {json}");
    assert!(json.contains("\"label\":\"prism:seekable\""), "json: {json}");
    assert!(json.contains("\"label\":\"gzip -6\""), "json: {json}");

    // Ensure original file was untouched.
    assert_eq!(fs::read(&input).unwrap(), payload);
    let _ = fs::remove_dir_all(&dir);
}
