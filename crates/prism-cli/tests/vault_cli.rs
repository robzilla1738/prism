#![forbid(unsafe_code)]

//! End-to-end integration tests for `prism vault` using the compiled `prism`
//! binary (zero external dependencies).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmpdir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "prism_vault_cli_{}_{}_{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn prism_bin() -> &'static str {
    env!("CARGO_BIN_EXE_prism")
}

fn run(args: &[&str]) -> Output {
    Command::new(prism_bin()).args(args).output().unwrap()
}

fn run_ok(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        out.status.success(),
        "command {:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
        args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn pseudo_random(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Minimal strict RFC-8259 JSON parser for test assertions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(u64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    fn as_obj(&self) -> &BTreeMap<String, Json> {
        match self {
            Json::Obj(m) => m,
            other => panic!("expected object, got {:?}", other),
        }
    }
    fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            other => panic!("expected array, got {:?}", other),
        }
    }
    fn as_str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            other => panic!("expected string, got {:?}", other),
        }
    }
    fn as_u64(&self) -> u64 {
        match self {
            Json::Num(n) => *n,
            other => panic!("expected number, got {:?}", other),
        }
    }
    fn as_bool(&self) -> bool {
        match self {
            Json::Bool(b) => *b,
            other => panic!("expected bool, got {:?}", other),
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Json {
        let mut p = JsonParser {
            b: input.as_bytes(),
            i: 0,
        };
        let v = p.value();
        p.ws();
        assert_eq!(p.i, p.b.len(), "trailing JSON bytes at {}: {:?}", p.i, input);
        v
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> u8 {
        self.b[self.i]
    }
    fn eat(&mut self, ch: u8) {
        assert_eq!(self.b[self.i], ch, "expected '{}' at {}", ch as char, self.i);
        self.i += 1;
    }
    fn value(&mut self) -> Json {
        self.ws();
        match self.peek() {
            b'n' => {
                assert_eq!(&self.b[self.i..self.i + 4], b"null");
                self.i += 4;
                Json::Null
            }
            b't' => {
                assert_eq!(&self.b[self.i..self.i + 4], b"true");
                self.i += 4;
                Json::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.b[self.i..self.i + 5], b"false");
                self.i += 5;
                Json::Bool(false)
            }
            b'"' => Json::Str(self.string()),
            b'[' => self.array(),
            b'{' => self.object(),
            b'0'..=b'9' => self.number(),
            other => panic!("unexpected JSON byte '{}' at {}", other as char, self.i),
        }
    }
    fn string(&mut self) -> String {
        self.eat(b'"');
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return out;
            }
            assert!(c >= 0x20, "unescaped control byte 0x{:02x} in JSON string", c);
            if c == b'\\' {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).unwrap();
                        let code = u32::from_str_radix(hex, 16).unwrap();
                        out.push(char::from_u32(code).unwrap());
                        self.i += 4;
                    }
                    other => panic!("invalid JSON escape \\{}", other as char),
                }
            } else {
                // Multi-byte UTF-8 sequence handling.
                if c < 0x80 {
                    out.push(c as char);
                } else {
                    let start = self.i - 1;
                    let width = if c & 0xE0 == 0xC0 {
                        2
                    } else if c & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    let s = std::str::from_utf8(&self.b[start..start + width]).unwrap();
                    out.push_str(s);
                    self.i = start + width;
                }
            }
        }
        panic!("unterminated JSON string");
    }
    fn number(&mut self) -> Json {
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        Json::Num(s.parse::<u64>().unwrap())
    }
    fn array(&mut self) -> Json {
        self.eat(b'[');
        let mut out = Vec::new();
        self.ws();
        if self.peek() == b']' {
            self.i += 1;
            return Json::Arr(out);
        }
        loop {
            out.push(self.value());
            self.ws();
            if self.peek() == b',' {
                self.i += 1;
                continue;
            }
            self.eat(b']');
            break;
        }
        Json::Arr(out)
    }
    fn object(&mut self) -> Json {
        self.eat(b'{');
        let mut map = BTreeMap::new();
        self.ws();
        if self.peek() == b'}' {
            self.i += 1;
            return Json::Obj(map);
        }
        loop {
            self.ws();
            let k = self.string();
            self.ws();
            self.eat(b':');
            let v = self.value();
            map.insert(k, v);
            self.ws();
            if self.peek() == b',' {
                self.i += 1;
                continue;
            }
            self.eat(b'}');
            break;
        }
        Json::Obj(map)
    }
}

fn collect_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for ent in fs::read_dir(&d).unwrap() {
            let p = ent.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn vault_full_lifecycle_chunk_dedup_gc_rebuild_restore_export() {
    let dir = tmpdir("lifecycle");
    let vault = dir.join("vault");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();

    // 1. init with explicit --chunk-kb 16 (min=4 KiB, avg=16 KiB, max=64 KiB).
    let init_out = run_ok(&[
        "vault",
        "init",
        vault.to_str().unwrap(),
        "--chunk-kb",
        "16",
    ]);
    assert!(init_out.contains("avg=16384 B"), "init output: {init_out}");

    // 2. snapshot v1 (~256 KiB incompressible random + small note).
    let big_path = src.join("blob.bin");
    let mut data = pseudo_random(0xA5A5_1234_DEAD_BEEF, 256 * 1024);
    fs::write(&big_path, &data).unwrap();
    fs::write(src.join("notes.txt"), b"initial release notes\n").unwrap();

    let s1_json = run_ok(&[
        "vault",
        "snapshot",
        vault.to_str().unwrap(),
        src.to_str().unwrap(),
        "--label",
        "v1 \"alpha\" \\ test\nline",
        "--json",
    ]);
    let s1 = JsonParser::parse(&s1_json);
    let s1_m = s1.as_obj();
    let id1 = s1_m["snapshot_id"].as_str().to_string();
    assert_eq!(id1.len(), 64);
    assert_eq!(s1_m["label"].as_str(), "v1 \"alpha\" \\ test\nline");
    assert_eq!(s1_m["logical_bytes"].as_u64(), (256 * 1024 + 22) as u64);
    assert!(s1_m["new_chunks"].as_u64() >= 4);
    assert!(s1_m["index_bytes"].as_u64() > 0);
    assert!(s1_m["manifest_bytes"].as_u64() > 0);
    let pack1_bytes = s1_m["pack_bytes"].as_u64();
    assert_eq!(s1_m["incremental_bytes"].as_u64(), pack1_bytes);

    // 3. 1-byte edit in the middle -> snapshot v2 must have a tiny delta.
    let mid = data.len() / 2;
    data[mid] ^= 0x01;
    fs::write(&big_path, &data).unwrap();

    let s2_json = run_ok(&[
        "vault",
        "snapshot",
        vault.to_str().unwrap(),
        src.to_str().unwrap(),
        "--label",
        "v2 one-byte edit",
        "--json",
    ]);
    let s2 = JsonParser::parse(&s2_json);
    let s2_m = s2.as_obj();
    let id2 = s2_m["snapshot_id"].as_str().to_string();
    assert_ne!(id1, id2);
    assert!(
        s2_m["reused_chunks"].as_u64() >= 2,
        "expected chunk reuse on 1-byte edit: {:?}",
        s2_m
    );
    assert!(
        s2_m["incremental_bytes"].as_u64() * 2 < pack1_bytes,
        "expected tiny delta vs full pack: v2={} v1={}",
        s2_m["incremental_bytes"].as_u64(),
        pack1_bytes
    );

    // 4. Rename -> snapshot v3 must add 0 new chunks.
    fs::rename(&big_path, src.join("renamed_blob.bin")).unwrap();
    let s3_json = run_ok(&[
        "vault",
        "snapshot",
        vault.to_str().unwrap(),
        src.to_str().unwrap(),
        "--label",
        "v3 rename",
        "--json",
    ]);
    let s3 = JsonParser::parse(&s3_json);
    let s3_m = s3.as_obj();
    let id3 = s3_m["snapshot_id"].as_str().to_string();
    assert_eq!(s3_m["new_chunks"].as_u64(), 0, "rename must add 0 new chunks");
    assert!(s3_m["files_reused_whole"].as_u64() >= 2);

    // 5. list --json & human output.
    let list_json = run_ok(&["vault", "list", vault.to_str().unwrap(), "--json"]);
    let list = JsonParser::parse(&list_json);
    let snaps = list.as_obj()["snapshots"].as_arr();
    assert_eq!(snaps.len(), 3);
    assert_eq!(snaps[0].as_obj()["id"].as_str(), id1);
    assert_eq!(snaps[0].as_obj()["label"].as_str(), "v1 \"alpha\" \\ test\nline");
    assert_eq!(snaps[1].as_obj()["id"].as_str(), id2);
    assert_eq!(snaps[2].as_obj()["id"].as_str(), id3);

    // 6. stats --json.
    let stats_json = run_ok(&["vault", "stats", vault.to_str().unwrap(), "--json"]);
    let stats = JsonParser::parse(&stats_json);
    let sm = stats.as_obj();
    assert_eq!(sm["snapshot_count"].as_u64(), 3);
    assert_eq!(
        sm["total_logical_bytes"].as_u64(),
        3 * (256 * 1024 + 22) as u64
    );
    assert!(sm["reused_chunks"].as_u64() > 0);
    assert!(sm["physical_bytes"].as_u64() > 0);

    // 7. pin & pins --json.
    run_ok(&[
        "vault",
        "pin",
        vault.to_str().unwrap(),
        &id1,
        "--reason",
        "legal hold \"case-42\" \\ audit",
    ]);
    let pins_json = run_ok(&["vault", "pins", vault.to_str().unwrap(), "--json"]);
    let pins = JsonParser::parse(&pins_json);
    assert_eq!(pins.as_obj()["count"].as_u64(), 1);
    let p0 = pins.as_obj()["pins"].as_arr()[0].as_obj();
    assert_eq!(p0["snapshot_id"].as_str(), id1);
    assert_eq!(p0["reason"].as_str(), "legal hold \"case-42\" \\ audit");

    // Also pin & unpin HEAD to verify case-insensitive HEAD and unpin.
    run_ok(&["vault", "pin", vault.to_str().unwrap(), "head", "--reason", "temp"]);
    let pins_json2 = run_ok(&["vault", "pins", vault.to_str().unwrap(), "--json"]);
    assert_eq!(JsonParser::parse(&pins_json2).as_obj()["count"].as_u64(), 2);
    run_ok(&["vault", "unpin", vault.to_str().unwrap(), &id3]);
    let pins_json3 = run_ok(&["vault", "pins", vault.to_str().unwrap(), "--json"]);
    assert_eq!(JsonParser::parse(&pins_json3).as_obj()["count"].as_u64(), 1);

    // 8. Inject orphan pack and orphan temp file.
    let orphan_pack_name = format!("{}.pzm", "f".repeat(64));
    let orphan_pack = vault.join("packs").join(&orphan_pack_name);
    fs::write(&orphan_pack, b"orphan-pack-bytes").unwrap();
    let orphan_tmp = vault.join("packs").join("partial.pzm.tmp-9999");
    fs::write(&orphan_tmp, b"partial").unwrap();

    // 9. gc dry-run (default) must NOT delete or move anything.
    let qdir = dir.join("quarantine");
    let gc_dry_json = run_ok(&[
        "vault",
        "gc",
        vault.to_str().unwrap(),
        "--quarantine",
        qdir.to_str().unwrap(),
        "--json",
    ]);
    let gc_dry = JsonParser::parse(&gc_dry_json);
    assert_eq!(gc_dry.as_obj()["mode"].as_str(), "dry-run");
    assert!(!gc_dry.as_obj()["applied"].as_bool());
    assert_eq!(gc_dry.as_obj()["orphan_packs"].as_arr().len(), 1);
    assert_eq!(gc_dry.as_obj()["orphan_temps"].as_arr().len(), 1);
    assert!(orphan_pack.exists(), "dry-run must keep orphan pack");
    assert!(orphan_tmp.exists(), "dry-run must keep orphan temp");
    assert!(!qdir.exists(), "dry-run must not create quarantine dir");

    // 10. gc --apply --quarantine moves orphans cleanly.
    let gc_q_json = run_ok(&[
        "vault",
        "gc",
        vault.to_str().unwrap(),
        "--apply",
        "--quarantine",
        qdir.to_str().unwrap(),
        "--json",
    ]);
    let gc_q = JsonParser::parse(&gc_q_json);
    assert_eq!(gc_q.as_obj()["mode"].as_str(), "quarantine");
    assert!(gc_q.as_obj()["applied"].as_bool());
    assert!(!orphan_pack.exists(), "quarantined pack should be moved");
    assert!(!orphan_tmp.exists(), "quarantined temp should be moved");
    assert!(qdir.join("packs").join(&orphan_pack_name).exists());
    assert!(qdir.join("packs").join("partial.pzm.tmp-9999").exists());

    // 11. Delete index/chunks.idx -> rebuild-index.
    let idx_path = vault.join("index").join("chunks.idx");
    assert!(idx_path.exists());
    fs::remove_file(&idx_path).unwrap();
    let rb_json = run_ok(&["vault", "rebuild-index", vault.to_str().unwrap(), "--json"]);
    let rb = JsonParser::parse(&rb_json);
    assert!(rb.as_obj()["packs_scanned"].as_u64() >= 3);
    assert!(rb.as_obj()["chunks_indexed"].as_u64() > 0);
    assert!(idx_path.exists());

    // 12. verify HEAD (human and JSON, plus case-insensitive).
    let ver_json = run_ok(&[
        "vault",
        "verify",
        vault.to_str().unwrap(),
        "HEAD",
        "--json",
    ]);
    let ver = JsonParser::parse(&ver_json);
    assert!(ver.as_obj()["ok"].as_bool());
    assert_eq!(ver.as_obj()["snapshot_id"].as_str(), id3);
    assert_eq!(ver.as_obj()["files_checked"].as_u64(), 2);

    let ver_default = run_ok(&["vault", "verify", vault.to_str().unwrap()]);
    assert!(ver_default.contains("OK: Verified snapshot"));

    // 13. restore HEAD -> byte-exact match.
    let restored = dir.join("restored");
    run_ok(&[
        "vault",
        "restore",
        vault.to_str().unwrap(),
        "HEAD",
        restored.to_str().unwrap(),
    ]);
    assert_eq!(collect_tree(&src), collect_tree(&restored));

    // 14. export HEAD out.pzm -> prism verify out.pzm (offline self-contained).
    let out_pzm = dir.join("exported.pzm");
    run_ok(&[
        "vault",
        "export",
        vault.to_str().unwrap(),
        "HEAD",
        out_pzm.to_str().unwrap(),
    ]);
    // Verify offline after checking standalone archive.
    let verify_exp = run_ok(&["verify", out_pzm.to_str().unwrap()]);
    assert!(verify_exp.contains("OK: Verified 2 files"));

    // Also verify `gc --apply` deletes (without --quarantine).
    let orphan2 = vault.join("packs").join(format!("{}.pzm", "e".repeat(64)));
    fs::write(&orphan2, b"delete-me").unwrap();
    let gc_del_json = run_ok(&["vault", "gc", vault.to_str().unwrap(), "--apply", "--json"]);
    assert_eq!(JsonParser::parse(&gc_del_json).as_obj()["mode"].as_str(), "delete");
    assert!(!orphan2.exists());

    // Human outputs sanity check.
    let list_txt = run_ok(&["vault", "list", vault.to_str().unwrap()]);
    assert!(list_txt.contains(&id1));
    let stats_txt = run_ok(&["vault", "stats", vault.to_str().unwrap()]);
    assert!(stats_txt.contains("Prism Vault Stats:"));
    let pins_txt = run_ok(&["vault", "pins", vault.to_str().unwrap()]);
    assert!(pins_txt.contains(&id1));
    let gc_txt = run_ok(&["vault", "gc", vault.to_str().unwrap()]);
    assert!(gc_txt.contains("Vault GC (dry-run)"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn vault_usage_errors_exit_2() {
    let cases: &[&[&str]] = &[
        &["vault"],
        &["vault", "unknown-subcmd"],
        &["vault", "init"],
        &["vault", "init", "a", "b"],
        &["vault", "init", "a", "--chunk-kb"],
        &["vault", "init", "a", "--chunk-kb", "0"],
        &["vault", "init", "a", "--chunk-kb", "3"],
        &["vault", "init", "a", "--chunk-kb", "abc"],
        &["vault", "init", "a", "--chunk-kb", "-4"],
        &["vault", "init", "a", "--bad-flag"],
        &["vault", "snapshot"],
        &["vault", "snapshot", "v"],
        &["vault", "snapshot", "v", "src", "--label"],
        &["vault", "snapshot", "v", "src", "--json=true"],
        &["vault", "list"],
        &["vault", "list", "v", "extra"],
        &["vault", "stats"],
        &["vault", "restore", "v", "HEAD"],
        &["vault", "verify"],
        &["vault", "verify", "v", "a", "b"],
        &["vault", "export", "v", "HEAD"],
        &["vault", "pin", "v"],
        &["vault", "pin", "v", "HEAD", "--reason"],
        &["vault", "unpin", "v"],
        &["vault", "pins"],
        &["vault", "gc"],
        &["vault", "gc", "v", "--apply=1"],
        &["vault", "gc", "v", "--quarantine"],
        &["vault", "gc", "v", "--quarantine", ""],
        &["vault", "rebuild-index"],
    ];
    for args in cases {
        let out = run(args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {:?}, got {:?} (stderr: {})",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn vault_data_errors_empty_head_corrupt_index_and_manifest_exit_1() {
    let dir = tmpdir("errors");
    let vault = dir.join("vault");
    let missing = dir.join("does-not-exist");

    // Non-existent vault directory -> exit 1.
    assert_eq!(run(&["vault", "list", missing.to_str().unwrap()]).status.code(), Some(1));
    assert_eq!(run(&["vault", "stats", missing.to_str().unwrap()]).status.code(), Some(1));

    // Directory that is not a vault -> exit 1.
    let not_vault = dir.join("plain");
    fs::create_dir_all(&not_vault).unwrap();
    assert_eq!(
        run(&["vault", "list", not_vault.to_str().unwrap()]).status.code(),
        Some(1)
    );

    // Initialize empty vault: HEAD commands must fail with exit 1.
    run_ok(&["vault", "init", vault.to_str().unwrap()]);
    let out_dir = dir.join("out");
    let out_pzm = dir.join("out.pzm");
    let empty_head_cmds: &[&[&str]] = &[
        &["vault", "verify", vault.to_str().unwrap()],
        &["vault", "verify", vault.to_str().unwrap(), "HEAD"],
        &["vault", "restore", vault.to_str().unwrap(), "HEAD", out_dir.to_str().unwrap()],
        &["vault", "export", vault.to_str().unwrap(), "HEAD", out_pzm.to_str().unwrap()],
        &["vault", "pin", vault.to_str().unwrap(), "HEAD"],
    ];
    for args in empty_head_cmds {
        let out = run(args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected exit 1 on empty HEAD for {:?}, got {:?}",
            args,
            out.status.code()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("empty"), "expected empty HEAD message, got: {stderr}");
    }

    // Invalid snapshot ID format -> exit 1.
    assert_eq!(
        run(&["vault", "verify", vault.to_str().unwrap(), "not-a-hex-id"]).status.code(),
        Some(1)
    );
    assert_eq!(
        run(&["vault", "unpin", vault.to_str().unwrap(), "HEAD"]).status.code(),
        Some(1)
    );

    // Create a snapshot, then test corrupt index -> exit 1 until rebuild-index.
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("a.txt"), b"hello corrupt world").unwrap();
    let snap_json = run_ok(&[
        "vault",
        "snapshot",
        vault.to_str().unwrap(),
        src.to_str().unwrap(),
        "--json",
    ]);
    let snap_id = JsonParser::parse(&snap_json).as_obj()["snapshot_id"]
        .as_str()
        .to_string();

    let idx_path = vault.join("index").join("chunks.idx");
    let orig_idx = fs::read(&idx_path).unwrap();
    let mut bad_idx = orig_idx.clone();
    bad_idx[0] ^= 0xFF;
    fs::write(&idx_path, &bad_idx).unwrap();

    let cor_out = run(&["vault", "verify", vault.to_str().unwrap(), "HEAD"]);
    assert_eq!(cor_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&cor_out.stderr).contains("corrupt chunk index"),
        "stderr: {}",
        String::from_utf8_lossy(&cor_out.stderr)
    );

    // rebuild-index recovers from corrupt index cleanly!
    run_ok(&["vault", "rebuild-index", vault.to_str().unwrap()]);
    run_ok(&["vault", "verify", vault.to_str().unwrap(), "HEAD"]);

    // Corrupt manifest -> exit 1.
    let mpath = vault.join("manifests").join(format!("{snap_id}.manifest"));
    fs::write(&mpath, b"CORRUPT_MANIFEST_DATA").unwrap();
    let m_out = run(&["vault", "verify", vault.to_str().unwrap(), "HEAD"]);
    assert_eq!(m_out.status.code(), Some(1));
    let l_out = run(&["vault", "list", vault.to_str().unwrap()]);
    assert_eq!(l_out.status.code(), Some(1));

    // Corrupt cdc.conf -> exit 1.
    fs::write(vault.join("cdc.conf"), b"BAD_HEADER\navg_kb=16\n").unwrap();
    assert_eq!(
        run(&["vault", "stats", vault.to_str().unwrap()]).status.code(),
        Some(1)
    );

    let _ = fs::remove_dir_all(&dir);
}
