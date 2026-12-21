#![forbid(unsafe_code)]

//! Phase 2A tests for `prism pack --profile max`, `PZS\x07` cluster framing,
//! recursive `.tar.gz` peeling (`FileFormula::PeeledDeflateNested`), semantic
//! classification fixes, verified-random bypass, and anytime monotonic budgets.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use prism_archive::{
    classify_payload, inspect_path_json, pack_path_with_max_config, pack_path_with_profile,
    unpack_path_with_options, verify_path_with_passphrase, MaxHooks, MaxPackConfig, PackOptions,
    PackProfile, StreamClass, UnpackOptions,
};

static TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn tmpdir(tag: &str) -> PathBuf {
    let n = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("prism_max_{}_{}_{}", tag, std::process::id(), n));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn prng_bytes(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push((seed >> 56) as u8);
    }
    out
}

#[test]
fn classify_payload_routes_source_code_to_prose_and_code() {
    let rust_src = b"fn demo(x: i32) -> i32 { let m = (x, x); if m.0 > 0 { m.1 } else { 0 } }\n".repeat(40);
    assert_eq!(classify_payload(&rust_src, "rs"), StreamClass::ProseAndCode);
    assert_eq!(classify_payload(&rust_src, "c"), StreamClass::ProseAndCode);
    assert_eq!(classify_payload(&rust_src, "js"), StreamClass::ProseAndCode);
}

#[test]
fn max_profile_roundtrips_with_v7_aead_parity_and_monotonic_budget() {
    let dir = tmpdir("roundtrip");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    let code = b"fn compute(a: u64, b: u64) -> u64 { if a > b { a - b } else { b - a } }\n".repeat(1200);
    fs::write(src.join("alpha.rs"), &code).unwrap();
    fs::write(src.join("beta.rs"), &code).unwrap();
    fs::write(
        src.join("table.csv"),
        (0..4000)
            .map(|i| format!("{i},region_{},val_{},true\n", i % 7, i * 13))
            .collect::<String>(),
    )
    .unwrap();
    let noise = prng_bytes(256 * 1024, 0xCAFE_1234_5678_9ABC);
    fs::write(src.join("noise.bin"), &noise).unwrap();

    // Anytime monotonic budget: larger work budget must never grow output.
    let p_b1 = dir.join("b1.pzm");
    let p_max = dir.join("max.pzm");
    let opts = PackOptions::default();
    let s_b1 = pack_path_with_max_config(
        &src,
        &p_b1,
        &opts,
        &MaxPackConfig { work_budget: 1, ..MaxPackConfig::default() },
        &MaxHooks::default(),
    )
    .unwrap();
    let s_max = pack_path_with_profile(&src, &p_max, PackProfile::Max, &opts).unwrap();
    assert!(
        s_max.archive_bytes <= s_b1.archive_bytes,
        "monotonic budget violated: {} > {}",
        s_max.archive_bytes,
        s_b1.archive_bytes
    );
    // Verified-random bypass must keep total archive tight (no blow-up on CSPRNG).
    assert!(
        s_max.archive_bytes < noise.len() as u64 + 64 * 1024,
        "unexpected bloat: {}",
        s_max.archive_bytes
    );

    let info = inspect_path_json(&p_max).unwrap();
    assert!(info.contains("PzsV7"), "inspect JSON should report PzsV7 pipeline: {info}");

    // Ensure prism-vm rejects PZS\x07 cluster frame cleanly without panicking.
    let mut v7_frame = prism_lzx::v7::MAGIC.to_vec();
    v7_frame.extend_from_slice(&[0, 12, 0]);
    assert!(prism_vm::execute_cluster_frame(&v7_frame).is_err());

    // Full verify + unpack match.
    assert_eq!(verify_path_with_passphrase(&p_max, None).unwrap().0, 4);
    let out = dir.join("out");
    let rep = unpack_path_with_options(&p_max, &out, None, UnpackOptions::default()).unwrap();
    assert_eq!(rep.files_unpacked, 4);
    assert_eq!(fs::read(out.join("noise.bin")).unwrap(), noise);
    assert_eq!(fs::read(out.join("alpha.rs")).unwrap(), code);

    // AEAD + parity round-trip over PZS\x07 clusters.
    let p_enc = dir.join("enc.pzm");
    let enc_opts = PackOptions {
        level: 9,
        verify_after: true,
        passphrase: Some("phase2a-secret".into()),
        parity: true,
    };
    pack_path_with_profile(&src, &p_enc, PackProfile::Max, &enc_opts).unwrap();
    let out_enc = dir.join("out_enc");
    unpack_path_with_options(&p_enc, &out_enc, Some(b"phase2a-secret"), UnpackOptions::default()).unwrap();
    assert_eq!(fs::read(out_enc.join("noise.bin")).unwrap(), noise);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn max_profile_recursively_peels_targz_and_roundtrips() {
    let dir = tmpdir("targz");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    let inner_dir = dir.join("inner");
    fs::create_dir_all(&inner_dir).unwrap();
    let c_body = b"int add(int x, int y) { return x + y; }\n".repeat(400);
    fs::write(inner_dir.join("math.c"), &c_body).unwrap();
    fs::write(inner_dir.join("math2.c"), &c_body).unwrap();
    fs::write(src.join("loose.c"), &c_body).unwrap();
    let tgz = src.join("bundle.tar.gz");
    let st = std::process::Command::new("tar")
        .args(["-czf", tgz.to_str().unwrap(), "-C", inner_dir.to_str().unwrap(), "math.c", "math2.c"])
        .status()
        .unwrap();
    assert!(st.success());
    let orig_tgz = fs::read(&tgz).unwrap();

    let pzm = dir.join("out.pzm");
    pack_path_with_profile(&src, &pzm, PackProfile::Max, &PackOptions::default()).unwrap();
    verify_path_with_passphrase(&pzm, None).unwrap();
    let out = dir.join("unpacked");
    unpack_path_with_options(&pzm, &out, None, UnpackOptions::default()).unwrap();
    assert_eq!(fs::read(out.join("bundle.tar.gz")).unwrap(), orig_tgz);
    assert_eq!(fs::read(out.join("loose.c")).unwrap(), c_body);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn max_profile_phase2b_pzx1_transforms_ablate_and_reject_corrupt_frames() {
    use prism_archive::decode_cluster_frame_any;

    let dir = tmpdir("phase2b");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();

    // 1. Fixed-stride structured binary where col1 is a random-looking permutation of col0
    // (CCST+d1 groups identical col0 together and crushes col1/col2..col7, beating Delta+Transpose).
    let mut rec_bin = Vec::with_capacity(8 * 16384);
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut prev_by_k = [0u16; 64];
    for _ in 0..16384 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let k = ((seed >> 58) & 63) as usize;
        let v = prev_by_k[k].wrapping_add(((seed >> 48) as u16) & 3);
        prev_by_k[k] = v;
        let tag = (k as u8).wrapping_mul(73).wrapping_add(19);
        let extra = ((v >> 1) as u8) ^ tag;
        rec_bin.push(tag);
        rec_bin.extend_from_slice(&v.to_le_bytes());
        rec_bin.push(extra);
        rec_bin.extend_from_slice(&(v.wrapping_mul(3) as u32).to_le_bytes());
    }
    fs::write(src.join("records.npy"), &rec_bin).unwrap();

    // 2. Irregular CRLF CSV with quoted commas and no trailing newline (CCST-VL target).
    let mut csv = String::from("id,region,note,score\r\n");
    csv.push_str("# comment irregular row\r\n");
    for i in 0..400 {
        let r = ["north", "south", "east", "west"][i % 4];
        let line = format!("{i},{r},\"alpha, beta {}\",{}\r\n", i % 5, (i % 4) * 100 + (i % 9));
        csv.push_str(&line);
    }
    csv.push_str("999,west,\"last, row\",123"); // no trailing newline
    fs::write(src.join("events.csv"), csv.as_bytes()).unwrap();

    // 3. Multiple gzipped payloads (C03 cross-stream recipe target).
    for k in 0..4 {
        let body = format!(
            "section {k}\n{}\n",
            "alpha beta gamma delta epsilon zeta eta theta iota kappa\n".repeat(400)
        );
        let plain_path = dir.join(format!("doc_{k}.txt"));
        fs::write(&plain_path, body.as_bytes()).unwrap();
        let gz_path = src.join(format!("doc_{k}.txt.gz"));
        let gz_bytes = std::process::Command::new("gzip")
            .args(["-6", "-n", "-c", plain_path.to_str().unwrap()])
            .output()
            .unwrap()
            .stdout;
        fs::write(gz_path, gz_bytes).unwrap();
    }

    let opts = PackOptions::default();
    let p_all = dir.join("all.pzm");
    let st_all = pack_path_with_max_config(&src, &p_all, &opts, &MaxPackConfig::default(), &MaxHooks::default()).unwrap();
    verify_path_with_passphrase(&p_all, None).unwrap();
    let out = dir.join("out");
    unpack_path_with_options(&p_all, &out, None, UnpackOptions::default()).unwrap();
    assert_eq!(fs::read(out.join("records.npy")).unwrap(), rec_bin);
    assert_eq!(fs::read(out.join("events.csv")).unwrap(), csv.as_bytes());
    for k in 0..4 {
        let fname = format!("doc_{k}.txt.gz");
        assert_eq!(fs::read(out.join(&fname)).unwrap(), fs::read(src.join(&fname)).unwrap());
    }
    let info = inspect_path_json(&p_all).unwrap();
    assert!(info.contains("PZX1("), "default fast-restore max must use PZX1, not CmMax: {info}");

    // Verify each ablation switch + explicit CmMax comparator opt-in produce valid, bit-exact archives.
    for (idx, cfg) in [
        MaxPackConfig { enable_c03: false, ..MaxPackConfig::default() },
        MaxPackConfig { enable_ccst: false, ..MaxPackConfig::default() },
        MaxPackConfig { enable_ccst_vl: false, ..MaxPackConfig::default() },
        MaxPackConfig { enable_page_ccst: false, ..MaxPackConfig::default() },
        MaxPackConfig { enable_bcj_bwt: false, ..MaxPackConfig::default() },
        MaxPackConfig { enable_cm_max: true, ..MaxPackConfig::default() },
        MaxPackConfig { enable_peel: false, ..MaxPackConfig::default() },
    ]
    .into_iter()
    .enumerate()
    {
        let p = dir.join("ablate.pzm");
        let _ = pack_path_with_max_config(&src, &p, &opts, &cfg, &MaxHooks::default()).unwrap();
        verify_path_with_passphrase(&p, None).unwrap();
        if idx == 5 {
            let cm_info = inspect_path_json(&p).unwrap();
            assert!(cm_info.contains("CmMax"), "opt-in CmMax comparator should fire: {cm_info}");
        }
    }
    assert!(st_all.archive_bytes > 0);

    // prism-vm must reject PZX1 cleanly; nested PZX1 and corrupted PZX1 must fail cleanly.
    let mut bad = b"PZX1\x01\x04\x00\x00\x00\x00\x00\x00\x00".to_vec();
    assert!(prism_vm::execute_cluster_frame(&bad).is_err());
    bad.extend_from_slice(b"PZX1\x01\x00\x00\x00\x00\x00\x00\x00\x00");
    assert!(decode_cluster_frame_any(&bad).is_err());
    assert!(decode_cluster_frame_any(b"PZX1\x04\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00").is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn large_single_file_shards_and_respects_dag_working_set() {
    let dir = std::env::temp_dir().join(format!("prism_max_shard_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let big = dir.join("big.bin");
    let mut data = Vec::with_capacity(36 * 1024 * 1024);
    data.extend_from_slice(b"\x7fELF\x02\x01\x01\x00");
    // Mix deterministic PRNG bytes with structured records (~4x ratio, staying under the 100x bomb cap).
    let mut s = 0xDEAD_BEEF_CAFE_BABEu64;
    while data.len() < 36 * 1024 * 1024 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        data.extend_from_slice(&(s >> 32).to_le_bytes());
        data.extend_from_slice(&[0x00, 0x00, 0x80, 0xD2]); // ARM64-like padding word
    }
    data.truncate(36 * 1024 * 1024);
    fs::write(&big, &data).unwrap();

    let pzm = dir.join("big.pzm");
    let cfg = MaxPackConfig {
        work_budget: 2,
        max_ram_mib: 128,
        ..MaxPackConfig::default()
    };
    pack_path_with_max_config(&big, &pzm, &PackOptions::default(), &cfg, &MaxHooks::default())
        .expect("pack 36 MiB file");
    let info = inspect_path_json(&pzm).unwrap();
    assert!(info.contains("\"id\":1"), "expected >=2 shards even with max_ram_mib=128: {info}");
    verify_path_with_passphrase(&pzm, None).expect("verify 36 MiB sharded archive");
    let out = dir.join("out");
    unpack_path_with_options(&pzm, &out, None, UnpackOptions::default())
        .expect("unpack 36 MiB sharded archive");
    assert_eq!(fs::read(out.join("big.bin")).unwrap(), data);
    let _ = fs::remove_dir_all(&dir);
}
