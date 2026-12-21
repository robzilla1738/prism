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
        &MaxPackConfig { work_budget: 1, time_budget_secs: None, max_ram_mib: 64 },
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
