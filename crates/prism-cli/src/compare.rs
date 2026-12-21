#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use prism_archive::{
    pack_path_with_profile, unpack_path_with_options, verify_path_with_passphrase, PackOptions,
    PackProfile, UnpackOptions,
};
use prism_isa::{hex_sha256, sha256};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// RAII temp directory removed automatically on drop (even on errors).
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("prism_compare_{}_{}_{}", std::process::id(), tag, seq));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).map_err(|e| format!("cannot create temp dir {}: {}", path.display(), e))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Clone)]
pub struct CompareOptions {
    pub profiles: Vec<PackProfile>,
    pub json: bool,
    pub redact_paths: bool,
}

#[derive(Debug, Clone)]
struct CompareRow {
    label: String,
    kind: &'static str, // "prism" | "competitor"
    available: bool,
    compressed_bytes: Option<u64>,
    ratio_pct: Option<f64>,
    delta_vs_best_comp_pct: Option<f64>,
    encode_ms: Option<f64>,
    encode_mib_s: Option<f64>,
    decode_ms: Option<f64>,
    decode_mib_s: Option<f64>,
    verified_sha256: Option<bool>,
    note: Option<String>,
}

struct InputTreeStats {
    is_dir: bool,
    raw_bytes: u64,
    file_hashes: HashMap<String, (u64, [u8; 32])>,
}

fn collect_input_tree(base: &Path, cur: &Path, out: &mut InputTreeStats) -> Result<(), String> {
    let md = fs::symlink_metadata(cur).map_err(|e| e.to_string())?;
    let ft = md.file_type();
    if ft.is_symlink() {
        let target = fs::read_link(cur).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        let bytes = {
            use std::os::unix::ffi::OsStrExt;
            target.as_os_str().as_bytes().to_vec()
        };
        #[cfg(not(unix))]
        let bytes = target.to_string_lossy().into_owned().into_bytes();
        let rel = rel_key(base, cur);
        out.raw_bytes += bytes.len() as u64;
        out.file_hashes.insert(rel, (bytes.len() as u64, sha256(&bytes)));
        return Ok(());
    }
    if ft.is_file() {
        let mut f = fs::File::open(cur).map_err(|e| e.to_string())?;
        let mut hasher = prism_isa::Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        let mut sz = 0u64;
        loop {
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            sz += n as u64;
        }
        let rel = rel_key(base, cur);
        out.raw_bytes += sz;
        out.file_hashes.insert(rel, (sz, hasher.finalize()));
        return Ok(());
    }
    if ft.is_dir() {
        let mut entries: Vec<PathBuf> = Vec::new();
        for e in fs::read_dir(cur).map_err(|e| e.to_string())? {
            entries.push(e.map_err(|e| e.to_string())?.path());
        }
        entries.sort();
        if entries.is_empty() && cur != base {
            let rel = rel_key(base, cur);
            out.file_hashes.insert(rel, (0, sha256(b"")));
            return Ok(());
        }
        for p in entries {
            collect_input_tree(base, &p, out)?;
        }
    }
    Ok(())
}

fn rel_key(base: &Path, cur: &Path) -> String {
    if base == cur {
        cur.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string()
    } else {
        cur.strip_prefix(base)
            .unwrap_or(cur)
            .to_string_lossy()
            .replace('\\', "/")
    }
}

fn verify_unpacked_tree(unpacked_dir: &Path, expected: &InputTreeStats) -> Result<bool, String> {
    let mut actual = InputTreeStats {
        is_dir: true,
        raw_bytes: 0,
        file_hashes: HashMap::new(),
    };
    for e in fs::read_dir(unpacked_dir).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        collect_input_tree(unpacked_dir, &p, &mut actual)?;
    }
    if actual.file_hashes.len() != expected.file_hashes.len() {
        return Ok(false);
    }
    for (k, v) in &expected.file_hashes {
        if actual.file_hashes.get(k) != Some(v) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn tool_exists(name: &str) -> bool {
    let Some(paths) = env::var_os("PATH") else {
        return false;
    };
    for dir in env::split_paths(&paths) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return true;
        }
    }
    false
}

fn mib_per_sec(bytes: u64, ms: f64) -> f64 {
    let secs = (ms / 1000.0).max(1e-6);
    (bytes as f64 / (1024.0 * 1024.0)) / secs
}

fn run_cmd_to_file(cmd: &mut Command, out_path: &Path) -> Result<f64, String> {
    let out_file = fs::File::create(out_path).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let status = cmd
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::null())
        .status()
        .map_err(|e| e.to_string())?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !status.success() {
        return Err(format!("command failed with status {}", status));
    }
    Ok(ms)
}

fn run_cmd_discard(cmd: &mut Command) -> Result<f64, String> {
    let t0 = Instant::now();
    let status = cmd
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| e.to_string())?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !status.success() {
        return Err(format!("command failed with status {}", status));
    }
    Ok(ms)
}

fn make_tar_baseline(input: &Path, tar_path: &Path) -> Result<(), String> {
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    let name = input
        .file_name()
        .ok_or_else(|| format!("cannot determine filename for {}", input.display()))?;
    let status = Command::new("tar")
        .arg("-cf")
        .arg(tar_path)
        .arg("-C")
        .arg(parent)
        .arg(name)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("failed to run tar: {}", e))?;
    if !status.success() {
        return Err(format!("tar failed with status {}", status));
    }
    Ok(())
}

fn bench_stream_competitor(
    label: &str,
    bin: &str,
    enc_args: &[&str],
    dec_args: &[&str],
    src_file: &Path,
    out_file: &Path,
    raw_bytes: u64,
    tar_note: Option<&str>,
) -> CompareRow {
    if !tool_exists(bin) {
        return CompareRow {
            label: label.to_string(),
            kind: "competitor",
            available: false,
            compressed_bytes: None,
            ratio_pct: None,
            delta_vs_best_comp_pct: None,
            encode_ms: None,
            encode_mib_s: None,
            decode_ms: None,
            decode_mib_s: None,
            verified_sha256: None,
            note: Some("unavailable (not on PATH)".to_string()),
        };
    }
    let mut enc_cmd = Command::new(bin);
    enc_cmd.args(enc_args).arg(src_file);
    let encode_ms = match run_cmd_to_file(&mut enc_cmd, out_file) {
        Ok(ms) => ms,
        Err(e) => {
            return CompareRow {
                label: label.to_string(),
                kind: "competitor",
                available: false,
                compressed_bytes: None,
                ratio_pct: None,
                delta_vs_best_comp_pct: None,
                encode_ms: None,
                encode_mib_s: None,
                decode_ms: None,
                decode_mib_s: None,
                verified_sha256: None,
                note: Some(format!("encode failed: {}", e)),
            };
        }
    };
    let comp_bytes = fs::metadata(out_file).map(|m| m.len()).unwrap_or(0);
    let mut dec_cmd = Command::new(bin);
    dec_cmd.args(dec_args).arg(out_file);
    let decode_ms = run_cmd_discard(&mut dec_cmd).ok();
    let ratio = if raw_bytes > 0 {
        (comp_bytes as f64) * 100.0 / (raw_bytes as f64)
    } else {
        100.0
    };
    let note = tar_note.map(|s| s.to_string());
    CompareRow {
        label: label.to_string(),
        kind: "competitor",
        available: true,
        compressed_bytes: Some(comp_bytes),
        ratio_pct: Some(ratio),
        delta_vs_best_comp_pct: None,
        encode_ms: Some(encode_ms),
        encode_mib_s: Some(mib_per_sec(raw_bytes, encode_ms)),
        decode_ms,
        decode_mib_s: decode_ms.map(|ms| mib_per_sec(raw_bytes, ms)),
        verified_sha256: None,
        note,
    }
}

fn bench_zip(input: &Path, zip_path: &Path, unpack_dir: &Path, raw_bytes: u64, is_dir: bool) -> CompareRow {
    if !tool_exists("zip") {
        return CompareRow {
            label: "zip".to_string(),
            kind: "competitor",
            available: false,
            compressed_bytes: None,
            ratio_pct: None,
            delta_vs_best_comp_pct: None,
            encode_ms: None,
            encode_mib_s: None,
            decode_ms: None,
            decode_mib_s: None,
            verified_sha256: None,
            note: Some("unavailable (not on PATH)".to_string()),
        };
    }
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    let name = input.file_name().unwrap_or_else(|| std::ffi::OsStr::new("."));
    let mut cmd = Command::new("zip");
    cmd.current_dir(parent).arg("-q");
    if is_dir {
        cmd.arg("-r");
    }
    cmd.arg(zip_path).arg(name);
    let encode_ms = match run_cmd_discard(&mut cmd) {
        Ok(ms) => ms,
        Err(e) => {
            return CompareRow {
                label: "zip".to_string(),
                kind: "competitor",
                available: false,
                compressed_bytes: None,
                ratio_pct: None,
                delta_vs_best_comp_pct: None,
                encode_ms: None,
                encode_mib_s: None,
                decode_ms: None,
                decode_mib_s: None,
                verified_sha256: None,
                note: Some(format!("encode failed: {}", e)),
            };
        }
    };
    let comp_bytes = fs::metadata(zip_path).map(|m| m.len()).unwrap_or(0);
    let decode_ms = if tool_exists("unzip") {
        let _ = fs::remove_dir_all(unpack_dir);
        let _ = fs::create_dir_all(unpack_dir);
        run_cmd_discard(
            Command::new("unzip")
                .arg("-q")
                .arg("-o")
                .arg(zip_path)
                .arg("-d")
                .arg(unpack_dir),
        )
        .ok()
    } else {
        None
    };
    let ratio = if raw_bytes > 0 {
        (comp_bytes as f64) * 100.0 / (raw_bytes as f64)
    } else {
        100.0
    };
    CompareRow {
        label: "zip".to_string(),
        kind: "competitor",
        available: true,
        compressed_bytes: Some(comp_bytes),
        ratio_pct: Some(ratio),
        delta_vs_best_comp_pct: None,
        encode_ms: Some(encode_ms),
        encode_mib_s: Some(mib_per_sec(raw_bytes, encode_ms)),
        decode_ms,
        decode_mib_s: decode_ms.map(|ms| mib_per_sec(raw_bytes, ms)),
        verified_sha256: None,
        note: if decode_ms.is_none() {
            Some("unzip unavailable for decode timing".to_string())
        } else {
            None
        },
    }
}

fn bench_7z(input: &Path, archive_path: &Path, unpack_dir: &Path, raw_bytes: u64) -> CompareRow {
    if !tool_exists("7z") {
        return CompareRow {
            label: "7z".to_string(),
            kind: "competitor",
            available: false,
            compressed_bytes: None,
            ratio_pct: None,
            delta_vs_best_comp_pct: None,
            encode_ms: None,
            encode_mib_s: None,
            decode_ms: None,
            decode_mib_s: None,
            verified_sha256: None,
            note: Some("unavailable (not on PATH)".to_string()),
        };
    }
    let encode_ms = match run_cmd_discard(
        Command::new("7z").arg("a").arg("-bd").arg(archive_path).arg(input),
    ) {
        Ok(ms) => ms,
        Err(e) => {
            return CompareRow {
                label: "7z".to_string(),
                kind: "competitor",
                available: false,
                compressed_bytes: None,
                ratio_pct: None,
                delta_vs_best_comp_pct: None,
                encode_ms: None,
                encode_mib_s: None,
                decode_ms: None,
                decode_mib_s: None,
                verified_sha256: None,
                note: Some(format!("encode failed: {}", e)),
            };
        }
    };
    let comp_bytes = fs::metadata(archive_path).map(|m| m.len()).unwrap_or(0);
    let _ = fs::remove_dir_all(unpack_dir);
    let _ = fs::create_dir_all(unpack_dir);
    let decode_ms = run_cmd_discard(
        Command::new("7z")
            .arg("x")
            .arg("-bd")
            .arg("-y")
            .arg(format!("-o{}", unpack_dir.display()))
            .arg(archive_path),
    )
    .ok();
    let ratio = if raw_bytes > 0 {
        (comp_bytes as f64) * 100.0 / (raw_bytes as f64)
    } else {
        100.0
    };
    CompareRow {
        label: "7z".to_string(),
        kind: "competitor",
        available: true,
        compressed_bytes: Some(comp_bytes),
        ratio_pct: Some(ratio),
        delta_vs_best_comp_pct: None,
        encode_ms: Some(encode_ms),
        encode_mib_s: Some(mib_per_sec(raw_bytes, encode_ms)),
        decode_ms,
        decode_mib_s: decode_ms.map(|ms| mib_per_sec(raw_bytes, ms)),
        verified_sha256: None,
        note: None,
    }
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn fmt_opt_f64(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{:.prec$}", x, prec = decimals),
        None => "null".to_string(),
    }
}

pub fn run_compare(input: &Path, opts: &CompareOptions) -> Result<bool, String> {
    if !input.exists() {
        return Err(format!("input path does not exist: {}", input.display()));
    }
    let abs_input = fs::canonicalize(input).unwrap_or_else(|_| input.to_path_buf());
    let is_dir = abs_input.is_dir();
    let mut tree = InputTreeStats {
        is_dir,
        raw_bytes: 0,
        file_hashes: HashMap::new(),
    };
    collect_input_tree(&abs_input, &abs_input, &mut tree)?;

    let tmp = TempDirGuard::new("run")?;
    let mut rows: Vec<CompareRow> = Vec::new();
    let mut all_verified = true;

    // 1. Run Prism profiles
    for &profile in &opts.profiles {
        let pzm_path = tmp.path().join(format!("prism_{}.pzm", profile.name()));
        let unpack_dir = tmp.path().join(format!("unpack_{}", profile.name()));
        let pack_opts = PackOptions {
            level: profile.default_level(),
            verify_after: false,
            passphrase: None,
            parity: false,
        };
        let t_enc = Instant::now();
        let st = pack_path_with_profile(&abs_input, &pzm_path, profile, &pack_opts)?;
        let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let _ = unpack_path_with_options(
            &pzm_path,
            &unpack_dir,
            None,
            UnpackOptions { overwrite: true, ..UnpackOptions::default() },
        )?;
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        let stream_ok = verify_path_with_passphrase(&pzm_path, None).is_ok();
        let tree_ok = verify_unpacked_tree(&unpack_dir, &tree)?;
        let verified = stream_ok && tree_ok;
        if !verified {
            all_verified = false;
        }
        let ratio_pct = if tree.raw_bytes > 0 {
            (st.archive_bytes as f64) * 100.0 / (tree.raw_bytes as f64)
        } else {
            100.0
        };
        let mut note_parts = vec![format!("L{}", profile.default_level())];
        if !profile.allow_container_peel() {
            note_parts.push("direct-chunks".to_string());
        } else if st.containers_peeled > 0 {
            note_parts.push(format!("{} peeled", st.containers_peeled));
        }
        rows.push(CompareRow {
            label: format!("prism:{}", profile.name()),
            kind: "prism",
            available: true,
            compressed_bytes: Some(st.archive_bytes),
            ratio_pct: Some(ratio_pct),
            delta_vs_best_comp_pct: None,
            encode_ms: Some(encode_ms),
            encode_mib_s: Some(mib_per_sec(tree.raw_bytes, encode_ms)),
            decode_ms: Some(decode_ms),
            decode_mib_s: Some(mib_per_sec(tree.raw_bytes, decode_ms)),
            verified_sha256: Some(verified),
            note: Some(note_parts.join(", ")),
        });
        let _ = fs::remove_dir_all(&unpack_dir);
    }

    // 2. Prepare baseline input for stream compressors (tar if directory).
    let tar_path = tmp.path().join("baseline.tar");
    let (stream_src, tar_note) = if tree.is_dir {
        if tool_exists("tar") && make_tar_baseline(&abs_input, &tar_path).is_ok() {
            (Some(tar_path.as_path()), Some("via tar"))
        } else {
            (None, Some("tar unavailable for dir baseline"))
        }
    } else {
        (Some(abs_input.as_path()), None)
    };

    if let Some(src) = stream_src {
        rows.push(bench_stream_competitor(
            "gzip -6",
            "gzip",
            &["-6", "-c"],
            &["-d", "-c"],
            src,
            &tmp.path().join("out.gz"),
            tree.raw_bytes,
            tar_note,
        ));
        rows.push(bench_stream_competitor(
            "xz -6",
            "xz",
            &["-6", "-c"],
            &["-d", "-c"],
            src,
            &tmp.path().join("out.xz"),
            tree.raw_bytes,
            tar_note,
        ));
    } else {
        for label in ["gzip -6", "xz -6"] {
            rows.push(CompareRow {
                label: label.to_string(),
                kind: "competitor",
                available: false,
                compressed_bytes: None,
                ratio_pct: None,
                delta_vs_best_comp_pct: None,
                encode_ms: None,
                encode_mib_s: None,
                decode_ms: None,
                decode_mib_s: None,
                verified_sha256: None,
                note: tar_note.map(|s| s.to_string()),
            });
        }
    }

    rows.push(bench_zip(
        &abs_input,
        &tmp.path().join("out.zip"),
        &tmp.path().join("unzip_out"),
        tree.raw_bytes,
        tree.is_dir,
    ));

    if let Some(src) = stream_src {
        rows.push(bench_stream_competitor(
            "zstd",
            "zstd",
            &["-q", "-c"],
            &["-d", "-q", "-c"],
            src,
            &tmp.path().join("out.zst"),
            tree.raw_bytes,
            tar_note,
        ));
        rows.push(bench_stream_competitor(
            "lz4",
            "lz4",
            &["-q", "-c"],
            &["-d", "-q", "-c"],
            src,
            &tmp.path().join("out.lz4"),
            tree.raw_bytes,
            tar_note,
        ));
        rows.push(bench_stream_competitor(
            "brotli",
            "brotli",
            &["-c"],
            &["-d", "-c"],
            src,
            &tmp.path().join("out.br"),
            tree.raw_bytes,
            tar_note,
        ));
    } else {
        for label in ["zstd", "lz4", "brotli"] {
            rows.push(CompareRow {
                label: label.to_string(),
                kind: "competitor",
                available: false,
                compressed_bytes: None,
                ratio_pct: None,
                delta_vs_best_comp_pct: None,
                encode_ms: None,
                encode_mib_s: None,
                decode_ms: None,
                decode_mib_s: None,
                verified_sha256: None,
                note: tar_note.map(|s| s.to_string()),
            });
        }
    }

    rows.push(bench_7z(
        &abs_input,
        &tmp.path().join("out.7z"),
        &tmp.path().join("7z_out"),
        tree.raw_bytes,
    ));

    // 3. Compute Δ vs Best Competitor (negative = smaller/win, positive = larger/loss).
    let best_comp = rows
        .iter()
        .filter(|r| r.kind == "competitor" && r.available)
        .filter_map(|r| r.compressed_bytes.map(|sz| (sz, r.label.clone())))
        .min_by_key(|(sz, _)| *sz);

    if let Some((best_sz, _)) = &best_comp {
        if *best_sz > 0 {
            for r in &mut rows {
                if let Some(sz) = r.compressed_bytes {
                    r.delta_vs_best_comp_pct =
                        Some(((sz as f64) - (*best_sz as f64)) * 100.0 / (*best_sz as f64));
                }
            }
        }
    }

    let display_input = if opts.redact_paths {
        "<redacted>".to_string()
    } else {
        abs_input.display().to_string()
    };

    if opts.json {
        let mut s = String::with_capacity(2048);
        s.push_str("{\"input\":\"");
        s.push_str(&json_escape(&display_input));
        s.push_str("\",\"is_dir\":");
        s.push_str(if tree.is_dir { "true" } else { "false" });
        s.push_str(",\"redacted_paths\":");
        s.push_str(if opts.redact_paths { "true" } else { "false" });
        s.push_str(",\"raw_bytes\":");
        s.push_str(&tree.raw_bytes.to_string());
        s.push_str(",\"file_count\":");
        s.push_str(&tree.file_hashes.len().to_string());
        s.push_str(",\"best_competitor\":");
        match &best_comp {
            Some((sz, name)) => {
                s.push_str("{\"label\":\"");
                s.push_str(&json_escape(name));
                s.push_str("\",\"bytes\":");
                s.push_str(&sz.to_string());
                s.push('}');
            }
            None => s.push_str("null"),
        }
        s.push_str(",\"all_prism_verified\":");
        s.push_str(if all_verified { "true" } else { "false" });
        s.push_str(",\"results\":[");
        for (i, r) in rows.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"label\":\"");
            s.push_str(&json_escape(&r.label));
            s.push_str("\",\"kind\":\"");
            s.push_str(r.kind);
            s.push_str("\",\"available\":");
            s.push_str(if r.available { "true" } else { "false" });
            s.push_str(",\"compressed_bytes\":");
            match r.compressed_bytes {
                Some(b) => s.push_str(&b.to_string()),
                None => s.push_str("null"),
            }
            s.push_str(",\"ratio_pct\":");
            s.push_str(&fmt_opt_f64(r.ratio_pct, 2));
            s.push_str(",\"delta_vs_best_competitor_pct\":");
            s.push_str(&fmt_opt_f64(r.delta_vs_best_comp_pct, 2));
            s.push_str(",\"encode_ms\":");
            s.push_str(&fmt_opt_f64(r.encode_ms, 2));
            s.push_str(",\"encode_mib_s\":");
            s.push_str(&fmt_opt_f64(r.encode_mib_s, 2));
            s.push_str(",\"decode_ms\":");
            s.push_str(&fmt_opt_f64(r.decode_ms, 2));
            s.push_str(",\"decode_mib_s\":");
            s.push_str(&fmt_opt_f64(r.decode_mib_s, 2));
            s.push_str(",\"verified_sha256\":");
            match r.verified_sha256 {
                Some(v) => s.push_str(if v { "true" } else { "false" }),
                None => s.push_str("null"),
            }
            s.push_str(",\"note\":");
            match &r.note {
                Some(n) => {
                    s.push('"');
                    s.push_str(&json_escape(n));
                    s.push('"');
                }
                None => s.push_str("null"),
            }
            s.push('}');
        }
        s.push_str("]}");
        println!("{}", s);
    } else {
        println!(
            "Prism Compare: {} ({} B across {} entries{})",
            display_input,
            tree.raw_bytes,
            tree.file_hashes.len(),
            if let Some((sz, ref name)) = best_comp {
                format!("; best competitor: {} at {} B", name, sz)
            } else {
                String::new()
            }
        );
        println!(
            "{:<16} {:>12} {:>9} {:>16} {:>18} {:>18} {:>8}  {}",
            "Format/Profile",
            "Size (B)",
            "Ratio %",
            "Delta vs Best",
            "Encode (ms|MiB/s)",
            "Decode (ms|MiB/s)",
            "SHA-256",
            "Notes"
        );
        println!("{}", "-".repeat(118));
        for r in &rows {
            if !r.available {
                println!(
                    "{:<16} {:>12} {:>9} {:>16} {:>18} {:>18} {:>8}  {}",
                    r.label,
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    r.note.as_deref().unwrap_or("unavailable")
                );
                continue;
            }
            let sz_s = r.compressed_bytes.map(|b| b.to_string()).unwrap_or_else(|| "-".into());
            let ratio_s = r.ratio_pct.map(|p| format!("{:.2}%", p)).unwrap_or_else(|| "-".into());
            let delta_s = match r.delta_vs_best_comp_pct {
                Some(d) if d.abs() < 0.005 => "0.0% (tie)".to_string(),
                Some(d) if d < 0.0 => format!("{:.1}% (win)", d),
                Some(d) => format!("+{:.1}% (loss)", d),
                None => "-".to_string(),
            };
            let enc_s = match (r.encode_ms, r.encode_mib_s) {
                (Some(ms), Some(mb)) => format!("{:>6.1}ms | {:>5.1}", ms, mb),
                _ => "-".to_string(),
            };
            let dec_s = match (r.decode_ms, r.decode_mib_s) {
                (Some(ms), Some(mb)) => format!("{:>6.1}ms | {:>5.1}", ms, mb),
                _ => "-".to_string(),
            };
            let ver_s = match r.verified_sha256 {
                Some(true) => "OK",
                Some(false) => "FAIL",
                None => "n/a",
            };
            println!(
                "{:<16} {:>12} {:>9} {:>16} {:>18} {:>18} {:>8}  {}",
                r.label,
                sz_s,
                ratio_s,
                delta_s,
                enc_s,
                dec_s,
                ver_s,
                r.note.as_deref().unwrap_or("")
            );
        }
        // Keep compiler from complaining about hex_sha256 import if unused.
        let _ = hex_sha256;
    }

    Ok(all_verified)
}
