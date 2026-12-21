#![forbid(unsafe_code)]

mod compare;
mod search_cmd;
mod serve;
mod stream_cmd;
mod vault_cmd;

use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process;
use std::time::Instant;

use prism_archive::{
    export_archive_to_path, inspect_path_json_with_passphrase, pack_path_full,
    pack_path_with_max_config, pack_path_with_profile, unpack_path_with_options,
    verify_path_with_limits, ExportFormat, FilePathLookup, FileRangeRead, MaxHooks, MaxPackConfig,
    PackOptions, PackProfile, ResourceLimits, StreamArchiveReader, StreamClass, UnpackOptions,
};
use prism_isa::{hex_sha256, PZM_FLAG_ENCRYPTED, PZM_FLAG_PARITY};

pub(crate) const EXIT_OK: i32 = 0;
pub(crate) const EXIT_DATA_ERROR: i32 = 1;
pub(crate) const EXIT_USAGE_ERROR: i32 = 2;

fn print_usage() {
    eprintln!(
        "Prism (.pzm) v{} — Zero-Wasm 21-Opcode Structural Dataflow & Post-Peel Canonical Archiver\n\
         Usage:\n\
         \x20 prism --version\n\
         \x20 prism pack <input_path> <output.pzm> [--profile fast|balanced|dense|seekable|max | --level 1..9] [--work-budget N] [--time-budget SECS] [--max-ram MIB] [--enable-cm-max] [--strict-mac-meta] [--ablate LIST] [--password-env VAR | --password <pass>] [--parity] [--verify]\n\
         \x20 prism unpack <archive.pzm> <output_dir> [--overwrite | --no-overwrite] [--allow-collisions] [--allow-high-expansion] [--password-env VAR | --password <pass>]\n\
         \x20 prism cat <archive.pzm> <entry_path> [-o <output_file>] [--range <start>:<len>|<start>-<end>] [--strict] [--password-env VAR | --password <pass>]\n\
         \x20 prism inspect <archive.pzm> [--json] [--password-env VAR | --password <pass>]\n\
         \x20 prism verify <archive.pzm> [--allow-high-expansion] [--password-env VAR | --password <pass>]\n\
         \x20 prism serve <archive.pzm> [--addr 127.0.0.1:7960] [--once N] [--strict-range] [--password-env VAR | --password <pass>]\n\
         \x20 prism export <archive.pzm> <output.tar|output.zip> [--format tar|zip] [--password-env VAR | --password <pass>]\n\
         \x20 prism compare <input_path> [--profile <p> | --profiles p1,p2,...] [--json] [--redact-paths]\n\
         \x20 prism compress [<input>|-] [<output.pzs>|-] [-1..-9 | --level N] [--threads N] [--block-log 16..26] [-c] [-f]\n\
         \x20 prism compress --lzx [<input>|-] [<output.pzs>|-] [-1..-22 | --level N] [--threads N] [-c] [-f]\n\
         \x20   Experimental PZS v3, no checksum, whole frame in memory (1 GiB raw, 1025 MiB encoded).\n\
         \x20   LZX encoding uses one thread by default (0 = all cores).\n\
         \x20 prism compress (--text | --table | --raster) [<input>|-] [<output.pzs>|-] [-c] [-f]\n\
         \x20   Experimental single-thread presets for text (v4), tables (v5) and PGM/PPM/BMP (v6).\n\
         \x20   These buffer whole frames (1 GiB raw, 2 GiB encoded) and can fall back to v3.\n\
         \x20 prism compress (--v7 | --ultra) [<input>|-] [<output.pzs>|-] [-1..-22 | --level N] [-c] [-f]\n\
         \x20   PZS v7 auto-routed stream codec with CRC32C checksum (--v7 = fast L3, --ultra = dense L9).\n\
         \x20 prism decompress [<input.pzs>|-] [<output>|-] [-c] [-f]\n\
         \x20   Automatically detects PZS v1, v3, v4, v5, v6 and v7.\n\
         \x20 prism query <file.pzs> (--cols c0,c1,... | --count | --agg op:col | --numeric f64|i32) [--where expr] [--min n] [--max n]\n\
         \x20   Zero-full-decompression query on PZS v7 TableV2 (op=sum_i64|min_i64|max_i64|sum_f64|min_f64|max_f64) and NumericVec.\n\
         \x20 prism vault init <vault_dir> [--chunk-kb <avg>]\n\
         \x20 prism vault snapshot <vault_dir> <input_dir> [--label <label>] [--legacy-meta] [--json]\n\
         \x20 prism vault list <vault_dir> [--json]\n\
         \x20 prism vault stats <vault_dir> [--json]\n\
         \x20 prism vault restore <vault_dir> <snapshot_id|HEAD> <dest_dir>\n\
         \x20 prism vault restore-file <vault_dir> <snapshot_id|HEAD> <rel_path> <dest_file>\n\
         \x20 prism vault verify <vault_dir> [snapshot_id|HEAD] [--json]\n\
         \x20 prism vault export <vault_dir> <snapshot_id|HEAD> <output.pzm>\n\
         \x20 prism vault pin <vault_dir> <snapshot_id|HEAD> [--reason <text>]\n\
         \x20 prism vault unpin <vault_dir> <snapshot_id>\n\
         \x20 prism vault pins <vault_dir> [--json]\n\
         \x20 prism vault gc <vault_dir> [--apply] [--quarantine <dir>] [--json]\n\
         \x20 prism vault compact <vault_dir> [--apply] [--json]\n\
         \x20 prism vault rebuild-index <vault_dir> [--json]\n\
         \x20 prism vault inspect <dir> [--json]\n\
         \x20 prism vault drive <mount_dir> <subcmd> [...]\n\
         \x20 prism search index <input> <output.psfm> [--block-kb N] [--json]\n\
         \x20 prism search count <file.psfm> <pattern> [--phrase|--wildcard|--regex] [--json]\n\
         \x20 prism search locate <file.psfm> <pattern> [--context N] [--limit N] [--json]\n\
         \x20 prism search vault <vault_dir> <query> [--mode trigram|fm] [--rev HEAD|all|ID] [--history] [--key-file <path>] [--json]\n\
         \x20 prism search compute <file.pzs> (--count | --group-by <col> --agg op:col | --top-k N:<col> [--num] | --stats <col>) [--where col=val] [--json]\n\
         \x20 prism search doc pack <input> <output.psdc> [--level 3|9] [--json]\n\
         \x20 prism search doc info|spans|restore <file.psdc> [-o <out>] [--json]\n\
         Passwords: prefer --password-env VAR or the PRISM_PASSPHRASE environment variable;\n\\
         --password is discouraged because it is visible in process listings.",
        env!("CARGO_PKG_VERSION")
    );
}

pub(crate) fn usage_error(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    print_usage();
    process::exit(EXIT_USAGE_ERROR);
}

pub(crate) fn data_error(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    process::exit(EXIT_DATA_ERROR);
}

/// Failure to resolve a passphrase from command-line flags / environment.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PassphraseError {
    /// A password flag was given without a value (usage error, exit 2).
    Usage(String),
    /// `--password-env` named an unset environment variable (exit 1).
    MissingEnvVar(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedPassphrase {
    value: Option<String>,
    saw_password_flag: bool,
}

/// Pure core of passphrase resolution, with the environment lookup injected
/// so it can be unit-tested without mutating process-global env vars.
///
/// Precedence: `--password-env VAR` (value of env var `VAR`) >
/// `--password`/`-p` value > `PRISM_PASSPHRASE` env var > `None`.
/// `--flag=value` spellings are accepted for both long flags. A password
/// flag at the end of `args[start..]` with no following value is a usage
/// error. Values are skipped correctly so a value that happens to look
/// like a flag is not re-interpreted as one.
fn resolve_passphrase_with_env<F>(
    args: &[String],
    start_idx: usize,
    mut getenv: F,
) -> Result<ResolvedPassphrase, PassphraseError>
where
    F: FnMut(&str) -> Option<String>,
{
    let mut password: Option<String> = None;
    let mut password_env: Option<String> = None;
    let mut saw_password_flag = false;
    let mut i = start_idx;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--password" || arg == "-p" {
            saw_password_flag = true;
            match args.get(i + 1) {
                Some(v) => {
                    password = Some(v.clone());
                    i += 2;
                    continue;
                }
                None => {
                    return Err(PassphraseError::Usage(format!("missing value for {}", arg)));
                }
            }
        } else if arg == "--password-env" {
            match args.get(i + 1) {
                Some(v) => {
                    password_env = Some(v.clone());
                    i += 2;
                    continue;
                }
                None => {
                    return Err(PassphraseError::Usage(
                        "missing value for --password-env".to_string(),
                    ));
                }
            }
        } else if let Some(v) = arg.strip_prefix("--password-env=") {
            if v.is_empty() {
                return Err(PassphraseError::Usage(
                    "--password-env requires a variable name".to_string(),
                ));
            }
            password_env = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--password=") {
            saw_password_flag = true;
            password = Some(v.to_string());
        }
        i += 1;
    }
    let value = if let Some(var) = &password_env {
        match getenv(var) {
            Some(v) => Some(v),
            None => {
                return Err(PassphraseError::MissingEnvVar(format!(
                    "--password-env: environment variable {} is not set",
                    var
                )));
            }
        }
    } else if password.is_some() {
        password
    } else {
        getenv("PRISM_PASSPHRASE")
    };
    Ok(ResolvedPassphrase {
        value,
        saw_password_flag,
    })
}

/// Shared passphrase extraction for every subcommand. Prints the
/// `--password` visibility warning exactly once when the flag is used
/// (each invocation calls this once). Missing flag values exit 2; a
/// `--password-env` naming an unset variable exits 1.
fn extract_passphrase(args: &[String], start_idx: usize) -> Option<String> {
    match resolve_passphrase_with_env(args, start_idx, |name| env::var(name).ok()) {
        Ok(resolved) => {
            if resolved.saw_password_flag {
                eprintln!(
                    "warning: --password is visible in process listings; prefer --password-env or PRISM_PASSPHRASE"
                );
            }
            resolved.value
        }
        Err(PassphraseError::Usage(msg)) => usage_error(&msg),
        Err(PassphraseError::MissingEnvVar(msg)) => data_error(&msg),
    }
}

/// Strict `--level` parsing: only integers in `1..=9` are accepted.
/// `0`, values above 9, and non-numeric input are errors (no silent
/// defaulting or clamping).
fn parse_level(spec: &str) -> Result<u8, String> {
    let level: u8 = spec.trim().parse().map_err(|_| {
        format!(
            "invalid --level value '{}': expected an integer in 1..9",
            spec
        )
    })?;
    if !(1..=9).contains(&level) {
        return Err(format!(
            "invalid --level value '{}': expected an integer in 1..9",
            spec
        ));
    }
    Ok(level)
}

/// Parses a `cat --range` spec into `(start, len)`.
///
/// Accepted forms:
/// - `START:LEN` — `LEN` bytes starting at `START` (`prism cat`'s primary form).
/// - `START-END` — inclusive end offset, converted to a length.
///
/// Both parts must be non-negative decimal integers; the pieces are
/// trimmed of surrounding whitespace. EOF clamping is left to the
/// archive reader (like `pread`), so `START` beyond EOF is a data
/// error at read time, not a parse error here.
fn parse_range_spec(spec: &str) -> Result<(u64, u64), String> {
    let err = || {
        format!(
            "invalid --range value '{}': expected <start>:<len> or <start>-<end>",
            spec
        )
    };
    let parse_u64 = |s: &str| -> Result<u64, String> {
        let s = s.trim();
        if s.is_empty() {
            return Err(err());
        }
        s.parse::<u64>().map_err(|_| err())
    };
    if let Some((start, len)) = spec.split_once(':') {
        // A second ':' would land in `len` and fail u64 parsing.
        let start = parse_u64(start)?;
        let len = parse_u64(len)?;
        return Ok((start, len));
    }
    if let Some((start, end)) = spec.split_once('-') {
        let start = parse_u64(start)?;
        let end = parse_u64(end)?;
        if end < start {
            return Err(err());
        }
        let len = end
            .checked_sub(start)
            .and_then(|d| d.checked_add(1))
            .ok_or_else(err)?;
        return Ok((start, len));
    }
    Err(err())
}

/// Splits `--flag=value` into (`--flag`, `value`); plain flags yield
/// (`flag`, `None`).
pub(crate) fn split_flag_value(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((name, value)) if name.starts_with("--") => (name, Some(value)),
        _ => (arg, None),
    }
}

/// Returns the value of a flag at `args[i]`, accepting either the next
/// argument or the `--flag=value` form already captured in `inline`.
/// Missing values are usage errors (exit 2).
pub(crate) fn flag_value<'a>(args: &'a [String], i: usize, name: &str, inline: Option<&'a str>) -> String {
    if let Some(v) = inline {
        return v.to_string();
    }
    match args.get(i + 1) {
        Some(v) => v.clone(),
        None => usage_error(&format!("missing value for {}", name)),
    }
}

fn sha_prefix12(sha: &[u8; 32]) -> String {
    let hex = hex_sha256(sha);
    match hex.get(..12) {
        Some(prefix) => prefix.to_string(),
        None => hex,
    }
}

fn parse_profile(spec: &str) -> Result<PackProfile, String> {
    PackProfile::from_name(spec).ok_or_else(|| {
        format!(
            "invalid --profile value '{}': expected one of fast, balanced, dense, seekable, max",
            spec
        )
    })
}

fn resolve_pack_mode(
    profile: Option<PackProfile>,
    explicit_level: Option<u8>,
) -> Result<(Option<PackProfile>, u8), String> {
    match (profile, explicit_level) {
        (Some(p), Some(l)) if l != p.default_level() => Err(format!(
            "conflicting flags: --profile {} (level {}) conflicts with --level {}",
            p.name(),
            p.default_level(),
            l
        )),
        (Some(p), _) => Ok((Some(p), p.default_level())),
        (None, Some(l)) => Ok((None, l)),
        (None, None) => Ok((Some(PackProfile::Balanced), PackProfile::Balanced.default_level())),
    }
}

/// Parses a comma-separated list of profile names (`fast,seekable`).
fn parse_profile_list(spec: &str) -> Result<Vec<PackProfile>, String> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = parse_profile(part)?;
        if !out.contains(&p) {
            out.push(p);
        }
    }
    if out.is_empty() {
        return Err("empty --profiles list".to_string());
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(EXIT_USAGE_ERROR);
    }

    match args[0].as_str() {
        "--version" | "-V" | "version" => {
            println!("prism {} (PZM v1)", env!("CARGO_PKG_VERSION"));
        }
        "--help" | "-h" | "help" => {
            print_usage();
        }
        "compress" => stream_cmd::cmd_compress(&args[1..]),
        "decompress" | "d" => stream_cmd::cmd_decompress(&args[1..]),
        "query" => cmd_query(&args[1..]),
        "pack" => {
            if args.len() < 3 {
                usage_error("pack requires <input_path> <output.pzm>");
            }
            let input = Path::new(&args[1]);
            let output = Path::new(&args[2]);
            let mut opts = PackOptions {
                level: 6,
                verify_after: false,
                passphrase: None,
                parity: false,
            };
            let mut profile_arg: Option<PackProfile> = None;
            let mut explicit_level: Option<u8> = None;
            let mut max_cfg = MaxPackConfig::default();
            let mut has_max_flag = false;
            let mut strict_mac_meta = false;
            let mut i = 3;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--profile" => {
                        let val = flag_value(&args, i, "--profile", inline);
                        profile_arg = Some(match parse_profile(&val) {
                            Ok(p) => p,
                            Err(e) => usage_error(&e),
                        });
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--work-budget" => {
                        let val = flag_value(&args, i, "--work-budget", inline);
                        max_cfg.work_budget = match val.parse::<u32>() {
                            Ok(n) if n > 0 => n,
                            _ => usage_error(&format!("invalid --work-budget '{val}': expected positive integer")),
                        };
                        has_max_flag = true;
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--time-budget" => {
                        let val = flag_value(&args, i, "--time-budget", inline);
                        max_cfg.time_budget_secs = Some(match val.parse::<f64>() {
                            Ok(s) if s.is_finite() && s >= 0.0 => s,
                            _ => usage_error(&format!("invalid --time-budget '{val}': expected non-negative seconds")),
                        });
                        has_max_flag = true;
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--max-ram" => {
                        let val = flag_value(&args, i, "--max-ram", inline);
                        max_cfg.max_ram_mib = match val.parse::<usize>() {
                            Ok(m) if (1..=128).contains(&m) => m,
                            _ => usage_error(&format!("invalid --max-ram '{val}': expected 1..=128 MiB")),
                        };
                        has_max_flag = true;
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--enable-cm-max" => {
                        if inline.is_some() {
                            usage_error("--enable-cm-max does not take a value");
                        }
                        max_cfg.enable_cm_max = true;
                        has_max_flag = true;
                    }
                    "--strict-mac-meta" => {
                        if inline.is_some() {
                            usage_error("--strict-mac-meta does not take a value");
                        }
                        strict_mac_meta = true;
                    }
                    "--ablate" => {
                        let val = flag_value(&args, i, "--ablate", inline);
                        for raw_tok in val.split(',') {
                            let tok = raw_tok.trim().to_ascii_lowercase();
                            match tok.as_str() {
                                "no-c03" => max_cfg.enable_c03 = false,
                                "no-c03-tree" => max_cfg.enable_c03_tree = false,
                                "no-ccst" => max_cfg.enable_ccst = false,
                                "no-ccst-vl" => max_cfg.enable_ccst_vl = false,
                                "no-page-ccst" => max_cfg.enable_page_ccst = false,
                                "no-bcj-bwt" => max_cfg.enable_bcj_bwt = false,
                                "no-cm-max" => max_cfg.enable_cm_max = false,
                                "no-peel" => max_cfg.enable_peel = false,
                                "" => usage_error(&format!("empty token in --ablate '{val}'")),
                                _ => usage_error(&format!(
                                    "unknown --ablate flag '{tok}': expected comma-separated no-c03,no-c03-tree,no-ccst,no-ccst-vl,no-page-ccst,no-bcj-bwt,no-cm-max,no-peel"
                                )),
                            }
                        }
                        has_max_flag = true;
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--level" | "-l" => {
                        let val = flag_value(&args, i, "--level", inline);
                        let lvl = match parse_level(&val) {
                            Ok(l) => l,
                            Err(e) => usage_error(&e),
                        };
                        explicit_level = Some(lvl);
                        opts.level = lvl;
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--password" | "-p" | "--password-env" => {
                        // Value presence is checked here (exit 2 if
                        // missing); precedence + warning + env lookup
                        // are resolved once via extract_passphrase below.
                        let _ = flag_value(&args, i, name, inline);
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--parity" => {
                        if inline.is_some() {
                            usage_error("--parity does not take a value");
                        }
                        opts.parity = true;
                    }
                    "--verify" => {
                        if inline.is_some() {
                            usage_error("--verify does not take a value");
                        }
                        opts.verify_after = true;
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for pack: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for pack: {}", other));
                    }
                }
                i += 1;
            }
            let (resolved_profile, resolved_level) =
                match resolve_pack_mode(profile_arg, explicit_level) {
                    Ok(pair) => pair,
                    Err(e) => usage_error(&e),
                };
            opts.level = resolved_level;
            opts.passphrase = extract_passphrase(&args, 3);
            let t0 = Instant::now();
            if has_max_flag && resolved_profile != Some(PackProfile::Max) {
                usage_error("--work-budget/--time-budget/--max-ram/--enable-cm-max/--ablate require --profile max");
            }
            if strict_mac_meta {
                if let Err(e) = prism_archive::check_strict_mac_meta(input) {
                    eprintln!("error: {e}");
                    process::exit(EXIT_DATA_ERROR);
                }
            }
            let pack_res = match resolved_profile {
                Some(PackProfile::Max) => {
                    pack_path_with_max_config(input, output, &opts, &max_cfg, &MaxHooks::default())
                }
                Some(p) => pack_path_with_profile(input, output, p, &opts),
                None => pack_path_full(input, output, &opts),
            };
            match pack_res {
                Ok(st) => {
                    let secs = t0.elapsed().as_secs_f64();
                    let mb_s = (st.raw_input_bytes as f64 / (1024.0 * 1024.0)) / secs.max(1e-6);
                    let ratio = if st.archive_bytes > 0 {
                        (st.raw_input_bytes as f64) / (st.archive_bytes as f64)
                    } else {
                        1.0
                    };
                    let pct = if st.raw_input_bytes > 0 {
                        (st.archive_bytes as f64) * 100.0 / (st.raw_input_bytes as f64)
                    } else {
                        100.0
                    };
                    let profile_desc = match resolved_profile {
                        Some(p) => format!(
                            "{} (level {}, cluster target {} KiB{})",
                            p.name(),
                            p.default_level(),
                            p.cluster_target() / 1024,
                            if !p.allow_container_peel() {
                                ", direct-chunks"
                            } else {
                                ""
                            }
                        ),
                        None => format!(
                            "custom (level {}, cluster target {} KiB)",
                            resolved_level,
                            if resolved_level >= 6 {
                                prism_archive::CLUSTER_TARGET_DEEP / 1024
                            } else {
                                prism_archive::CLUSTER_TARGET_FAST / 1024
                            }
                        ),
                    };
                    println!(
                        "Packed {} files ({} containers peeled: {} PDF Flate streams, {} Spatial-DCT JPEGs) in {:.3}s ({:.1} MiB/s)",
                        st.files_packed, st.containers_peeled, st.pdf_streams_peeled, st.jpegs_peeled, secs, mb_s
                    );
                    println!("  Profile: {}", profile_desc);
                    println!(
                        "  Input: {} B -> Prism .pzm v1.0: {} B ({:.2}% of original, {:.2}x ratio{}{})",
                        st.raw_input_bytes,
                        st.archive_bytes,
                        pct,
                        ratio,
                        if st.encrypted { ", ChaCha20-Poly1305 AEAD" } else { "" },
                        if st.has_parity { ", XOR Self-Healing Parity" } else { "" }
                    );
                    println!(
                        "  Post-Peel Canonical Pool: {} B expanded, {} B saved via FastCDC ({} unique chunks across {} clusters)",
                        st.canonical_expanded_bytes,
                        st.dedup_saved_bytes,
                        st.unique_chunks,
                        st.clusters_created
                    );
                }
                Err(e) => {
                    eprintln!("prism pack failed: {}", e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
        "unpack" => {
            if args.len() < 3 {
                usage_error("unpack requires <archive.pzm> <output_dir>");
            }
            let mut unpack_opts = UnpackOptions::default();
            let mut i = 3;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--overwrite" => {
                        if inline.is_some() {
                            usage_error("--overwrite does not take a value");
                        }
                        unpack_opts.overwrite = true;
                    }
                    "--no-overwrite" => {
                        if inline.is_some() {
                            usage_error("--no-overwrite does not take a value");
                        }
                        unpack_opts.overwrite = false;
                    }
                    "--allow-collisions" => {
                        if inline.is_some() {
                            usage_error("--allow-collisions does not take a value");
                        }
                        unpack_opts.allow_collisions = true;
                    }
                    "--allow-high-expansion" => {
                        if inline.is_some() {
                            usage_error("--allow-high-expansion does not take a value");
                        }
                        unpack_opts.allow_high_expansion = true;
                    }
                    "--password" | "-p" | "--password-env" => {
                        if inline.is_none() {
                            let _ = flag_value(&args, i, name, None);
                            i += 1;
                        }
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for unpack: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for unpack: {}", other));
                    }
                }
                i += 1;
            }
            let pass = extract_passphrase(&args, 3);
            let t0 = Instant::now();
            match unpack_path_with_options(
                Path::new(&args[1]),
                Path::new(&args[2]),
                pass.as_deref().map(|s| s.as_bytes()),
                unpack_opts,
            ) {
                Ok(report) => {
                    println!(
                        "Unpacked & verified {} files (100% SHA-256 match) in {:.3}s",
                        report.files_unpacked,
                        t0.elapsed().as_secs_f64()
                    );
                    if !report.case_collisions.is_empty() || !report.unicode_collisions.is_empty() {
                        eprintln!(
                            "warning: path fidelity report — {} case-insensitive collision(s), {} Unicode normalization collision(s):",
                            report.case_collisions.len(),
                            report.unicode_collisions.len()
                        );
                        for (a, b) in &report.case_collisions {
                            eprintln!("  [case] {:?} <-> {:?}", a, b);
                        }
                        for (a, b) in &report.unicode_collisions {
                            eprintln!("  [unicode] {:?} <-> {:?}", a, b);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("prism unpack failed: {}", e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
        "cat" => {
            if args.len() < 3 {
                usage_error("cat requires <archive.pzm> <entry_path>");
            }
            let target = &args[2];
            let mut out_file: Option<String> = None;
            let mut range: Option<(u64, u64)> = None;
            let mut strict = false;
            let mut i = 3;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "-o" => {
                        out_file = Some(flag_value(&args, i, "-o", inline));
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--range" => {
                        let val = flag_value(&args, i, "--range", inline);
                        range = Some(match parse_range_spec(&val) {
                            Ok(r) => r,
                            Err(e) => usage_error(&e),
                        });
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--strict" => {
                        if inline.is_some() {
                            usage_error("--strict does not take a value");
                        }
                        strict = true;
                    }
                    "--password" | "-p" | "--password-env" => {
                        if inline.is_none() {
                            let _ = flag_value(&args, i, name, None);
                            i += 1;
                        }
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for cat: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for cat: {}", other));
                    }
                }
                i += 1;
            }
            if strict && range.is_none() {
                usage_error("--strict requires --range <start>:<len>");
            }
            let pass = extract_passphrase(&args, 3);
            let t0 = Instant::now();
            let mut reader = match StreamArchiveReader::open_with_passphrase(
                Path::new(&args[1]),
                pass.as_deref().map(|s| s.as_bytes()),
            ) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("cat: failed to open archive: {}", e);
                    process::exit(EXIT_DATA_ERROR);
                }
            };
            let idx = match <StreamArchiveReader as FilePathLookup>::file_index_by_path(
                &reader, target,
            ) {
                Some(idx) => idx,
                None => {
                    eprintln!("cat: entry not found in archive: {}", target);
                    process::exit(EXIT_DATA_ERROR);
                }
            };

            run_cat(&mut reader, idx, target, range, strict, out_file.as_deref(), &t0);
        }
        "inspect" => {
            if args.len() < 2 {
                usage_error("inspect requires <archive.pzm>");
            }
            let p = Path::new(&args[1]);
            let mut json_mode = false;
            let mut i = 2;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--json" => {
                        if inline.is_some() {
                            usage_error("--json does not take a value");
                        }
                        json_mode = true;
                    }
                    "--password" | "-p" | "--password-env" => {
                        if inline.is_none() {
                            let _ = flag_value(&args, i, name, None);
                            i += 1;
                        }
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for inspect: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for inspect: {}", other));
                    }
                }
                i += 1;
            }
            let pass = extract_passphrase(&args, 2);
            if json_mode {
                match inspect_path_json_with_passphrase(p, pass.as_deref().map(|s| s.as_bytes())) {
                    Ok(j) => println!("{}", j),
                    Err(e) => {
                        eprintln!("inspect failed: {}", e);
                        process::exit(EXIT_DATA_ERROR);
                    }
                }
            } else {
                let mut reader = match StreamArchiveReader::open_with_passphrase(
                    p,
                    pass.as_deref().map(|s| s.as_bytes()),
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("inspect failed: {}", e);
                        process::exit(EXIT_DATA_ERROR);
                    }
                };
                println!(
                    "Prism Archive (.pzm v1.0): {} B ({} files, {} chunks, {} Micro-Solid Clusters{}{})",
                    reader.archive_len,
                    reader.index.files.len(),
                    reader.index.chunks.len(),
                    reader.index.clusters.len(),
                    if (reader.flags & PZM_FLAG_ENCRYPTED) != 0 { ", AEAD Encrypted" } else { "" },
                    if (reader.flags & PZM_FLAG_PARITY) != 0 { ", Parity Protected" } else { "" }
                );
                println!("\nClusters (Zero-Wasm 20-Opcode Acyclic DAGs):");
                let n_cl = reader.index.clusters.len();
                for cid in 0..n_cl {
                    let cd = reader.index.clusters[cid];
                    let (node_count, pipeline) = match reader.inspect_cluster_pipeline(cid) {
                        Ok(r) => r,
                        Err(e) => {
                            eprintln!("inspect failed: {}", e);
                            process::exit(EXIT_DATA_ERROR);
                        }
                    };
                    let cls = StreamClass::from_u8(cd.stream_class);
                    println!(
                        "  [Cluster {:02}] {:<20} {:>9} B -> {:>8} B ({:>2} nodes) | {}",
                        cid,
                        cls.name(),
                        cd.uncompressed_len,
                        cd.compressed_len,
                        node_count,
                        pipeline
                    );
                }
                println!("\nFiles:");
                for f in &reader.index.files {
                    println!(
                        "  {:>10} B  {:<18}  {}..  {}",
                        f.original_size,
                        f.formula.label(),
                        sha_prefix12(&f.sha256),
                        f.path
                    );
                }
            }
        }
        "verify" => {
            if args.len() < 2 {
                usage_error("verify requires <archive.pzm>");
            }
            let mut allow_high_expansion = false;
            let mut i = 2;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--allow-high-expansion" => {
                        if inline.is_some() {
                            usage_error("--allow-high-expansion does not take a value");
                        }
                        allow_high_expansion = true;
                    }
                    "--password" | "-p" | "--password-env" => {
                        if inline.is_none() {
                            let _ = flag_value(&args, i, name, None);
                            i += 1;
                        }
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for verify: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for verify: {}", other));
                    }
                }
                i += 1;
            }
            let pass = extract_passphrase(&args, 2);
            let mut limits = ResourceLimits::default();
            if allow_high_expansion {
                limits.max_expansion_ratio = 0;
            }
            let t0 = Instant::now();
            match verify_path_with_limits(
                Path::new(&args[1]),
                pass.as_deref().map(|s| s.as_bytes()),
                limits,
            ) {
                Ok((n, healed)) => {
                    println!(
                        "OK: Verified {} files via bounded-RAM streaming reader (all CRC32s + 256-bit SHA-256s matched in {:.3}s{})",
                        n,
                        t0.elapsed().as_secs_f64(),
                        if healed > 0 {
                            format!(", auto-healed {} damaged cluster(s) via XOR parity!", healed)
                        } else {
                            String::new()
                        }
                    );
                }
                Err(e) => {
                    eprintln!("VERIFY FAILED: {}", e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
        "serve" => {
            if args.len() < 2 {
                usage_error("serve requires <archive.pzm>");
            }
            let mut addr = "127.0.0.1:7960".to_string();
            let mut max_reqs: Option<usize> = None;
            let mut strict_range = false;
            let mut i = 2;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--addr" => {
                        addr = flag_value(&args, i, "--addr", inline);
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--once" => {
                        let val = flag_value(&args, i, "--once", inline);
                        max_reqs = Some(match val.parse::<usize>() {
                            Ok(n) => n,
                            Err(_) => usage_error(&format!(
                                "invalid --once value '{}': expected a non-negative integer",
                                val
                            )),
                        });
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--strict-range" => {
                        if inline.is_some() {
                            usage_error("--strict-range does not take a value");
                        }
                        strict_range = true;
                    }
                    "--password" | "-p" | "--password-env" => {
                        if inline.is_none() {
                            let _ = flag_value(&args, i, name, None);
                            i += 1;
                        }
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for serve: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for serve: {}", other));
                    }
                }
                i += 1;
            }
            let pass = extract_passphrase(&args, 2);
            if let Err(e) = serve::serve_archive_with_options(
                Path::new(&args[1]),
                &addr,
                max_reqs,
                pass.as_deref().map(|s| s.as_bytes()),
                strict_range,
            ) {
                eprintln!("prism serve failed: {}", e);
                process::exit(EXIT_DATA_ERROR);
            }
        }
        "export" => {
            if args.len() < 3 {
                usage_error("export requires <archive.pzm> <output.tar|output.zip>");
            }
            let pzm_path = Path::new(&args[1]);
            let out_path = Path::new(&args[2]);
            let mut format_override: Option<ExportFormat> = None;
            let mut i = 3;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--format" | "-f" => {
                        let val = flag_value(&args, i, "--format", inline);
                        format_override = Some(match ExportFormat::from_name(&val) {
                            Some(fmt) => fmt,
                            None => usage_error(&format!(
                                "invalid --format value '{}': expected tar or zip",
                                val
                            )),
                        });
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--password" | "-p" | "--password-env" => {
                        let _ = flag_value(&args, i, name, inline);
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for export: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for export: {}", other));
                    }
                }
                i += 1;
            }
            let format = match format_override.or_else(|| ExportFormat::from_path(out_path)) {
                Some(fmt) => fmt,
                None => usage_error(&format!(
                    "unknown export format for '{}': use a .tar or .zip extension or pass --format tar|zip",
                    out_path.display()
                )),
            };
            let pass = extract_passphrase(&args, 3);
            let t0 = Instant::now();
            match export_archive_to_path(
                pzm_path,
                out_path,
                format,
                pass.as_deref().map(|s| s.as_bytes()),
            ) {
                Ok(st) => {
                    println!(
                        "Exported {} entries ({} files, {} dirs, {} symlinks) to {} ({}, {} B) in {:.3}s",
                        st.entries_exported,
                        st.files_exported,
                        st.dirs_exported,
                        st.symlinks_exported,
                        out_path.display(),
                        st.format.name(),
                        st.bytes_written,
                        t0.elapsed().as_secs_f64()
                    );
                    for w in &st.warnings {
                        eprintln!("warning: {}", w);
                    }
                }
                Err(e) => {
                    eprintln!("prism export failed: {}", e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
        "compare" => {
            if args.len() < 2 {
                usage_error("compare requires <input_path>");
            }
            let input = Path::new(&args[1]);
            let mut profiles: Vec<PackProfile> = Vec::new();
            let mut json_mode = false;
            let mut redact_paths = false;
            let mut i = 2;
            while i < args.len() {
                let (name, inline) = split_flag_value(&args[i]);
                match name {
                    "--profile" => {
                        let val = flag_value(&args, i, "--profile", inline);
                        let p = match parse_profile(&val) {
                            Ok(p) => p,
                            Err(e) => usage_error(&e),
                        };
                        if !profiles.contains(&p) {
                            profiles.push(p);
                        }
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--profiles" => {
                        let val = flag_value(&args, i, "--profiles", inline);
                        let list = match parse_profile_list(&val) {
                            Ok(l) => l,
                            Err(e) => usage_error(&e),
                        };
                        for p in list {
                            if !profiles.contains(&p) {
                                profiles.push(p);
                            }
                        }
                        if inline.is_none() {
                            i += 1;
                        }
                    }
                    "--json" => {
                        if inline.is_some() {
                            usage_error("--json does not take a value");
                        }
                        json_mode = true;
                    }
                    "--redact-paths" => {
                        if inline.is_some() {
                            usage_error("--redact-paths does not take a value");
                        }
                        redact_paths = true;
                    }
                    other if other.starts_with('-') => {
                        usage_error(&format!("unknown flag for compare: {}", args[i]));
                    }
                    other => {
                        usage_error(&format!("unexpected argument for compare: {}", other));
                    }
                }
                i += 1;
            }
            if profiles.is_empty() {
                profiles = PackProfile::ALL.to_vec();
            }
            let cmp_opts = compare::CompareOptions {
                profiles,
                json: json_mode,
                redact_paths,
            };
            match compare::run_compare(input, &cmp_opts) {
                Ok(true) => {}
                Ok(false) => {
                    eprintln!("prism compare: SHA-256 verification failed for one or more Prism profiles");
                    process::exit(EXIT_DATA_ERROR);
                }
                Err(e) => {
                    eprintln!("prism compare failed: {}", e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
        "vault" => {
            vault_cmd::run_vault(&args[1..]);
        }
        "search" => {
            search_cmd::run_search(&args[1..]);
        }
        _ => {
            usage_error(&format!("unknown command: {}", args[0]));
        }
    }
    process::exit(EXIT_OK);
}

/// Executes `cat` after the entry index has been resolved. Streams the
/// full entry via `extract_file_to_writer` when no range is
/// given; for ranges it uses `read_file_range`, falling back to a full
/// extract + slice (bounded by the entry size, announced on stderr)
/// when the formula cannot be ranged.
fn run_cat(
    reader: &mut StreamArchiveReader,
    idx: usize,
    target: &str,
    range: Option<(u64, u64)>,
    strict: bool,
    out_file: Option<&str>,
    t0: &Instant,
) {
    // Helper closures cannot borrow `reader` mutably across branches, so
    // each branch drives the writer explicitly.
    let mut file_writer: Option<BufWriter<fs::File>> = None;
    if let Some(dest) = out_file {
        match fs::File::create(dest) {
            Ok(f) => file_writer = Some(BufWriter::new(f)),
            Err(e) => {
                eprintln!("cat: cannot create output file {}: {}", dest, e);
                process::exit(EXIT_DATA_ERROR);
            }
        }
    }
    let stdout = io::stdout();
    let mut stdout_lock = stdout.lock();

    let result: Result<u64, String> = if let Some((start, len)) = range {
        match reader.read_file_range_with_options(idx, start, len, strict) {
            Ok(FileRangeRead::Partial(bytes)) => {
                let write_res = if let Some(w) = file_writer.as_mut() {
                    w.write_all(&bytes)
                } else {
                    stdout_lock.write_all(&bytes)
                };
                match write_res {
                    Ok(()) => Ok(bytes.len() as u64),
                    Err(e) => Err(e.to_string()),
                }
            }
            Ok(FileRangeRead::NeedsFullReconstruction) => {
                eprintln!(
                    "cat: entry {} cannot be ranged directly; falling back to full reconstruction then slicing [{}..{}]",
                    target,
                    start,
                    start.saturating_add(len)
                );
                // Bounded fallback: materializes at most this one entry.
                match reader.extract_file_by_index(idx) {
                    Ok(bytes) => {
                        let total = bytes.len() as u64;
                        if start > total {
                            Err(format!(
                                "range start {} beyond EOF ({}) for entry {}",
                                start, total, target
                            ))
                        } else {
                            let end = start.saturating_add(len).min(total) as usize;
                            let slice = &bytes[start as usize..end];
                            let write_res = if let Some(w) = file_writer.as_mut() {
                                w.write_all(slice)
                            } else {
                                stdout_lock.write_all(slice)
                            };
                            match write_res {
                                Ok(()) => Ok(slice.len() as u64),
                                Err(e) => Err(e.to_string()),
                            }
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        }
    } else if let Some(w) = file_writer.as_mut() {
        match reader.extract_file_to_writer(target, w) {
            Ok((written, _digest)) => Ok(written),
            Err(e) => Err(e),
        }
    } else {
        match reader.extract_file_to_writer(target, &mut stdout_lock) {
            Ok((written, _digest)) => Ok(written),
            Err(e) => Err(e),
        }
    };

    // Flush buffered file output before judging success so write errors
    // (e.g. full disk) surface as exit 1, then remove partial output on
    // failure so unverified bytes are never left behind as if complete.
    let flush_res = match file_writer.as_mut() {
        Some(w) => w.flush().map_err(|e| e.to_string()),
        None => stdout_lock.flush().map_err(|e| e.to_string()),
    };
    let final_result = result.and_then(|written| flush_res.map(|()| written));
    match final_result {
        Ok(written) => {
            if out_file.is_some() {
                eprintln!(
                    "O(1) Seek Extract {} ({} B, SHA-256 OK) in {:.2} ms — read only {} B / {} B ({:.2}%) from disk",
                    target,
                    written,
                    t0.elapsed().as_secs_f64() * 1000.0,
                    reader.disk_bytes_read,
                    reader.archive_len,
                    (reader.disk_bytes_read as f64) * 100.0 / (reader.archive_len.max(1) as f64)
                );
            }
        }
        Err(e) => {
            drop(file_writer);
            drop(stdout_lock);
            if let Some(dest) = out_file {
                let _ = fs::remove_file(dest);
            }
            eprintln!("cat: extract error for {}: {}", target, e);
            process::exit(EXIT_DATA_ERROR);
        }
    }
}

fn parse_query_where(expr: &str) -> Result<prism_lzx::v7::query::Predicate, String> {
    use prism_lzx::v7::query::Predicate;
    for (op, tag) in [(">=", 0u8), ("<=", 1), ("!=", 2), ("=", 3)] {
        if let Some((col_s, val_s)) = expr.split_once(op) {
            let col: usize = col_s
                .trim()
                .parse()
                .map_err(|_| format!("invalid column index in --where: {col_s:?}"))?;
            let val = val_s.trim();
            return match tag {
                0 => {
                    if let Ok(n) = val.parse::<i64>() {
                        Ok(Predicate::GeI64 { col, value: n })
                    } else {
                        let f = val.parse::<f64>().map_err(|_| format!("invalid number in --where: {val:?}"))?;
                        Ok(Predicate::GeF64 { col, value: f })
                    }
                }
                1 => {
                    if let Ok(n) = val.parse::<i64>() {
                        Ok(Predicate::LeI64 { col, value: n })
                    } else {
                        let f = val.parse::<f64>().map_err(|_| format!("invalid number in --where: {val:?}"))?;
                        Ok(Predicate::LeF64 { col, value: f })
                    }
                }
                2 => Ok(Predicate::NeBytes { col, value: val.as_bytes().to_vec() }),
                _ => Ok(Predicate::EqBytes { col, value: val.as_bytes().to_vec() }),
            };
        }
    }
    Err(format!("invalid --where expression {expr:?} (expected col=val, col!=val, col>=n, or col<=n)"))
}

fn parse_query_agg(spec: &str) -> Result<(prism_lzx::v7::query::AggOp, usize), String> {
    use prism_lzx::v7::query::AggOp;
    let (op_s, col_s) = spec
        .split_once(':')
        .ok_or_else(|| format!("invalid --agg {spec:?} (expected op:col)"))?;
    let op = match op_s {
        "sum_i64" => AggOp::SumI64,
        "min_i64" => AggOp::MinI64,
        "max_i64" => AggOp::MaxI64,
        "sum_f64" => AggOp::SumF64,
        "min_f64" => AggOp::MinF64,
        "max_f64" => AggOp::MaxF64,
        _ => return Err(format!("unknown --agg op {op_s:?}")),
    };
    let col: usize = col_s.parse().map_err(|_| format!("invalid column index in --agg: {col_s:?}"))?;
    Ok((op, col))
}

fn write_query_rows(rows: &[Vec<Vec<u8>>]) -> io::Result<()> {
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i > 0 {
                out.write_all(b",")?;
            }
            if cell.iter().any(|&b| matches!(b, b',' | b'"' | b'\n' | b'\r')) {
                out.write_all(b"\"")?;
                for &b in cell {
                    if b == b'"' {
                        out.write_all(b"\"\"")?;
                    } else {
                        out.write_all(&[b])?;
                    }
                }
                out.write_all(b"\"")?;
            } else {
                out.write_all(cell)?;
            }
        }
        out.write_all(b"\n")?;
    }
    out.flush()
}

fn cmd_query(args: &[String]) {
    use prism_lzx::v7::query::{
        aggregate_table, count_table_where, filter_table_rows, project_table_columns,
        query_numeric_f64, query_numeric_i32, AggResult, Predicate,
    };
    if args.is_empty() {
        usage_error("query requires <file.pzs> and one of --cols, --count, --agg, or --numeric");
    }
    let path = Path::new(&args[0]);
    let mut cols: Option<Vec<usize>> = None;
    let mut count = false;
    let mut agg: Option<(prism_lzx::v7::query::AggOp, usize)> = None;
    let mut numeric: Option<String> = None;
    let mut pred = Predicate::All;
    let mut min_s: Option<String> = None;
    let mut max_s: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--cols" => {
                let v = flag_value(args, i, "--cols", inline);
                if inline.is_none() { i += 1; }
                let parsed: Result<Vec<usize>, _> = v.split(',').map(|s| s.trim().parse::<usize>()).collect();
                match parsed {
                    Ok(list) if !list.is_empty() => cols = Some(list),
                    _ => usage_error("--cols must be a comma-separated list of column indices"),
                }
            }
            "--count" => count = true,
            "--agg" => {
                let v = flag_value(args, i, "--agg", inline);
                if inline.is_none() { i += 1; }
                agg = Some(parse_query_agg(&v).unwrap_or_else(|e| usage_error(&e)));
            }
            "--numeric" => {
                let v = flag_value(args, i, "--numeric", inline);
                if inline.is_none() { i += 1; }
                numeric = Some(v);
            }
            "--where" => {
                let v = flag_value(args, i, "--where", inline);
                if inline.is_none() { i += 1; }
                pred = parse_query_where(&v).unwrap_or_else(|e| usage_error(&e));
            }
            "--min" => {
                let v = flag_value(args, i, "--min", inline);
                if inline.is_none() { i += 1; }
                min_s = Some(v);
            }
            "--max" => {
                let v = flag_value(args, i, "--max", inline);
                if inline.is_none() { i += 1; }
                max_s = Some(v);
            }
            _ => usage_error(&format!("unknown query flag: {}", args[i])),
        }
        i += 1;
    }
    let modes = usize::from(cols.is_some()) + usize::from(count) + usize::from(agg.is_some()) + usize::from(numeric.is_some());
    if modes != 1 {
        usage_error("query requires exactly one of --cols, --count, --agg, or --numeric");
    }
    let meta = fs::metadata(path).unwrap_or_else(|e| data_error(&format!("cannot stat {}: {e}", path.display())));
    if meta.len() > (1u64 << 30) {
        data_error("query input exceeds 1 GiB limit");
    }
    let frame = fs::read(path).unwrap_or_else(|e| data_error(&format!("cannot read {}: {e}", path.display())));
    if let Some(dtype) = numeric {
        let summary = match dtype.as_str() {
            "f64" => {
                let lo = min_s.as_deref().map(|s| s.parse::<f64>().unwrap_or_else(|_| usage_error("--min invalid f64")));
                let hi = max_s.as_deref().map(|s| s.parse::<f64>().unwrap_or_else(|_| usage_error("--max invalid f64")));
                query_numeric_f64(&frame, lo, hi)
            }
            "i32" => {
                let lo = min_s.as_deref().map(|s| s.parse::<i32>().unwrap_or_else(|_| usage_error("--min invalid i32")));
                let hi = max_s.as_deref().map(|s| s.parse::<i32>().unwrap_or_else(|_| usage_error("--max invalid i32")));
                query_numeric_i32(&frame, lo, hi)
            }
            _ => usage_error("--numeric must be f64 or i32"),
        }
        .unwrap_or_else(|e| data_error(&e));
        println!(
            "{{\"count\":{},\"matching\":{},\"sum\":{},\"min\":{},\"max\":{}}}",
            summary.count,
            summary.matching,
            summary.sum,
            summary.min.map_or_else(|| "null".to_string(), |v| v.to_string()),
            summary.max.map_or_else(|| "null".to_string(), |v| v.to_string()),
        );
    } else if count {
        let n = count_table_where(&frame, &pred).unwrap_or_else(|e| data_error(&e));
        println!("{n}");
    } else if let Some((op, agg_col)) = agg {
        match aggregate_table(&frame, &pred, agg_col, op).unwrap_or_else(|e| data_error(&e)) {
            AggResult::Count(n) => println!("{n}"),
            AggResult::I64(Some(v)) => println!("{v}"),
            AggResult::F64(Some(v)) => println!("{v}"),
            AggResult::I64(None) | AggResult::F64(None) => println!("null"),
        }
    } else if let Some(proj) = cols {
        let rows = if matches!(pred, Predicate::All) {
            project_table_columns(&frame, &proj)
        } else {
            filter_table_rows(&frame, &pred, &proj)
        }
        .unwrap_or_else(|e| data_error(&e));
        if let Err(e) = write_query_rows(&rows) {
            data_error(&format!("write output: {e}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn level_accepts_1_to_9() {
        assert_eq!(parse_level("1"), Ok(1));
        assert_eq!(parse_level("6"), Ok(6));
        assert_eq!(parse_level("9"), Ok(9));
        assert_eq!(parse_level(" 3 "), Ok(3));
    }

    #[test]
    fn level_rejects_zero_out_of_range_and_nonnumeric() {
        assert!(parse_level("0").is_err());
        assert!(parse_level("10").is_err());
        assert!(parse_level("abc").is_err());
        assert!(parse_level("").is_err());
        assert!(parse_level("-1").is_err());
        assert!(parse_level("6.0").is_err());
        assert!(parse_level("999999999999999999999").is_err());
    }

    #[test]
    fn range_colon_form_is_start_len() {
        assert_eq!(parse_range_spec("0:10"), Ok((0, 10)));
        assert_eq!(parse_range_spec("10:5"), Ok((10, 5)));
        assert_eq!(parse_range_spec("10:0"), Ok((10, 0)));
        assert_eq!(parse_range_spec(" 10 : 5 "), Ok((10, 5)));
    }

    #[test]
    fn range_dash_form_is_inclusive_end() {
        assert_eq!(parse_range_spec("0-9"), Ok((0, 10)));
        assert_eq!(parse_range_spec("10-10"), Ok((10, 1)));
        assert_eq!(parse_range_spec("10-19"), Ok((10, 10)));
    }

    #[test]
    fn range_rejects_malformed() {
        for bad in [
            "",
            "10",
            ":",
            "10:",
            ":10",
            "10:5:2",
            "a:5",
            "10:b",
            "10-5",
            "-5",
            "10-",
            "10-abc",
            "99999999999999999999999:1",
            "1:99999999999999999999999",
        ] {
            assert!(parse_range_spec(bad).is_err(), "expected err for {:?}", bad);
        }
    }

    #[test]
    fn passphrase_precedence_env_flag_wins() {
        let a = args(&["--password", "argv", "--password-env", "MYVAR"]);
        let r = resolve_passphrase_with_env(&a, 0, |name| {
            if name == "MYVAR" {
                Some("from-env".to_string())
            } else {
                Some("prism-fallback".to_string())
            }
        })
        .unwrap();
        assert_eq!(r.value.as_deref(), Some("from-env"));
        assert!(r.saw_password_flag);
    }

    #[test]
    fn passphrase_argv_beats_prism_env_but_env_flag_beats_argv() {
        let a = args(&["--password", "argv"]);
        let r = resolve_passphrase_with_env(&a, 0, |_| Some("env".to_string())).unwrap();
        assert_eq!(r.value.as_deref(), Some("argv"));
        assert!(r.saw_password_flag);

        let a = args(&[]);
        let r = resolve_passphrase_with_env(&a, 0, |name| {
            assert_eq!(name, "PRISM_PASSPHRASE");
            Some("env".to_string())
        })
        .unwrap();
        assert_eq!(r.value.as_deref(), Some("env"));
        assert!(!r.saw_password_flag);
    }

    #[test]
    fn passphrase_unset_env_flag_is_missing_env_error() {
        let a = args(&["--password-env", "NOPE"]);
        let r = resolve_passphrase_with_env(&a, 0, |_| None);
        assert!(matches!(r, Err(PassphraseError::MissingEnvVar(_))));
    }

    #[test]
    fn passphrase_missing_values_are_usage_errors() {
        for a in [
            args(&["--password"]),
            args(&["-p"]),
            args(&["--password-env"]),
            args(&["--password-env="]),
        ] {
            let r = resolve_passphrase_with_env(&a, 0, |_| None);
            assert!(
                matches!(r, Err(PassphraseError::Usage(_))),
                "expected usage error for {:?}",
                a
            );
        }
    }

    #[test]
    fn passphrase_equals_forms_and_value_skipping() {
        let a = args(&["--password=s3cret", "--password-env", "V"]);
        let r = resolve_passphrase_with_env(&a, 0, |name| {
            if name == "V" {
                Some("v".to_string())
            } else {
                None
            }
        })
        .unwrap();
        assert_eq!(r.value.as_deref(), Some("v"));
        assert!(r.saw_password_flag);

        // A password value that looks like a flag is consumed as a value.
        let a = args(&["--password", "--password-env", "X"]);
        let r = resolve_passphrase_with_env(&a, 0, |_| Some("env".to_string())).unwrap();
        assert_eq!(r.value.as_deref(), Some("--password-env"));
    }

    #[test]
    fn passphrase_respects_start_idx() {
        // Tokens before start_idx (positionals / subcommand) are ignored.
        let a = args(&["pack", "--password", "positional-ish", "--password", "real"]);
        let r = resolve_passphrase_with_env(&a, 3, |_| None).unwrap();
        assert_eq!(r.value.as_deref(), Some("real"));
    }

    #[test]
    fn split_flag_value_rules() {
        assert_eq!(split_flag_value("--level=3"), ("--level", Some("3")));
        assert_eq!(split_flag_value("--level"), ("--level", None));
        assert_eq!(split_flag_value("-o"), ("-o", None));
        assert_eq!(split_flag_value("plain"), ("plain", None));
    }

    #[test]
    fn profile_parsing_and_conflict_rules() {
        assert_eq!(parse_profile("fast"), Ok(PackProfile::Fast));
        assert_eq!(parse_profile("BALANCED"), Ok(PackProfile::Balanced));
        assert_eq!(parse_profile("dense"), Ok(PackProfile::Dense));
        assert_eq!(parse_profile("seekable"), Ok(PackProfile::Seekable));
        assert!(parse_profile("turbo").is_err());

        assert_eq!(
            resolve_pack_mode(Some(PackProfile::Fast), None),
            Ok((Some(PackProfile::Fast), 1))
        );
        assert_eq!(
            resolve_pack_mode(Some(PackProfile::Fast), Some(1)),
            Ok((Some(PackProfile::Fast), 1))
        );
        assert!(resolve_pack_mode(Some(PackProfile::Fast), Some(9)).is_err());
        assert!(resolve_pack_mode(Some(PackProfile::Seekable), Some(6)).is_err());
        assert_eq!(resolve_pack_mode(None, Some(3)), Ok((None, 3)));
        assert_eq!(
            resolve_pack_mode(None, None),
            Ok((Some(PackProfile::Balanced), 6))
        );
        assert_eq!(
            parse_profile_list("fast, seekable, fast"),
            Ok(vec![PackProfile::Fast, PackProfile::Seekable])
        );
        assert!(parse_profile_list("fast,nope").is_err());
    }
}
