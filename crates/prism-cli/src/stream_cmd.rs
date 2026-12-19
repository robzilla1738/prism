//! `prism compress` / `prism decompress`: the standalone `.pzs` stream codec,
//! a gzip/zstd-style single-stream mode (no archive, no file names).

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process;

use prism_archive::stream::{StreamDecoder, StreamEncoder, StreamOptions};

use crate::{usage_error, EXIT_DATA_ERROR};

struct Args {
    input: Option<String>,
    output: Option<String>,
    level: u8,
    threads: usize,
    block_log: Option<u8>,
    force: bool,
    to_stdout: bool,
}

fn parse(cmd: &str, args: &[String], compress: bool) -> Args {
    let mut a = Args { input: None, output: None, level: 6, threads: 0, block_log: None, force: false, to_stdout: false };
    let mut positional = Vec::new();
    let mut i = 0;
    let value = |i: usize, name: &str| -> String {
        match args.get(i + 1) {
            Some(v) => v.clone(),
            None => usage_error(&format!("{} requires a value", name)),
        }
    };
    while i < args.len() {
        let s = args[i].as_str();
        match s {
            "-o" | "--output" => {
                a.output = Some(value(i, s));
                i += 1;
            }
            "-c" | "--stdout" => a.to_stdout = true,
            "-f" | "--force" => a.force = true,
            "--level" | "-l" if compress => {
                a.level = value(i, s).parse().ok().filter(|l| (1..=9).contains(l)).unwrap_or_else(|| usage_error("--level must be 1..9"));
                i += 1;
            }
            "--threads" | "-T" if compress => {
                a.threads = value(i, s).parse().unwrap_or_else(|_| usage_error("--threads must be a number (0 = all cores)"));
                i += 1;
            }
            "--block-log" if compress => {
                let b: u8 = value(i, s).parse().unwrap_or_else(|_| usage_error("--block-log must be 16..26"));
                if !(16..=26).contains(&b) {
                    usage_error("--block-log must be 16..26");
                }
                a.block_log = Some(b);
                i += 1;
            }
            _ if compress && s.len() == 2 && s.starts_with('-') && s.as_bytes()[1].is_ascii_digit() && s != "-0" => {
                a.level = s[1..].parse().unwrap();
            }
            "-" => positional.push(s.to_string()),
            _ if s.starts_with('-') => usage_error(&format!("unknown flag for {}: {}", cmd, s)),
            _ => positional.push(s.to_string()),
        }
        i += 1;
    }
    match positional.len() {
        0 => {}
        1 => a.input = Some(positional.remove(0)),
        2 => {
            if a.output.is_some() {
                usage_error(&format!("{}: give the output either as -o or as a second path", cmd));
            }
            a.output = Some(positional.remove(1));
            a.input = Some(positional.remove(0));
        }
        _ => usage_error(&format!("{}: too many paths", cmd)),
    }
    a
}

fn open_input(input: &Option<String>) -> Box<dyn Read> {
    match input.as_deref() {
        None | Some("-") => Box::new(io::stdin().lock()),
        Some(p) => match File::open(p) {
            Ok(f) => Box::new(BufReader::with_capacity(1 << 20, f)),
            Err(e) => {
                eprintln!("error: cannot open {}: {}", p, e);
                process::exit(EXIT_DATA_ERROR);
            }
        },
    }
}

/// Resolves where output goes: an explicit path, stdout, or a name derived
/// from the input (`x` -> `x.pzs`, `x.pzs` -> `x`).
fn output_path(a: &Args, compress: bool) -> Option<PathBuf> {
    if a.to_stdout {
        return None;
    }
    if let Some(o) = &a.output {
        return if o == "-" { None } else { Some(PathBuf::from(o)) };
    }
    match a.input.as_deref() {
        None | Some("-") => None,
        Some(p) if compress => Some(PathBuf::from(format!("{}.pzs", p))),
        Some(p) => match p.strip_suffix(".pzs") {
            Some(stem) if !stem.is_empty() => Some(PathBuf::from(stem)),
            _ => usage_error("decompress: input does not end in .pzs; name the output with -o"),
        },
    }
}

fn create_output(path: &Option<PathBuf>, force: bool) -> (Box<dyn Write>, Option<PathBuf>) {
    match path {
        None => (Box::new(BufWriter::with_capacity(1 << 20, io::stdout().lock())), None),
        Some(p) => {
            if p.exists() && !force {
                eprintln!("error: {} already exists (use --force to overwrite)", p.display());
                process::exit(EXIT_DATA_ERROR);
            }
            // Write to a temporary name first so a failed run never leaves a
            // truncated file under the final name.
            let tmp = tmp_name(p);
            match File::create(&tmp) {
                Ok(f) => (Box::new(BufWriter::with_capacity(1 << 20, f)), Some(tmp)),
                Err(e) => {
                    eprintln!("error: cannot create {}: {}", p.display(), e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
    }
}

fn tmp_name(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(format!(".tmp{}", process::id()));
    PathBuf::from(s)
}

fn finish(tmp: Option<PathBuf>, final_path: &Option<PathBuf>, result: io::Result<()>, what: &str) {
    match result {
        Ok(()) => {
            if let (Some(tmp), Some(fin)) = (tmp, final_path) {
                if let Err(e) = fs::rename(&tmp, fin) {
                    let _ = fs::remove_file(&tmp);
                    eprintln!("error: cannot write {}: {}", fin.display(), e);
                    process::exit(EXIT_DATA_ERROR);
                }
            }
        }
        Err(e) => {
            if let Some(tmp) = tmp {
                let _ = fs::remove_file(tmp);
            }
            eprintln!("error: {} failed: {}", what, e);
            process::exit(EXIT_DATA_ERROR);
        }
    }
}

pub fn cmd_compress(args: &[String]) {
    let a = parse("compress", args, true);
    let out_path = output_path(&a, true);
    let mut input = open_input(&a.input);
    let (out, tmp) = create_output(&out_path, a.force);
    let opts = StreamOptions { level: a.level, block_log: a.block_log, workers: a.threads };
    let result = (|| -> io::Result<()> {
        let mut enc = StreamEncoder::new(out, opts)?;
        io::copy(&mut input, &mut enc)?;
        enc.finish()?.flush()
    })();
    finish(tmp, &out_path, result, "compress");
}

pub fn cmd_decompress(args: &[String]) {
    let a = parse("decompress", args, false);
    let out_path = output_path(&a, false);
    let input = open_input(&a.input);
    let (mut out, tmp) = create_output(&out_path, a.force);
    let result = (|| -> io::Result<()> {
        let mut dec = StreamDecoder::new(input)?;
        io::copy(&mut dec, &mut out)?;
        let mut rest = dec.into_inner();
        if rest.read(&mut [0u8; 1])? != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes after the end of the stream"));
        }
        out.flush()
    })();
    finish(tmp, &out_path, result, "decompress");
}
