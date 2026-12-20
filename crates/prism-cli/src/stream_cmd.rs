//! `prism compress` / `prism decompress`: the standalone `.pzs` stream codec,
//! a gzip/zstd-style single-stream mode (no archive, no file names).

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process;

use prism_archive::stream::{StreamDecoder, StreamEncoder, StreamOptions};

use crate::{usage_error, EXIT_DATA_ERROR};

#[derive(PartialEq)]
enum Codec {
    Stream,
    Lzx,
    V7,
    Text,
    Table,
    Raster,
}

struct Args {
    input: Option<String>,
    output: Option<String>,
    level: u8,
    threads: Option<usize>,
    codec: Codec,
    block_log: Option<u8>,
    force: bool,
    to_stdout: bool,
}

fn parse(cmd: &str, args: &[String], compress: bool) -> Args {
    let mut a = Args { input: None, output: None, level: 6, threads: None, codec: Codec::Stream, block_log: None, force: false, to_stdout: false };
    let mut level = None;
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
            "--lzx" | "--v7" | "--ultra" | "--text" | "--table" | "--raster" if compress => {
                let codec = match s {
                    "--lzx" => Codec::Lzx,
                    "--v7" | "--ultra" => Codec::V7,
                    "--text" => Codec::Text,
                    "--table" => Codec::Table,
                    _ => Codec::Raster,
                };
                if a.codec != Codec::Stream && a.codec != codec {
                    usage_error("choose only one of --lzx, --v7, --text, --table or --raster");
                }
                a.codec = codec;
                if s == "--ultra" && level.is_none() {
                    level = Some(9);
                }
            }
            "--level" | "-l" if compress => {
                level = Some(value(i, s).parse().unwrap_or_else(|_| usage_error("--level must be a number")));
                i += 1;
            }
            "--threads" | "-T" if compress => {
                a.threads = Some(value(i, s).parse().unwrap_or_else(|_| usage_error("--threads must be a number (0 = all cores)")));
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
            _ if compress && (2..=3).contains(&s.len()) && s.starts_with('-') && s[1..].bytes().all(|b| b.is_ascii_digit()) => {
                level = Some(s[1..].parse().unwrap());
            }
            "-" => positional.push(s.to_string()),
            _ if s.starts_with('-') => usage_error(&format!("unknown flag for {}: {}", cmd, s)),
            _ => positional.push(s.to_string()),
        }
        i += 1;
    }
    if matches!(a.codec, Codec::Text | Codec::Table | Codec::Raster)
        && (level.is_some() || a.threads.is_some() || a.block_log.is_some())
    {
        usage_error("--text, --table and --raster use fixed presets and cannot take a level, --threads or --block-log");
    }
    if a.codec == Codec::V7 && level.is_none() {
        a.level = 3;
    } else {
        a.level = level.unwrap_or(a.level);
    }
    let max_level = if matches!(a.codec, Codec::Lzx | Codec::V7) { 22 } else { 9 };
    if !(1..=max_level).contains(&a.level) {
        usage_error(&format!("--level must be 1..{max_level}"));
    }
    if matches!(a.codec, Codec::Lzx | Codec::V7) && a.block_log.is_some() {
        usage_error("--block-log cannot be used with --lzx or --v7");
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

const LZX_MAX_RAW: usize = 1 << 30;
const PRESET_MAX_FRAME: usize = 2 << 30;
// Allow for block and segment headers on incompressible input.
const LZX_MAX_FRAME: usize = LZX_MAX_RAW + (1 << 20);

fn read_frame_input(input: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    input.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("input exceeds {} MiB", limit >> 20)));
    }
    Ok(bytes)
}

fn lzx_threads(requested: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    if requested == 0 { cores } else { requested.min(cores) }
}

pub fn cmd_compress(args: &[String]) {
    let a = parse("compress", args, true);
    let out_path = output_path(&a, true);
    let mut input = open_input(&a.input);
    let (mut out, tmp) = create_output(&out_path, a.force);
    let result = (|| -> io::Result<()> {
        let frame = match a.codec {
            Codec::Stream => {
                let opts = StreamOptions {
                    level: a.level,
                    block_log: a.block_log,
                    workers: a.threads.unwrap_or(0),
                };
                let mut enc = StreamEncoder::new(out, opts)?;
                io::copy(&mut input, &mut enc)?;
                return enc.finish()?.flush();
            }
            Codec::Text => prism_lzx::text::compress(&read_frame_input(input, LZX_MAX_RAW)?),
            Codec::Table => prism_lzx::table::compress(&read_frame_input(input, LZX_MAX_RAW)?),
            Codec::Raster => prism_lzx::raster::compress(&read_frame_input(input, LZX_MAX_RAW)?),
            Codec::V7 => {
                if matches!(a.input.as_deref(), None | Some("-")) {
                    let opts = prism_lzx::v7::V7Options::for_level(a.level, 0);
                    let mut enc = prism_lzx::v7::V7Encoder::new(out, opts);
                    io::copy(&mut input, &mut enc)?;
                    return enc.finish()?.flush();
                }
                let mut bytes = match a.input.as_deref().and_then(|p| fs::metadata(p).ok()) {
                    Some(m) if m.is_file() => {
                        Vec::with_capacity((m.len() as usize).min(64 * 1024 * 1024))
                    }
                    _ => Vec::new(),
                };
                input.take(LZX_MAX_RAW as u64 + 1).read_to_end(&mut bytes)?;
                if bytes.len() > LZX_MAX_RAW {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("input exceeds {} MiB", LZX_MAX_RAW >> 20),
                    ));
                }
                let threads = lzx_threads(a.threads.unwrap_or(1));
                if threads == 1 {
                    prism_lzx::v7::compress(&bytes, a.level)
                } else {
                    prism_lzx::v7::compress_mt(&bytes, a.level, threads)
                }
            }
            Codec::Lzx => {
                let bytes = read_frame_input(input, LZX_MAX_RAW)?;
                let threads = lzx_threads(a.threads.unwrap_or(1));
                let level = i32::from(a.level);
                if threads == 1 {
                    prism_lzx::compress(&bytes, level)
                } else {
                    prism_lzx::compress_mt(&bytes, level, threads)
                }
            }
        };
        out.write_all(&frame)?;
        out.flush()
    })();
    finish(tmp, &out_path, result, "compress");
}

pub fn cmd_decompress(args: &[String]) {
    let a = parse("decompress", args, false);
    let out_path = output_path(&a, false);
    let mut input = open_input(&a.input);
    let (mut out, tmp) = create_output(&out_path, a.force);
    let result = (|| -> io::Result<()> {
        let mut magic = [0; 4];
        input.read_exact(&mut magic)?;
        type Decoder = fn(&[u8], usize) -> Result<Vec<u8>, prism_lzx::Error>;
        let preset: Option<Decoder> = match magic {
            prism_lzx::text::MAGIC => Some(prism_lzx::text::decompress),
            prism_lzx::table::MAGIC => Some(prism_lzx::table::decompress),
            prism_lzx::raster::MAGIC => Some(prism_lzx::raster::decompress),
            _ => None,
        };
        if let Some(decode) = preset {
            let frame = read_frame_input(magic.as_slice().chain(input), PRESET_MAX_FRAME)?;
            let decoded = decode(frame.as_slice(), LZX_MAX_RAW)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            out.write_all(&decoded)?;
            return out.flush();
        }
        if magic == prism_lzx::v7::MAGIC {
            // For regular files carrying `FrameFlags::SEGMENTED`, use parallel `decompress_mt`.
            if let Some(p) = a.input.as_deref().filter(|&p| p != "-") {
                let mut rest_hdr = [0u8; 2];
                if input.read_exact(&mut rest_hdr).is_ok() {
                    let prefix = [magic[0], magic[1], magic[2], magic[3], rest_hdr[0], rest_hdr[1]];
                    let full = prefix.as_slice().chain(input);
                    if rest_hdr[0] & prism_lzx::v7::FrameFlags::SEGMENTED != 0 {
                        let mut frame = match fs::metadata(p).ok() {
                            Some(m) if m.is_file() => {
                                Vec::with_capacity((m.len() as usize).min(64 * 1024 * 1024))
                            }
                            _ => Vec::new(),
                        };
                        full.take(LZX_MAX_FRAME as u64 + 1).read_to_end(&mut frame)?;
                        if frame.len() > LZX_MAX_FRAME {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("input exceeds {} MiB", LZX_MAX_FRAME >> 20),
                            ));
                        }
                        let decoded = prism_lzx::v7::decompress_mt(&frame, LZX_MAX_RAW, lzx_threads(0))
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                        out.write_all(&decoded)?;
                        return out.flush();
                    }
                    let mut dec = prism_lzx::v7::V7Decoder::new_limited(full, LZX_MAX_RAW)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    io::copy(&mut dec, &mut out)?;
                    dec.ensure_eof()?;
                    return out.flush();
                }
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated PZS v7 header"));
            }
            let mut dec = prism_lzx::v7::V7Decoder::new_limited(magic.as_slice().chain(input), LZX_MAX_RAW)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            io::copy(&mut dec, &mut out)?;
            dec.ensure_eof()?;
            return out.flush();
        }
        let stream = magic.as_slice().chain(input);
        if magic == prism_lzx::MAGIC {
            let frame = read_frame_input(stream, LZX_MAX_FRAME)?;
            let mut decoded = Vec::new();
            prism_lzx::decompress_into_mt_limited(&frame, &mut decoded, lzx_threads(0), LZX_MAX_RAW)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            out.write_all(&decoded)?;
            return out.flush();
        }
        let mut dec = StreamDecoder::new(stream)?;
        io::copy(&mut dec, &mut out)?;
        let mut rest = dec.into_inner();
        if rest.read(&mut [0u8; 1])? != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes after the end of the stream"));
        }
        out.flush()
    })();
    finish(tmp, &out_path, result, "decompress");
}
