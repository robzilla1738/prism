use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use prism_lzx::v7::living::{
    encode_safetensors_delta_file, encode_safetensors_file, DeltaMode, EncodeOptions, LivingReader,
    StorageProfile,
};

#[cfg(unix)]
extern "C" {
    fn getrusage(who: i32, usage: *mut RUsage) -> i32;
}

#[cfg(unix)]
#[repr(C)]
struct RUsage {
    ru_utime: [i64; 2],
    ru_stime: [i64; 2],
    ru_maxrss: i64,
    _rest: [i64; 13],
}

#[cfg(unix)]
fn peak_rss_bytes() -> u64 {
    let mut ru = RUsage {
        ru_utime: [0; 2],
        ru_stime: [0; 2],
        ru_maxrss: 0,
        _rest: [0; 13],
    };
    unsafe {
        if getrusage(0, &mut ru) == 0 {
            // macOS reports ru_maxrss in bytes; Linux in KiB.
            #[cfg(target_os = "macos")]
            {
                return ru.ru_maxrss as u64;
            }
            #[cfg(not(target_os = "macos"))]
            {
                return (ru.ru_maxrss as u64) * 1024;
            }
        }
    }
    0
}

#[cfg(not(unix))]
fn peak_rss_bytes() -> u64 {
    0
}

fn parse_profile(s: &str) -> Result<StorageProfile, String> {
    match s {
        "raw" => Ok(StorageProfile::Raw),
        "dense" => Ok(StorageProfile::Dense),
        "pex3" => Ok(StorageProfile::ExecPex3 { sub_elems_log2: 8 }),
        "pex3-512" => Ok(StorageProfile::ExecPex3 { sub_elems_log2: 9 }),
        "pex3-1024" => Ok(StorageProfile::ExecPex3 { sub_elems_log2: 10 }),
        "pex3-tile" => Ok(StorageProfile::ExecPex3 { sub_elems_log2: 16 }),
        "pex4" => Ok(StorageProfile::ExecPex4 { sub_elems_log2: 8 }),
        "pex4-512" => Ok(StorageProfile::ExecPex4 { sub_elems_log2: 9 }),
        "exp3" => Ok(StorageProfile::ExecExp3_8 { sub_triples_log2: 7, indexed_esc: false }),
        "exp3-idx" => Ok(StorageProfile::ExecExp3_8 { sub_triples_log2: 7, indexed_esc: true }),
        "rex4" => Ok(StorageProfile::ExecRex4 { prefer_512: true }),
        "rex4-128" => Ok(StorageProfile::ExecRex4 { prefer_512: false }),
        "rex3" => Ok(StorageProfile::ExecRex3),
        "exec-adapt" => Ok(StorageProfile::ExecAdaptive),
        _ => Err(format!("unknown profile: {s}")),
    }
}

fn parse_delta_mode(s: &str) -> Result<DeltaMode, String> {
    match s {
        "auto" => Ok(DeltaMode::Auto),
        "xor" => Ok(DeltaMode::Xor),
        "int" => Ok(DeltaMode::IntSub),
        "lane" => Ok(DeltaMode::LaneSub),
        _ => Err(format!("unknown delta mode: {s}")),
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return Err("usage: plw-cli <encode|restore|slice|delta|delta-restore|raw-slice> ...".to_string());
    }
    match args[1].as_str() {
        "encode" => {
            if args.len() < 5 {
                return Err("usage: plw-cli encode <src.safetensors> <dst.plw> <profile> [tile_bytes] [align]".to_string());
            }
            let profile = parse_profile(&args[4])?;
            let tile_bytes = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(131_072);
            let align_bytes = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(64);
            let t0 = Instant::now();
            let sum = encode_safetensors_file(
                Path::new(&args[2]),
                Path::new(&args[3]),
                EncodeOptions { profile, align_bytes, tile_bytes },
                b"",
            )?;
            let dt = t0.elapsed().as_secs_f64();
            let ratio = sum.archive_bytes as f64 / sum.orig_bytes as f64;
            let bpw = ratio * 16.0;
            let mbps = (sum.orig_bytes as f64 / 1e6) / dt;
            let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
            println!(
                "{{\"op\":\"encode\",\"profile\":\"{}\",\"tile_bytes\":{},\"orig_bytes\":{},\"archive_bytes\":{},\"ratio\":{:.6},\"bpw_bf16_equiv\":{:.4},\"orig_crc32c\":\"{:08x}\",\"tensors\":{},\"tiles\":{},\"hdr_bytes\":{},\"dir_bytes\":{},\"pad_bytes\":{},\"secs\":{:.4},\"mb_s\":{:.2},\"peak_rss_mib\":{:.2},\"codec_counts\":{:?},\"codec_stored\":{:?}}}",
                args[4], tile_bytes, sum.orig_bytes, sum.archive_bytes, ratio, bpw, sum.orig_crc32c,
                sum.tensor_count, sum.tile_count, sum.header_stored_bytes, sum.dir_bytes, sum.align_pad_bytes,
                dt, mbps, rss_mib, sum.codecs.tile_counts, sum.codecs.stored_bytes
            );
        }
        "restore" => {
            if args.len() < 4 {
                return Err("usage: plw-cli restore <src.plw> <dst.safetensors> [parent.safetensors]".to_string());
            }
            let t0 = Instant::now();
            let mut reader = LivingReader::open(Path::new(&args[2]))?;
            let open_ms = t0.elapsed().as_secs_f64() * 1e3;
            let parent = args.get(4).map(|s| Path::new(s.as_str()));
            let crc = reader.restore_to_file(Path::new(&args[3]), parent)?;
            let dt = t0.elapsed().as_secs_f64();
            let mbps = (reader.header.orig_file_len as f64 / 1e6) / dt;
            let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
            println!(
                "{{\"op\":\"restore\",\"orig_bytes\":{},\"crc32c\":\"{:08x}\",\"open_ms\":{:.3},\"secs\":{:.4},\"mb_s\":{:.2},\"peak_rss_mib\":{:.2}}}",
                reader.header.orig_file_len, crc, open_ms, dt, mbps, rss_mib
            );
        }
        "slice" => {
            if args.len() < 4 {
                return Err("usage: plw-cli slice <src.plw> <tensor_name> [parent.safetensors]".to_string());
            }
            let t0 = Instant::now();
            let mut reader = LivingReader::open(Path::new(&args[2]))?;
            let open_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut parent_f = args.get(4).map(|s| File::open(s).map_err(|e| e.to_string())).transpose()?;
            let mut out = Vec::new();
            let t1 = Instant::now();
            reader.decode_tensor(&args[3], parent_f.as_mut(), &mut out)?;
            let dec_ms = t1.elapsed().as_secs_f64() * 1e3;
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
            let crc = prism_lzx::v7::checksum::crc32c(&out);
            println!(
                "{{\"op\":\"slice\",\"tensor\":\"{}\",\"bytes\":{},\"crc32c\":\"{:08x}\",\"open_ms\":{:.3},\"decode_ms\":{:.3},\"total_ms\":{:.3},\"peak_rss_mib\":{:.2}}}",
                args[3], out.len(), crc, open_ms, dec_ms, total_ms, rss_mib
            );
        }
        "raw-slice" => {
            // Fair baseline: open raw .safetensors, parse header bytes only, seek & read one tensor.
            if args.len() < 5 {
                return Err("usage: plw-cli raw-slice <src.safetensors> <off> <len>".to_string());
            }
            let off: u64 = args[3].parse().map_err(|_| "bad off")?;
            let len: usize = args[4].parse().map_err(|_| "bad len")?;
            let t0 = Instant::now();
            let mut f = File::open(&args[2]).map_err(|e| e.to_string())?;
            let mut lb = [0u8; 8];
            f.read_exact(&mut lb).map_err(|e| e.to_string())?;
            let hdr_len = u64::from_le_bytes(lb) as usize;
            let mut hdr = vec![0u8; hdr_len];
            f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
            let t1 = Instant::now();
            let mut buf = vec![0u8; len];
            f.seek(SeekFrom::Start(8 + hdr_len as u64 + off)).map_err(|e| e.to_string())?;
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let read_ms = t1.elapsed().as_secs_f64() * 1e3;
            let total_ms = t0.elapsed().as_secs_f64() * 1e3;
            let crc = prism_lzx::v7::checksum::crc32c(&buf);
            let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
            println!(
                "{{\"op\":\"raw_slice\",\"bytes\":{},\"crc32c\":\"{:08x}\",\"read_ms\":{:.3},\"total_ms\":{:.3},\"peak_rss_mib\":{:.2}}}",
                buf.len(), crc, read_ms, total_ms, rss_mib
            );
        }
        "delta" => {
            if args.len() < 6 {
                return Err("usage: plw-cli delta <cur.safetensors> <parent.safetensors> <dst.plw> <mode> [meta]".to_string());
            }
            let mode = parse_delta_mode(&args[5])?;
            let meta = args.get(6).map(|s| s.as_bytes()).unwrap_or(b"");
            let t0 = Instant::now();
            let sum = encode_safetensors_delta_file(
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
                mode,
                EncodeOptions::default(),
                meta,
            )?;
            let dt = t0.elapsed().as_secs_f64();
            let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
            println!(
                "{{\"op\":\"delta\",\"mode\":\"{}\",\"orig_bytes\":{},\"archive_bytes\":{},\"ratio\":{:.6},\"secs\":{:.4},\"mb_s\":{:.2},\"peak_rss_mib\":{:.2},\"codec_counts\":{:?},\"codec_stored\":{:?}}}",
                args[5], sum.orig_bytes, sum.archive_bytes,
                sum.archive_bytes as f64 / sum.orig_bytes as f64,
                dt, (sum.orig_bytes as f64 / 1e6) / dt, rss_mib,
                sum.codecs.tile_counts, sum.codecs.stored_bytes
            );
        }
        "delta-restore" => {
            if args.len() < 5 {
                return Err("usage: plw-cli delta-restore <delta.plw> <parent.safetensors> <dst.safetensors>".to_string());
            }
            let t0 = Instant::now();
            let mut reader = LivingReader::open(Path::new(&args[2]))?;
            let crc = reader.restore_to_file(Path::new(&args[4]), Some(Path::new(&args[3])))?;
            let dt = t0.elapsed().as_secs_f64();
            let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
            println!(
                "{{\"op\":\"delta_restore\",\"orig_bytes\":{},\"crc32c\":\"{:08x}\",\"secs\":{:.4},\"mb_s\":{:.2},\"peak_rss_mib\":{:.2},\"meta\":\"{}\"}}",
                reader.header.orig_file_len, crc, dt, (reader.header.orig_file_len as f64 / 1e6) / dt, rss_mib,
                String::from_utf8_lossy(&reader.header.metadata)
            );
        }
        "list" => {
            if args.len() < 3 {
                return Err("usage: plw-cli list <src.plw>".to_string());
            }
            let reader = LivingReader::open(Path::new(&args[2]))?;
            let _ = fs::metadata(&args[2]);
            for s in &reader.segments {
                if !s.name.is_empty() {
                    println!("{}\t{}\t{}\t{}\t{}\t{}", s.order_idx, s.name, s.dtype_str, s.raw_offset, s.raw_len, s.tile_count);
                }
            }
        }
        "dump-tile" => {
            if args.len() < 6 {
                return Err("usage: plw-cli dump-tile <src.plw> <tensor> <local_tile> <dst.bin>".to_string());
            }
            let lt: usize = args[4].parse().map_err(|_| "bad tile index")?;
            let mut reader = LivingReader::open(Path::new(&args[2]))?;
            let mut buf = Vec::new();
            let entry = reader.read_encoded_tile(&args[3], lt, &mut buf)?;
            fs::write(&args[5], &buf).map_err(|e| e.to_string())?;
            println!("{{\"op\":\"dump_tile\",\"tensor\":\"{}\",\"codec\":{},\"stored_len\":{},\"raw_crc32c\":\"{:08x}\"}}", args[3], entry.codec as u8, entry.stored_len, entry.raw_crc32c);
        }
        "verify" => {
            if args.len() < 3 {
                return Err("usage: plw-cli verify <src.plw>".to_string());
            }
            let t0 = Instant::now();
            let mut reader = LivingReader::open(Path::new(&args[2]))?;
            let _ = reader.read_raw_header()?;
            let mut f = File::open(&args[2]).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; 256 * 1024];
            let mut total_bytes = 0u64;
            for (ti, t) in reader.tiles.iter().enumerate() {
                let mut left = t.stored_len as usize;
                let mut hasher = prism_lzx::v7::checksum::Crc32cHasher::new();
                f.seek(SeekFrom::Start(t.offset)).map_err(|e| e.to_string())?;
                while left > 0 {
                    let take = left.min(buf.len());
                    f.read_exact(&mut buf[..take]).map_err(|e| e.to_string())?;
                    hasher.update(&buf[..take]);
                    left -= take;
                }
                if hasher.finish() != t.stored_crc32c {
                    return Err(format!("PLW tile {ti} stored CRC32C mismatch"));
                }
                total_bytes += t.stored_len as u64;
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "{{\"op\":\"verify\",\"ok\":true,\"tiles\":{},\"stored_bytes\":{},\"secs\":{:.4},\"mb_s\":{:.2},\"peak_rss_mib\":{:.2}}}",
                reader.tiles.len(), total_bytes, dt, (total_bytes as f64 / 1e6) / dt.max(1e-9), peak_rss_bytes() as f64 / (1024.0 * 1024.0)
            );
        }
        _ => return Err("unknown subcommand".to_string()),
    }
    Ok(())
}
