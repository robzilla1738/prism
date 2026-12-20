//! Standalone single-thread in-memory codec benchmark.
//! Links `prism-lzx`, `libzstd`, `libbrotlienc`/`dec`, `liblz4`, and `liblzma`.
//! Optional `--cfg v7` enables `v7:auto` (level 3) and `v7:ultra` (level 9).
//! Optional `--cfg v7_bwt` enables `v7:bwt`; `--cfg v7_mt` wires `--threads N` into `v7::compress_mt`.
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

extern "C" {
    fn ZSTD_versionNumber() -> u32;
    fn ZSTD_compressBound(n: usize) -> usize;
    fn ZSTD_compress(dst: *mut u8, cap: usize, src: *const u8, n: usize, level: i32) -> usize;
    fn ZSTD_createCCtx() -> *mut std::ffi::c_void;
    fn ZSTD_freeCCtx(cctx: *mut std::ffi::c_void) -> usize;
    fn ZSTD_CCtx_setParameter(cctx: *mut std::ffi::c_void, param: i32, value: i32) -> usize;
    fn ZSTD_compress2(
        cctx: *mut std::ffi::c_void,
        dst: *mut u8,
        cap: usize,
        src: *const u8,
        n: usize,
    ) -> usize;
    fn ZSTD_decompress(dst: *mut u8, cap: usize, src: *const u8, n: usize) -> usize;
    fn ZSTD_isError(code: usize) -> u32;

    fn BrotliEncoderVersion() -> u32;
    fn BrotliEncoderMaxCompressedSize(n: usize) -> usize;
    fn BrotliEncoderCompress(
        quality: i32,
        window: i32,
        mode: i32,
        n: usize,
        src: *const u8,
        size: *mut usize,
        dst: *mut u8,
    ) -> i32;
    fn BrotliDecoderDecompress(n: usize, src: *const u8, size: *mut usize, dst: *mut u8) -> i32;

    fn LZ4_versionNumber() -> i32;
    fn LZ4F_compressFrameBound(src_size: usize, prefs: *const std::ffi::c_void) -> usize;
    fn LZ4F_compressFrame(
        dst: *mut u8,
        dst_cap: usize,
        src: *const u8,
        src_size: usize,
        prefs: *const std::ffi::c_void,
    ) -> usize;
    fn LZ4F_isError(code: usize) -> u32;
    fn LZ4F_createDecompressionContext(
        dctx: *mut *mut std::ffi::c_void,
        version: u32,
    ) -> usize;
    fn LZ4F_freeDecompressionContext(dctx: *mut std::ffi::c_void) -> usize;
    fn LZ4F_decompress(
        dctx: *mut std::ffi::c_void,
        dst: *mut u8,
        dst_size: *mut usize,
        src: *const u8,
        src_size: *mut usize,
        opts: *const std::ffi::c_void,
    ) -> usize;

    fn lzma_version_number() -> u32;
    fn lzma_stream_buffer_bound(uncompressed_size: usize) -> usize;
    fn lzma_easy_buffer_encode(
        preset: u32,
        check: u32,
        alloc: *const std::ffi::c_void,
        input: *const u8,
        in_size: usize,
        out: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> u32;
    fn lzma_stream_buffer_decode(
        memlimit: *mut u64,
        flags: u32,
        alloc: *const std::ffi::c_void,
        input: *const u8,
        in_pos: *mut usize,
        in_size: usize,
        out: *mut u8,
        out_pos: *mut usize,
        out_size: usize,
    ) -> u32;
}

const ZSTD_C_COMPRESSION_LEVEL: i32 = 100;
const ZSTD_C_NB_WORKERS: i32 = 400;
const LZ4F_VERSION: u32 = 100;
const LZMA_CHECK_CRC64: u32 = 4;
const LZMA_OK: u32 = 0;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn encode(spec: &str, data: &[u8], threads: usize) -> Vec<u8> {
    let (codec, arg) = spec.split_once(':').unwrap_or((spec, ""));
    let n = data.len();
    unsafe {
        match codec {
            "lzx" => prism_lzx::compress(data, arg.parse().expect("lzx level")),
            "table" => prism_lzx::table::compress(data),
            "text" => prism_lzx::text::compress(data),
            "raster" => prism_lzx::raster::compress(data),
            #[cfg(v7)]
            "v7" => {
                #[cfg(v7_bwt)]
                if arg == "bwt" {
                    return prism_lzx::v7::bwt_cm::compress(data, 9)
                        .expect("v7:bwt declined input");
                }
                let level: u8 = match arg {
                    "auto" => 3,
                    "ultra" => 9,
                    lv => lv.strip_prefix(['l', 'L']).unwrap_or(lv).parse().expect("v7 level"),
                };
                if threads > 1 {
                    #[cfg(v7_mt)]
                    {
                        return prism_lzx::v7::compress_mt(data, level, threads);
                    }
                    #[cfg(not(v7_mt))]
                    panic!("v7 multi-thread requested (--threads {threads}) without --cfg v7_mt");
                }
                prism_lzx::v7::compress(data, level)
            }
            "zstd" => {
                let level: i32 = arg.parse().expect("zstd level");
                let cap = ZSTD_compressBound(n);
                let mut out = Vec::with_capacity(cap);
                let w = if threads > 1 {
                    let cctx = ZSTD_createCCtx();
                    assert!(!cctx.is_null(), "ZSTD_createCCtx failed");
                    assert_eq!(ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_C_COMPRESSION_LEVEL, level)), 0, "set zstd level failed");
                    assert_eq!(ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_C_NB_WORKERS, threads as i32)), 0, "set zstd workers failed (libzstd built without MT?)");
                    let written = ZSTD_compress2(cctx, out.as_mut_ptr(), cap, data.as_ptr(), n);
                    ZSTD_freeCCtx(cctx);
                    written
                } else {
                    ZSTD_compress(out.as_mut_ptr(), cap, data.as_ptr(), n, level)
                };
                assert_eq!(ZSTD_isError(w), 0, "ZSTD_compress failed");
                out.set_len(w);
                out
            }
            "br" | "brotli" => {
                let level: i32 = arg.parse().expect("brotli level");
                let mut size = BrotliEncoderMaxCompressedSize(n);
                let mut out = Vec::with_capacity(size);
                assert_eq!(
                    BrotliEncoderCompress(level, 24, 0, n, data.as_ptr(), &mut size, out.as_mut_ptr()),
                    1,
                    "BrotliEncoderCompress failed"
                );
                out.set_len(size);
                out
            }
            "lz4" => {
                assert!(matches!(arg, "" | "1"), "lz4 only supports default level 1");
                let cap = LZ4F_compressFrameBound(n, std::ptr::null());
                let mut out = Vec::with_capacity(cap);
                let w = LZ4F_compressFrame(out.as_mut_ptr(), cap, data.as_ptr(), n, std::ptr::null());
                assert_eq!(LZ4F_isError(w), 0, "LZ4F_compressFrame failed");
                out.set_len(w);
                out
            }
            "xz" => {
                let preset: u32 = arg.parse().expect("xz preset");
                let cap = lzma_stream_buffer_bound(n);
                let mut out = Vec::with_capacity(cap);
                let mut pos = 0usize;
                let rc = lzma_easy_buffer_encode(
                    preset,
                    LZMA_CHECK_CRC64,
                    std::ptr::null(),
                    data.as_ptr(),
                    n,
                    out.as_mut_ptr(),
                    &mut pos,
                    cap,
                );
                assert_eq!(rc, LZMA_OK, "lzma_easy_buffer_encode failed: {rc}");
                out.set_len(pos);
                out
            }
            _ => panic!("unsupported codec spec: {spec}"),
        }
    }
}

fn decode(spec: &str, frame: &[u8], expected_len: usize, threads: usize, mt_dec: bool) -> Vec<u8> {
    let (codec, arg) = spec.split_once(':').unwrap_or((spec, ""));
    match codec {
        "lzx" => prism_lzx::decompress(frame).expect("lzx decompress"),
        "table" => prism_lzx::table::decompress(frame, expected_len).expect("table decompress"),
        "text" => prism_lzx::text::decompress(frame, expected_len).expect("text decompress"),
        "raster" => prism_lzx::raster::decompress(frame, expected_len).expect("raster decompress"),
        #[cfg(v7)]
        "v7" => {
            #[cfg(v7_bwt)]
            if arg == "bwt" {
                return prism_lzx::v7::bwt_cm::decompress(frame, expected_len).expect("v7:bwt decompress");
            }
            let _ = arg;
            #[cfg(v7_mt)]
            if mt_dec && threads > 1 {
                return prism_lzx::v7::decompress_mt(frame, expected_len, threads)
                    .expect("v7 decompress_mt");
            }
            let _ = (threads, mt_dec);
            prism_lzx::v7::decompress(frame, expected_len).expect("v7 decompress")
        }
        "zstd" => unsafe {
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let got = ZSTD_decompress(out.as_mut_ptr(), expected_len, frame.as_ptr(), frame.len());
            assert_eq!(ZSTD_isError(got), 0, "ZSTD_decompress failed");
            assert_eq!(got, expected_len);
            out.set_len(got);
            out
        },
        "br" | "brotli" => unsafe {
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let mut size = expected_len;
            assert_eq!(
                BrotliDecoderDecompress(frame.len(), frame.as_ptr(), &mut size, out.as_mut_ptr()),
                1,
                "BrotliDecoderDecompress failed"
            );
            assert_eq!(size, expected_len);
            out.set_len(size);
            out
        },
        "lz4" => unsafe {
            let mut dctx = std::ptr::null_mut();
            assert_eq!(
                LZ4F_isError(LZ4F_createDecompressionContext(&mut dctx, LZ4F_VERSION)),
                0,
                "LZ4F_createDecompressionContext failed"
            );
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let (mut dst_pos, mut src_pos) = (0usize, 0usize);
            loop {
                let mut dst_rem = expected_len - dst_pos;
                let mut src_rem = frame.len() - src_pos;
                let hint = LZ4F_decompress(
                    dctx,
                    out.as_mut_ptr().add(dst_pos),
                    &mut dst_rem,
                    frame.as_ptr().add(src_pos),
                    &mut src_rem,
                    std::ptr::null(),
                );
                assert_eq!(LZ4F_isError(hint), 0, "LZ4F_decompress failed");
                dst_pos += dst_rem;
                src_pos += src_rem;
                if hint == 0 {
                    break;
                }
                assert!(src_rem > 0 || dst_rem > 0, "LZ4F_decompress stalled");
            }
            assert_eq!(LZ4F_freeDecompressionContext(dctx), 0);
            assert_eq!(dst_pos, expected_len);
            assert_eq!(src_pos, frame.len());
            out.set_len(dst_pos);
            out
        },
        "xz" => unsafe {
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let mut memlimit = u64::MAX;
            let (mut in_pos, mut out_pos) = (0usize, 0usize);
            let rc = lzma_stream_buffer_decode(
                &mut memlimit,
                0,
                std::ptr::null(),
                frame.as_ptr(),
                &mut in_pos,
                frame.len(),
                out.as_mut_ptr(),
                &mut out_pos,
                expected_len,
            );
            assert_eq!(rc, LZMA_OK, "lzma_stream_buffer_decode failed: {rc}");
            assert_eq!(out_pos, expected_len);
            assert_eq!(in_pos, frame.len());
            out.set_len(out_pos);
            out
        },
        _ => panic!("unsupported codec spec: {spec}"),
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo as f64)
}

fn med_iqr_ms(mut samples_ns: Vec<u128>) -> (f64, f64) {
    samples_ns.sort_unstable();
    let ms: Vec<f64> = samples_ns.iter().map(|&x| x as f64 / 1e6).collect();
    (percentile(&ms, 0.5), percentile(&ms, 0.75) - percentile(&ms, 0.25))
}

#[derive(Clone)]
struct Entry {
    name: String,
    category: String,
    path: PathBuf,
}

#[derive(Clone)]
struct Stat {
    raw_bytes: usize,
    out_bytes: usize,
    enc_med_ms: f64,
    enc_iqr_ms: f64,
    dec_med_ms: f64,
    dec_iqr_ms: f64,
    sha_ok: bool,
}

fn load_manifest(manifest: &Path, data_dir: &Path, default_cat: &str) -> Vec<Entry> {
    let text = std::fs::read_to_string(manifest).expect("read manifest");
    let mut lines = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("manifest header").split('\t').collect();
    let file_idx = header.iter().position(|h| matches!(*h, "file" | "name" | "filename")).unwrap_or(0);
    let cat_idx = header.iter().position(|h| *h == "category");
    lines
        .map(|line| {
            let cols: Vec<&str> = line.split('\t').collect();
            let name = cols[file_idx].to_string();
            let category = cat_idx
                .and_then(|i| cols.get(i))
                .filter(|s| !s.is_empty())
                .map_or_else(|| default_cat.to_string(), |s| s.to_string());
            Entry { path: data_dir.join(&name), name, category }
        })
        .collect()
}

fn default_codecs() -> Vec<String> {
    #[allow(unused_mut)]
    let mut v: Vec<String> = [
        "lzx:1", "lzx:3", "lzx:6", "lzx:9", "lzx:22",
        "table:6", "text:22", "raster:6",
        "zstd:3", "zstd:19", "zstd:22",
        "br:5", "br:11",
        "lz4:1",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    #[cfg(v7)]
    {
        v.push("v7:auto".into());
        v.push("v7:ultra".into());
    }
    v
}

fn win_cell(stat: &Stat, base: Option<&Stat>) -> String {
    match base {
        None => "-".into(),
        Some(b) => {
            if stat.out_bytes < b.out_bytes
                && stat.enc_med_ms < b.enc_med_ms
                && stat.dec_med_ms < b.dec_med_ms
            {
                "yes".into()
            } else {
                "no".into()
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut rounds, mut warmup, mut seed, mut threads, mut mt_dec) = (9usize, 1usize, 42u64, 1usize, false);
    let mut category = String::from("default");
    let mut manifest: Option<PathBuf> = None;
    let mut data_dir: Option<PathBuf> = None;
    let mut csv_path: Option<PathBuf> = None;
    let mut summary_path: Option<PathBuf> = None;
    let mut codecs: Option<Vec<String>> = None;
    let mut files: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).expect("missing flag value").clone()
        };
        match args[i].as_str() {
            "--rounds" => rounds = next(&mut i).parse().expect("rounds"),
            "--warmup" => warmup = next(&mut i).parse().expect("warmup"),
            "--seed" => seed = next(&mut i).parse().expect("seed"),
            "--threads" => threads = next(&mut i).parse().expect("threads"),
            "--mt-dec" => mt_dec = true,
            "--category" => category = next(&mut i),
            "--manifest" => manifest = Some(PathBuf::from(next(&mut i))),
            "--data-dir" => data_dir = Some(PathBuf::from(next(&mut i))),
            "--csv" => csv_path = Some(PathBuf::from(next(&mut i))),
            "--summary" => summary_path = Some(PathBuf::from(next(&mut i))),
            "--codecs" => codecs = Some(next(&mut i).split(',').map(String::from).collect()),
            "--help" | "-h" => {
                eprintln!(
                    "Usage: inmem_bench [--rounds N] [--warmup N] [--seed U64] [--threads N] [--mt-dec] \
                     [--codecs a:1,b:2] [--category NAME] [--manifest TSV --data-dir DIR] \
                     [--csv PATH] [--summary PATH] [FILE...]"
                );
                return;
            }
            s if s.starts_with('-') => panic!("unknown flag: {s}"),
            s => files.push(PathBuf::from(s)),
        }
        i += 1;
    }

    let mut entries: Vec<Entry> = Vec::new();
    if let Some(m) = manifest {
        let d = data_dir.unwrap_or_else(|| PathBuf::from("."));
        entries.extend(load_manifest(&m, &d, &category));
    }
    for p in files {
        let name = p.file_name().expect("filename").to_string_lossy().to_string();
        entries.push(Entry { name, category: category.clone(), path: p });
    }
    assert!(!entries.is_empty() && rounds > 0 && threads > 0, "need >=1 input, rounds > 0, threads > 0");
    let mut codecs = codecs.unwrap_or_else(default_codecs);

    let zstd_mt = unsafe {
        let cctx = ZSTD_createCCtx();
        if cctx.is_null() {
            false
        } else {
            let ok = ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_C_NB_WORKERS, 1)) == 0;
            ZSTD_freeCCtx(cctx);
            ok
        }
    };
    let mut zstd_mt_skipped = false;
    if threads > 1 && !zstd_mt && codecs.iter().any(|c| c.starts_with("zstd:") || c == "zstd") {
        codecs.retain(|c| !c.starts_with("zstd:") && c != "zstd");
        zstd_mt_skipped = true;
        unsafe {
            eprintln!(
                "status=skipped_no_mt codec=zstd libzstd={} threads={threads} (no silent ST fallback)",
                ZSTD_versionNumber()
            );
        }
    }

    unsafe {
        eprintln!(
            "versions: zstd={} zstd_mt={} brotli={:#x} lz4={} lzma={} v7={} v7_bwt={} v7_mt={} threads={} mt_dec={} rounds={} warmup={} seed={}",
            ZSTD_versionNumber(),
            zstd_mt,
            BrotliEncoderVersion(),
            LZ4_versionNumber(),
            lzma_version_number(),
            cfg!(v7),
            cfg!(v7_bwt),
            cfg!(v7_mt),
            threads,
            mt_dec,
            rounds,
            warmup,
            seed
        );
    }

    let mut rng = Rng(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed });
    let mut csv_out: Box<dyn Write> = match csv_path {
        Some(p) => Box::new(std::fs::File::create(p).expect("create csv")),
        None => Box::new(std::io::stdout()),
    };
    writeln!(
        csv_out,
        "file,category,raw_bytes,codec,out_bytes,ratio,enc_med_ms,enc_iqr_ms,enc_mbs,dec_med_ms,dec_iqr_ms,dec_mbs,roundtrip_ok,joint_vs_zstd3,joint_vs_br11,joint_vs_zstd22"
    )
    .unwrap();

    // (category, codec) -> (files, raw_sum, out_sum, enc_sum, dec_sum, j_z3, j_b11, j_z22, t10_b11, t10_z22)
    let mut agg: BTreeMap<(String, String), (usize, u64, u64, f64, f64, usize, usize, usize, usize, usize)> =
        BTreeMap::new();

    for entry in &entries {
        let data = std::fs::read(&entry.path).unwrap_or_else(|e| panic!("read {:?}: {e}", entry.path));
        let raw = data.len();
        let mut enc_samples: BTreeMap<String, Vec<u128>> = BTreeMap::new();
        let mut dec_samples: BTreeMap<String, Vec<u128>> = BTreeMap::new();
        let mut out_sizes: BTreeMap<String, usize> = BTreeMap::new();
        let mut ok_map: BTreeMap<String, bool> = BTreeMap::new();
        let mut order = codecs.clone();

        for round in 0..(warmup + rounds) {
            rng.shuffle(&mut order);
            for spec in &order {
                let t0 = Instant::now();
                let frame = encode(spec, &data, threads);
                let enc_ns = t0.elapsed().as_nanos();
                let t1 = Instant::now();
                let restored = decode(spec, &frame, raw, threads, mt_dec);
                let dec_ns = t1.elapsed().as_nanos();
                let ok = restored == data;
                assert!(ok, "{} failed byte-exact roundtrip on {}", spec, entry.name);
                if let Some(prev) = out_sizes.insert(spec.clone(), frame.len()) {
                    assert_eq!(prev, frame.len(), "{} non-deterministic size on {}", spec, entry.name);
                }
                ok_map.insert(spec.clone(), ok);
                if round >= warmup {
                    enc_samples.entry(spec.clone()).or_default().push(enc_ns);
                    dec_samples.entry(spec.clone()).or_default().push(dec_ns);
                }
            }
        }

        let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
        for spec in &codecs {
            let (enc_med_ms, enc_iqr_ms) = med_iqr_ms(enc_samples.remove(spec).unwrap());
            let (dec_med_ms, dec_iqr_ms) = med_iqr_ms(dec_samples.remove(spec).unwrap());
            stats.insert(
                spec.clone(),
                Stat {
                    raw_bytes: raw,
                    out_bytes: out_sizes[spec],
                    enc_med_ms,
                    enc_iqr_ms,
                    dec_med_ms,
                    dec_iqr_ms,
                    sha_ok: ok_map[spec],
                },
            );
        }

        let b_z3 = stats.get("zstd:3");
        let b_b11 = stats.get("br:11").or_else(|| stats.get("brotli:11"));
        let b_z22 = stats.get("zstd:22");
        let mb = raw as f64 / 1e6;

        for spec in &codecs {
            let s = &stats[spec];
            let jz3 = win_cell(s, b_z3);
            let jb11 = win_cell(s, b_b11);
            let jz22 = win_cell(s, b_z22);
            let ratio = if s.out_bytes > 0 { raw as f64 / s.out_bytes as f64 } else { 0.0 };
            writeln!(
                csv_out,
                "{},{},{},{},{},{:.3},{:.4},{:.4},{:.2},{:.4},{:.4},{:.2},{},{},{},{}",
                entry.name,
                entry.category,
                raw,
                spec,
                s.out_bytes,
                ratio,
                s.enc_med_ms,
                s.enc_iqr_ms,
                if s.enc_med_ms > 0.0 { mb / (s.enc_med_ms / 1e3) } else { 0.0 },
                s.dec_med_ms,
                s.dec_iqr_ms,
                if s.dec_med_ms > 0.0 { mb / (s.dec_med_ms / 1e3) } else { 0.0 },
                s.sha_ok,
                jz3,
                jb11,
                jz22
            )
            .unwrap();

            let row = agg.entry((entry.category.clone(), spec.clone())).or_default();
            row.0 += 1;
            row.1 += s.raw_bytes as u64;
            row.2 += s.out_bytes as u64;
            row.3 += s.enc_med_ms;
            row.4 += s.dec_med_ms;
            if jz3 == "yes" { row.5 += 1; }
            if jb11 == "yes" { row.6 += 1; }
            if jz22 == "yes" { row.7 += 1; }
            if let Some(b) = b_b11 {
                if 10 * s.out_bytes <= b.out_bytes && 10.0 * s.enc_med_ms <= b.enc_med_ms {
                    row.8 += 1;
                }
            }
            if let Some(b) = b_z22 {
                if 10 * s.out_bytes <= b.out_bytes && 10.0 * s.enc_med_ms <= b.enc_med_ms {
                    row.9 += 1;
                }
            }
        }
    }

    let mut sum_out: Box<dyn Write> = match summary_path {
        Some(p) => Box::new(std::fs::File::create(p).expect("create summary")),
        None => Box::new(std::io::stderr()),
    };
    if zstd_mt_skipped {
        writeln!(
            sum_out,
            "\n_Note: `zstd:*` skipped (`status=skipped_no_mt`) — `libzstd` built without `ZSTD_c_nbWorkers` support; no silent ST fallback._"
        )
        .unwrap();
    }
    writeln!(
        sum_out,
        "\n| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |"
    )
    .unwrap();
    writeln!(sum_out, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|").unwrap();
    for ((cat, spec), (n, raw, out, enc_ms, dec_ms, jz3, jb11, jz22, t10b, t10z)) in agg {
        let mb = raw as f64 / 1e6;
        writeln!(
            sum_out,
            "| {cat} | `{spec}` | {n} | {raw} | {out} | {:.3} | {:.2} | {:.2} | {jz3}/{n} | {jb11}/{n} | {jz22}/{n} | {t10b}/{n} | {t10z}/{n} |",
            if out > 0 { raw as f64 / out as f64 } else { 0.0 },
            if enc_ms > 0.0 { mb / (enc_ms / 1e3) } else { 0.0 },
            if dec_ms > 0.0 { mb / (dec_ms / 1e3) } else { 0.0 },
        )
        .unwrap();
    }
}
