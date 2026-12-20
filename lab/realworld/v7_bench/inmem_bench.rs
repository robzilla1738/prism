//! Standalone single/multi-thread in-memory codec benchmark (Section 7 compliant).
//! Links `prism-lzx`, `libzstd`, `libbrotlienc`/`dec`, `liblz4`, `liblzma`,
//! and optionally `zlib`, `bzip2`, and macOS `libcompression` (LZFSE).
//! Optional `--cfg v7` enables `v7:auto` (level 3), `v7:ultra` (level 9), and `v7:lN`.
//! Optional `--cfg v7_bwt` enables `v7:bwt`; `--cfg v7_mt` wires `--threads N` into `v7::compress_mt`.
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct TimeVal {
    tv_sec: i64,
    #[cfg(target_os = "macos")]
    tv_usec: i32,
    #[cfg(not(target_os = "macos"))]
    tv_usec: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct Rusage {
    ru_utime: TimeVal,
    ru_stime: TimeVal,
    ru_maxrss: i64,
    _rest: [i64; 14],
}

extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;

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

    #[cfg(has_zlib)]
    fn zlibVersion() -> *const std::ffi::c_char;
    #[cfg(has_zlib)]
    fn compressBound(source_len: usize) -> usize;
    #[cfg(has_zlib)]
    fn compress2(
        dest: *mut u8,
        dest_len: *mut usize,
        source: *const u8,
        source_len: usize,
        level: i32,
    ) -> i32;
    #[cfg(has_zlib)]
    fn uncompress(
        dest: *mut u8,
        dest_len: *mut usize,
        source: *const u8,
        source_len: usize,
    ) -> i32;

    #[cfg(has_bzip2)]
    fn BZ2_bzlibVersion() -> *const std::ffi::c_char;
    #[cfg(has_bzip2)]
    fn BZ2_bzBuffToBuffCompress(
        dest: *mut u8,
        dest_len: *mut u32,
        source: *const u8,
        source_len: u32,
        block_size_100k: i32,
        verbosity: i32,
        work_factor: i32,
    ) -> i32;
    #[cfg(has_bzip2)]
    fn BZ2_bzBuffToBuffDecompress(
        dest: *mut u8,
        dest_len: *mut u32,
        source: *const u8,
        source_len: u32,
        small: i32,
        verbosity: i32,
    ) -> i32;

    #[cfg(has_lzfse)]
    fn compression_encode_buffer(
        dst_buffer: *mut u8,
        dst_size: usize,
        src_buffer: *const u8,
        src_size: usize,
        scratch_buffer: *mut u8,
        algorithm: i32,
    ) -> usize;
    #[cfg(has_lzfse)]
    fn compression_decode_buffer(
        dst_buffer: *mut u8,
        dst_size: usize,
        src_buffer: *const u8,
        src_size: usize,
        scratch_buffer: *mut u8,
        algorithm: i32,
    ) -> usize;
}

const RUSAGE_SELF: i32 = 0;
const ZSTD_C_COMPRESSION_LEVEL: i32 = 100;
const ZSTD_C_NB_WORKERS: i32 = 400;
const LZ4F_VERSION: u32 = 100;
const LZMA_CHECK_CRC64: u32 = 4;
const LZMA_OK: u32 = 0;
#[cfg(has_lzfse)]
const COMPRESSION_LZFSE: i32 = 0x801;

fn sample_rusage() -> (f64, u64) {
    let mut ru = Rusage::default();
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut ru) };
    if rc != 0 {
        return (0.0, 0);
    }
    let cpu_ms = (ru.ru_utime.tv_sec as f64 + ru.ru_stime.tv_sec as f64) * 1e3
        + (ru.ru_utime.tv_usec as f64 + ru.ru_stime.tv_usec as f64) / 1e3;
    #[cfg(target_os = "macos")]
    let rss = ru.ru_maxrss.max(0) as u64;
    #[cfg(not(target_os = "macos"))]
    let rss = (ru.ru_maxrss.max(0) as u64).saturating_mul(1024);
    (cpu_ms, rss)
}

#[derive(Copy, Clone, Default)]
struct BwCeiling {
    probe_bytes: usize,
    memcpy_st_mbs: f64,
    write_st_mbs: f64,
    memcpy_mt_mbs: f64,
    write_mt_mbs: f64,
    threads: usize,
}

fn measure_bw_ceiling(probe_mb: usize, threads: usize) -> BwCeiling {
    if probe_mb == 0 {
        return BwCeiling::default();
    }
    let n = probe_mb.saturating_mul(1024 * 1024);
    let mut src = vec![0u8; n];
    for (i, b) in src.iter_mut().step_by(64).enumerate() {
        *b = (i.wrapping_mul(131) ^ 0x5A) as u8;
    }
    let mut dst = vec![1u8; n];
    let rounds = 5usize;

    // Warmup + ST memcpy
    dst.copy_from_slice(&src);
    black_box(&dst[0]);
    let mut cp_ns = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        black_box(&mut dst).copy_from_slice(black_box(&src));
        cp_ns.push(t0.elapsed().as_nanos());
    }
    let (cp_med_ms, _) = med_iqr_ms(cp_ns);
    let memcpy_st_mbs = if cp_med_ms > 0.0 { (n as f64 / 1e6) / (cp_med_ms / 1e3) } else { 0.0 };

    // Warmup + ST write
    dst.fill(0xA5);
    black_box(&dst[0]);
    let mut wr_ns = Vec::with_capacity(rounds);
    for r in 0..rounds {
        let t0 = Instant::now();
        black_box(&mut dst).fill((r as u8).wrapping_add(1));
        wr_ns.push(t0.elapsed().as_nanos());
    }
    let (wr_med_ms, _) = med_iqr_ms(wr_ns);
    let write_st_mbs = if wr_med_ms > 0.0 { (n as f64 / 1e6) / (wr_med_ms / 1e3) } else { 0.0 };

    let mut memcpy_mt_mbs = memcpy_st_mbs;
    let mut write_mt_mbs = write_st_mbs;
    if threads > 1 {
        let chunk = (n + threads - 1) / threads;
        let mut mt_cp_ns = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for (sc, dc) in src.chunks(chunk).zip(dst.chunks_mut(chunk)) {
                    s.spawn(move || {
                        dc.copy_from_slice(sc);
                        black_box(&dc[0]);
                    });
                }
            });
            mt_cp_ns.push(t0.elapsed().as_nanos());
        }
        let (m, _) = med_iqr_ms(mt_cp_ns);
        memcpy_mt_mbs = if m > 0.0 { (n as f64 / 1e6) / (m / 1e3) } else { 0.0 };

        let mut mt_wr_ns = Vec::with_capacity(rounds);
        for r in 0..rounds {
            let val = (r as u8).wrapping_add(3);
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for dc in dst.chunks_mut(chunk) {
                    s.spawn(move || {
                        dc.fill(val);
                        black_box(&dc[0]);
                    });
                }
            });
            mt_wr_ns.push(t0.elapsed().as_nanos());
        }
        let (m, _) = med_iqr_ms(mt_wr_ns);
        write_mt_mbs = if m > 0.0 { (n as f64 / 1e6) / (m / 1e3) } else { 0.0 };
    }

    BwCeiling {
        probe_bytes: n,
        memcpy_st_mbs,
        write_st_mbs,
        memcpy_mt_mbs,
        write_mt_mbs,
        threads,
    }
}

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

fn cstr_lossy(ptr: *const std::ffi::c_char) -> String {
    if ptr.is_null() {
        return "unknown".into();
    }
    unsafe { std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned() }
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
            #[cfg(has_zlib)]
            "zlib" => {
                let level: i32 = if arg.is_empty() { 6 } else { arg.parse().expect("zlib level") };
                let mut cap = compressBound(n);
                let mut out = Vec::with_capacity(cap);
                let rc = compress2(out.as_mut_ptr(), &mut cap, data.as_ptr(), n, level);
                assert_eq!(rc, 0, "zlib compress2 failed: {rc}");
                out.set_len(cap);
                out
            }
            #[cfg(has_bzip2)]
            "bz2" => {
                let level: i32 = if arg.is_empty() { 9 } else { arg.parse().expect("bz2 level") };
                assert!(n <= u32::MAX as usize - 1024, "bz2 input exceeds u32 bound");
                let cap = n + n / 100 + 600;
                let mut dest_len = u32::try_from(cap).expect("bz2 cap exceeds u32");
                let mut out = Vec::with_capacity(cap);
                let rc = BZ2_bzBuffToBuffCompress(
                    out.as_mut_ptr(),
                    &mut dest_len,
                    data.as_ptr(),
                    n as u32,
                    level,
                    0,
                    30,
                );
                assert_eq!(rc, 0, "BZ2_bzBuffToBuffCompress failed: {rc}");
                out.set_len(dest_len as usize);
                out
            }
            #[cfg(has_lzfse)]
            "lzfse" => {
                let cap = n.saturating_add(n / 4).saturating_add(4096);
                let mut out = Vec::with_capacity(cap);
                let w = compression_encode_buffer(
                    out.as_mut_ptr(),
                    cap,
                    data.as_ptr(),
                    n,
                    std::ptr::null_mut(),
                    COMPRESSION_LZFSE,
                );
                assert!(w > 0, "compression_encode_buffer(LZFSE) failed");
                out.set_len(w);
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
        #[cfg(has_zlib)]
        "zlib" => unsafe {
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let mut dst_len = expected_len;
            let rc = uncompress(out.as_mut_ptr(), &mut dst_len, frame.as_ptr(), frame.len());
            assert_eq!(rc, 0, "zlib uncompress failed: {rc}");
            assert_eq!(dst_len, expected_len);
            out.set_len(dst_len);
            out
        },
        #[cfg(has_bzip2)]
        "bz2" => unsafe {
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let mut dst_len = u32::try_from(expected_len).expect("bz2 expected_len exceeds u32");
            let src_len = u32::try_from(frame.len()).expect("bz2 frame len exceeds u32");
            let rc = BZ2_bzBuffToBuffDecompress(
                out.as_mut_ptr(),
                &mut dst_len,
                frame.as_ptr(),
                src_len,
                0,
                0,
            );
            assert_eq!(rc, 0, "BZ2_bzBuffToBuffDecompress failed: {rc}");
            assert_eq!(dst_len as usize, expected_len);
            out.set_len(dst_len as usize);
            out
        },
        #[cfg(has_lzfse)]
        "lzfse" => unsafe {
            let mut out: Vec<u8> = Vec::with_capacity(expected_len);
            let got = compression_decode_buffer(
                out.as_mut_ptr(),
                expected_len,
                frame.as_ptr(),
                frame.len(),
                std::ptr::null_mut(),
                COMPRESSION_LZFSE,
            );
            assert_eq!(got, expected_len, "compression_decode_buffer(LZFSE) mismatch");
            out.set_len(got);
            out
        },
        _ => panic!("unsupported codec spec: {spec}"),
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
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

fn med_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile(&vals, 0.5)
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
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
    out.push('"');
    out
}

#[derive(Clone)]
struct Entry {
    name: String,
    category: String,
    path: PathBuf,
}

#[derive(Clone)]
struct Stat {
    file: String,
    category: String,
    codec: String,
    raw_bytes: usize,
    out_bytes: usize,
    enc_med_ms: f64,
    enc_iqr_ms: f64,
    dec_med_ms: f64,
    dec_iqr_ms: f64,
    enc_cpu_ms: f64,
    dec_cpu_ms: f64,
    peak_rss_bytes: u64,
    roundtrip_ok: bool,
}

impl Stat {
    fn enc_mbs(&self) -> f64 {
        if self.enc_med_ms > 0.0 {
            (self.raw_bytes as f64 / 1e6) / (self.enc_med_ms / 1e3)
        } else {
            0.0
        }
    }
    fn dec_mbs(&self) -> f64 {
        if self.dec_med_ms > 0.0 {
            (self.raw_bytes as f64 / 1e6) / (self.dec_med_ms / 1e3)
        } else {
            0.0
        }
    }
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
            if stat.roundtrip_ok
                && b.roundtrip_ok
                && stat.out_bytes < b.out_bytes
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

struct PairReport {
    n_total: usize,
    n_pass: usize,
    n_fail: usize,
    raw_pass: u64,
    cand_out: u64,
    base_out: u64,
    size_delta_pct: f64,
    eq_cat_delta_pct: f64,
    cand_enc_mbs: f64,
    base_enc_mbs: f64,
    cand_dec_mbs: f64,
    base_dec_mbs: f64,
    smaller: usize,
    size_enc: usize,
    strict_joint: usize,
    t10_se: usize,
    d_p10: f64,
    d_p50: f64,
    d_p90: f64,
    d_worst: f64,
    enc_x_p50: f64,
    dec_x_p50: f64,
    worst_10: Vec<(String, String, i64, f64)>,
}

fn eval_pair(all: &[Stat], cand: &str, base: &str, excl_file: Option<&str>, excl_cat: Option<&str>) -> Option<PairReport> {
    let mut by_file: BTreeMap<(&str, &str), (Option<&Stat>, Option<&Stat>)> = BTreeMap::new();
    for s in all {
        if excl_file == Some(s.file.as_str()) || excl_cat == Some(s.category.as_str()) {
            continue;
        }
        let e = by_file.entry((s.category.as_str(), s.file.as_str())).or_default();
        if s.codec == cand {
            e.0 = Some(s);
        } else if s.codec == base {
            e.1 = Some(s);
        }
    }
    let (mut n_total, mut n_pass, mut n_fail) = (0usize, 0usize, 0usize);
    let (mut raw_pass, mut cand_out, mut base_out) = (0u64, 0u64, 0u64);
    let (mut ce_ms, mut cd_ms, mut be_ms, mut bd_ms) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut smaller, mut size_enc, mut strict_joint, mut t10_se) = (0usize, 0usize, 0usize, 0usize);
    let mut cat_sums: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    let mut deltas = Vec::new();
    let mut enc_xs = Vec::new();
    let mut dec_xs = Vec::new();
    let mut regs = Vec::new();

    for ((cat, file), (co, bo)) in by_file {
        let (Some(c), Some(b)) = (co, bo) else { continue };
        n_total += 1;
        if !c.roundtrip_ok || !b.roundtrip_ok {
            n_fail += 1;
            continue;
        }
        n_pass += 1;
        raw_pass += c.raw_bytes as u64;
        cand_out += c.out_bytes as u64;
        base_out += b.out_bytes as u64;
        ce_ms += c.enc_med_ms;
        cd_ms += c.dec_med_ms;
        be_ms += b.enc_med_ms;
        bd_ms += b.dec_med_ms;
        let cs = cat_sums.entry(cat).or_default();
        cs.0 += c.out_bytes as u64;
        cs.1 += b.out_bytes as u64;

        let sm = c.out_bytes < b.out_bytes;
        let ef = c.enc_med_ms < b.enc_med_ms;
        let df = c.dec_med_ms < b.dec_med_ms;
        if sm { smaller += 1; }
        if sm && ef { size_enc += 1; }
        if sm && ef && df { strict_joint += 1; }
        if 10 * c.out_bytes <= b.out_bytes && 10.0 * c.enc_med_ms <= b.enc_med_ms { t10_se += 1; }
        if b.out_bytes > 0 {
            let pct = (c.out_bytes as f64 / b.out_bytes as f64 - 1.0) * 100.0;
            deltas.push(pct);
            regs.push((file.to_string(), cat.to_string(), c.out_bytes as i64 - b.out_bytes as i64, pct));
        }
        if c.enc_med_ms > 0.0 { enc_xs.push(b.enc_med_ms / c.enc_med_ms); }
        if c.dec_med_ms > 0.0 { dec_xs.push(b.dec_med_ms / c.dec_med_ms); }
    }
    if n_total == 0 {
        return None;
    }
    deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    enc_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    dec_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    regs.sort_by(|a, b| b.2.cmp(&a.2));
    regs.truncate(10);

    let eq_vals: Vec<f64> = cat_sums
        .values()
        .filter(|(_, bo)| *bo > 0)
        .map(|(co, bo)| (*co as f64 / *bo as f64 - 1.0) * 100.0)
        .collect();
    let eq_cat_delta_pct = if eq_vals.is_empty() { 0.0 } else { eq_vals.iter().sum::<f64>() / eq_vals.len() as f64 };
    let mb = raw_pass as f64 / 1e6;
    Some(PairReport {
        n_total,
        n_pass,
        n_fail,
        raw_pass,
        cand_out,
        base_out,
        size_delta_pct: if base_out > 0 { (cand_out as f64 / base_out as f64 - 1.0) * 100.0 } else { 0.0 },
        eq_cat_delta_pct,
        cand_enc_mbs: if ce_ms > 0.0 { mb / (ce_ms / 1e3) } else { 0.0 },
        base_enc_mbs: if be_ms > 0.0 { mb / (be_ms / 1e3) } else { 0.0 },
        cand_dec_mbs: if cd_ms > 0.0 { mb / (cd_ms / 1e3) } else { 0.0 },
        base_dec_mbs: if bd_ms > 0.0 { mb / (bd_ms / 1e3) } else { 0.0 },
        smaller,
        size_enc,
        strict_joint,
        t10_se,
        d_p10: percentile(&deltas, 0.10),
        d_p50: percentile(&deltas, 0.50),
        d_p90: percentile(&deltas, 0.90),
        d_worst: deltas.last().copied().unwrap_or(0.0),
        enc_x_p50: percentile(&enc_xs, 0.50),
        dec_x_p50: percentile(&dec_xs, 0.50),
        worst_10: regs,
    })
}

fn write_pair_json(out: &mut String, p: &PairReport) {
    out.push_str(&format!(
        "{{\"n_total\":{},\"n_pass\":{},\"n_fail\":{},\"raw_bytes_pass\":{},\"cand_bytes\":{},\"base_bytes\":{},\"size_delta_pct\":{:.2},\"eq_cat_delta_pct\":{:.2},\"cand_enc_mbs\":{:.2},\"base_enc_mbs\":{:.2},\"cand_dec_mbs\":{:.2},\"base_dec_mbs\":{:.2},\"smaller\":{},\"size_enc\":{},\"strict_joint\":{},\"t10_se\":{},\"size_delta_p10\":{:.2},\"size_delta_p50\":{:.2},\"size_delta_p90\":{:.2},\"size_delta_worst\":{:.2},\"enc_speedup_p50\":{:.2},\"dec_speedup_p50\":{:.2},\"worst_10_by_bytes\":[",
        p.n_total, p.n_pass, p.n_fail, p.raw_pass, p.cand_out, p.base_out, p.size_delta_pct, p.eq_cat_delta_pct,
        p.cand_enc_mbs, p.base_enc_mbs, p.cand_dec_mbs, p.base_dec_mbs, p.smaller, p.size_enc, p.strict_joint, p.t10_se,
        p.d_p10, p.d_p50, p.d_p90, p.d_worst, p.enc_x_p50, p.dec_x_p50
    ));
    for (i, (f, c, db, dp)) in p.worst_10.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push_str(&format!(
            "{{\"file\":{},\"category\":{},\"delta_bytes\":{},\"delta_pct\":{:.2}}}",
            json_esc(f), json_esc(c), db, dp
        ));
    }
    out.push_str("]}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut rounds, mut warmup, mut seed, mut threads, mut mt_dec) = (9usize, 1usize, 42u64, 1usize, false);
    let mut bw_probe_mb = 0usize;
    let mut shuffle_files = false;
    let mut keep_going = false;
    let mut category = String::from("default");
    let mut manifest: Option<PathBuf> = None;
    let mut data_dir: Option<PathBuf> = None;
    let mut csv_path: Option<PathBuf> = None;
    let mut summary_path: Option<PathBuf> = None;
    let mut json_path: Option<PathBuf> = None;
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
            "--bw-probe-mb" => bw_probe_mb = next(&mut i).parse().expect("bw-probe-mb"),
            "--shuffle-files" => shuffle_files = true,
            "--keep-going" => keep_going = true,
            "--category" => category = next(&mut i),
            "--manifest" => manifest = Some(PathBuf::from(next(&mut i))),
            "--data-dir" => data_dir = Some(PathBuf::from(next(&mut i))),
            "--csv" => csv_path = Some(PathBuf::from(next(&mut i))),
            "--summary" => summary_path = Some(PathBuf::from(next(&mut i))),
            "--json" => json_path = Some(PathBuf::from(next(&mut i))),
            "--codecs" => codecs = Some(next(&mut i).split(',').map(String::from).collect()),
            "--help" | "-h" => {
                eprintln!(
                    "Usage: inmem_bench [--rounds N] [--warmup N] [--seed U64] [--threads N] [--mt-dec] \
                     [--bw-probe-mb N] [--shuffle-files] [--keep-going] \
                     [--codecs a:1,b:2] [--category NAME] [--manifest TSV --data-dir DIR] \
                     [--csv PATH] [--summary PATH] [--json PATH] [FILE...]"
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

    let zlib_ver = {
        #[cfg(has_zlib)]
        { unsafe { cstr_lossy(zlibVersion()) } }
        #[cfg(not(has_zlib))]
        { "absent".to_string() }
    };
    let bz2_ver = {
        #[cfg(has_bzip2)]
        { unsafe { cstr_lossy(BZ2_bzlibVersion()) } }
        #[cfg(not(has_bzip2))]
        { "absent".to_string() }
    };
    let lzfse_ver = if cfg!(has_lzfse) { "libcompression" } else { "absent" };

    // Auto-enable 64 MiB DRAM ceiling probe when emitting Section 7 JSON.
    if bw_probe_mb == 0 && json_path.is_some() {
        bw_probe_mb = 64;
    }
    let bw = measure_bw_ceiling(bw_probe_mb, threads);
    let (_, rss_after_bw_probe) = sample_rusage();
    if bw.probe_bytes > 0 {
        eprintln!(
            "bw_ceiling: probe_mb={} memcpy_st_mbs={:.1} write_st_mbs={:.1} memcpy_mt_mbs={:.1} write_mt_mbs={:.1} threads={} rss_floor_bytes={}",
            bw.probe_bytes / (1024 * 1024),
            bw.memcpy_st_mbs,
            bw.write_st_mbs,
            bw.memcpy_mt_mbs,
            bw.write_mt_mbs,
            bw.threads,
            rss_after_bw_probe
        );
    }

    unsafe {
        eprintln!(
            "versions: zstd={} zstd_mt={} brotli={:#x} lz4={} lzma={} zlib={} bz2={} lzfse={} v7={} v7_bwt={} v7_mt={} threads={} mt_dec={} rounds={} warmup={} seed={} shuffle_files={}",
            ZSTD_versionNumber(),
            zstd_mt,
            BrotliEncoderVersion(),
            LZ4_versionNumber(),
            lzma_version_number(),
            zlib_ver,
            bz2_ver,
            lzfse_ver,
            cfg!(v7),
            cfg!(v7_bwt),
            cfg!(v7_mt),
            threads,
            mt_dec,
            rounds,
            warmup,
            seed,
            shuffle_files
        );
    }

    let mut rng = Rng(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed });
    if shuffle_files {
        rng.shuffle(&mut entries);
    }

    let mut csv_out: Box<dyn Write> = match csv_path {
        Some(p) => Box::new(std::fs::File::create(p).expect("create csv")),
        None => Box::new(std::io::stdout()),
    };
    writeln!(
        csv_out,
        "file,category,raw_bytes,codec,out_bytes,ratio,enc_med_ms,enc_iqr_ms,enc_mbs,dec_med_ms,dec_iqr_ms,dec_mbs,roundtrip_ok,joint_vs_zstd3,joint_vs_br11,joint_vs_zstd22,enc_cpu_ms,dec_cpu_ms,proc_peak_rss_bytes,enc_bw_pct,dec_bw_pct"
    )
    .unwrap();

    let ref_enc_bw = if threads > 1 { bw.memcpy_mt_mbs } else { bw.memcpy_st_mbs };
    let ref_dec_bw = if mt_dec && threads > 1 { bw.memcpy_mt_mbs } else { bw.memcpy_st_mbs };

    let mut all_stats: Vec<Stat> = Vec::with_capacity(entries.len() * codecs.len());
    // (category, codec) -> (files, raw_sum, out_sum, enc_sum, dec_sum, j_z3, j_b11, j_z22, t10_b11, t10_z22, fails)
    let mut agg: BTreeMap<(String, String), (usize, u64, u64, f64, f64, usize, usize, usize, usize, usize, usize)> =
        BTreeMap::new();

    for entry in &entries {
        let data = std::fs::read(&entry.path).unwrap_or_else(|e| panic!("read {:?}: {e}", entry.path));
        let raw = data.len();
        let mut enc_samples: BTreeMap<String, Vec<u128>> = BTreeMap::new();
        let mut dec_samples: BTreeMap<String, Vec<u128>> = BTreeMap::new();
        let mut enc_cpu_samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut dec_cpu_samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut out_sizes: BTreeMap<String, usize> = BTreeMap::new();
        let mut rss_map: BTreeMap<String, u64> = BTreeMap::new();
        let mut ok_map: BTreeMap<String, bool> = BTreeMap::new();
        let mut order = codecs.clone();

        for round in 0..(warmup + rounds) {
            rng.shuffle(&mut order);
            for spec in &order {
                if ok_map.get(spec) == Some(&false) {
                    continue;
                }
                let run = if keep_going {
                    catch_unwind(AssertUnwindSafe(|| {
                        let (cpu0, _) = sample_rusage();
                        let t0 = Instant::now();
                        let frame = encode(spec, &data, threads);
                        let enc_ns = t0.elapsed().as_nanos();
                        let (cpu1, rss1) = sample_rusage();
                        let t1 = Instant::now();
                        let restored = decode(spec, &frame, raw, threads, mt_dec);
                        let dec_ns = t1.elapsed().as_nanos();
                        let (cpu2, rss2) = sample_rusage();
                        (frame.len(), enc_ns, dec_ns, (cpu1 - cpu0).max(0.0), (cpu2 - cpu1).max(0.0), rss1.max(rss2), restored == data)
                    }))
                    .ok()
                } else {
                    let (cpu0, _) = sample_rusage();
                    let t0 = Instant::now();
                    let frame = encode(spec, &data, threads);
                    let enc_ns = t0.elapsed().as_nanos();
                    let (cpu1, rss1) = sample_rusage();
                    let t1 = Instant::now();
                    let restored = decode(spec, &frame, raw, threads, mt_dec);
                    let dec_ns = t1.elapsed().as_nanos();
                    let (cpu2, rss2) = sample_rusage();
                    let ok = restored == data;
                    assert!(ok, "{} failed byte-exact roundtrip on {}", spec, entry.name);
                    Some((frame.len(), enc_ns, dec_ns, (cpu1 - cpu0).max(0.0), (cpu2 - cpu1).max(0.0), rss1.max(rss2), ok))
                };

                match run {
                    Some((out_len, enc_ns, dec_ns, enc_cpu, dec_cpu, rss, ok)) if ok => {
                        if let Some(prev) = out_sizes.insert(spec.clone(), out_len) {
                            assert_eq!(prev, out_len, "{} non-deterministic size on {}", spec, entry.name);
                        }
                        rss_map.entry(spec.clone()).and_modify(|v| *v = (*v).max(rss)).or_insert(rss);
                        ok_map.insert(spec.clone(), true);
                        if round >= warmup {
                            enc_samples.entry(spec.clone()).or_default().push(enc_ns);
                            dec_samples.entry(spec.clone()).or_default().push(dec_ns);
                            enc_cpu_samples.entry(spec.clone()).or_default().push(enc_cpu);
                            dec_cpu_samples.entry(spec.clone()).or_default().push(dec_cpu);
                        }
                    }
                    _ => {
                        eprintln!("FAIL roundtrip/panic: codec={spec} file={}", entry.name);
                        ok_map.insert(spec.clone(), false);
                        out_sizes.insert(spec.clone(), 0);
                    }
                }
            }
        }

        let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
        for spec in &codecs {
            let ok = ok_map.get(spec).copied().unwrap_or(false);
            let (enc_med_ms, enc_iqr_ms) = enc_samples.remove(spec).map_or((0.0, 0.0), med_iqr_ms);
            let (dec_med_ms, dec_iqr_ms) = dec_samples.remove(spec).map_or((0.0, 0.0), med_iqr_ms);
            let enc_cpu_ms = enc_cpu_samples.remove(spec).map_or(0.0, med_f64);
            let dec_cpu_ms = dec_cpu_samples.remove(spec).map_or(0.0, med_f64);
            stats.insert(
                spec.clone(),
                Stat {
                    file: entry.name.clone(),
                    category: entry.category.clone(),
                    codec: spec.clone(),
                    raw_bytes: raw,
                    out_bytes: out_sizes.get(spec).copied().unwrap_or(0),
                    enc_med_ms,
                    enc_iqr_ms,
                    dec_med_ms,
                    dec_iqr_ms,
                    enc_cpu_ms,
                    dec_cpu_ms,
                    peak_rss_bytes: rss_map.get(spec).copied().unwrap_or(0),
                    roundtrip_ok: ok,
                },
            );
        }

        let b_z3 = stats.get("zstd:3");
        let b_b11 = stats.get("br:11").or_else(|| stats.get("brotli:11"));
        let b_z22 = stats.get("zstd:22");

        for spec in &codecs {
            let s = &stats[spec];
            let jz3 = win_cell(s, b_z3);
            let jb11 = win_cell(s, b_b11);
            let jz22 = win_cell(s, b_z22);
            let ratio = if s.out_bytes > 0 { raw as f64 / s.out_bytes as f64 } else { 0.0 };
            let enc_bw_pct = if ref_enc_bw > 0.0 { s.enc_mbs() / ref_enc_bw * 100.0 } else { 0.0 };
            let dec_bw_pct = if ref_dec_bw > 0.0 { s.dec_mbs() / ref_dec_bw * 100.0 } else { 0.0 };
            writeln!(
                csv_out,
                "{},{},{},{},{},{:.3},{:.4},{:.4},{:.2},{:.4},{:.4},{:.2},{},{},{},{},{:.4},{:.4},{},{:.2},{:.2}",
                entry.name,
                entry.category,
                raw,
                spec,
                s.out_bytes,
                ratio,
                s.enc_med_ms,
                s.enc_iqr_ms,
                s.enc_mbs(),
                s.dec_med_ms,
                s.dec_iqr_ms,
                s.dec_mbs(),
                s.roundtrip_ok,
                jz3,
                jb11,
                jz22,
                s.enc_cpu_ms,
                s.dec_cpu_ms,
                s.peak_rss_bytes,
                enc_bw_pct,
                dec_bw_pct
            )
            .unwrap();

            let row = agg.entry((entry.category.clone(), spec.clone())).or_default();
            row.0 += 1;
            if s.roundtrip_ok {
                row.1 += s.raw_bytes as u64;
                row.2 += s.out_bytes as u64;
                row.3 += s.enc_med_ms;
                row.4 += s.dec_med_ms;
            } else {
                row.10 += 1;
            }
            if jz3 == "yes" { row.5 += 1; }
            if jb11 == "yes" { row.6 += 1; }
            if jz22 == "yes" { row.7 += 1; }
            if let Some(b) = b_b11 {
                if s.roundtrip_ok && b.roundtrip_ok && 10 * s.out_bytes <= b.out_bytes && 10.0 * s.enc_med_ms <= b.enc_med_ms {
                    row.8 += 1;
                }
            }
            if let Some(b) = b_z22 {
                if s.roundtrip_ok && b.roundtrip_ok && 10 * s.out_bytes <= b.out_bytes && 10.0 * s.enc_med_ms <= b.enc_med_ms {
                    row.9 += 1;
                }
            }
            all_stats.push(s.clone());
        }
    }

    let largest_file = entries.iter().max_by_key(|e| std::fs::metadata(&e.path).map(|m| m.len()).unwrap_or(0)).map(|e| e.name.as_str());
    let cats: Vec<String> = entries.iter().map(|e| e.category.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    let pairs: Vec<(&str, &str)> = [
        ("v7:auto", "zstd:3"),
        ("v7:l6", "zstd:3"),
        ("v7:l8", "br:11"),
        ("v7:ultra", "br:11"),
        ("v7:ultra", "zstd:22"),
    ]
    .into_iter()
    .filter(|(c, b)| codecs.iter().any(|x| x == c) && codecs.iter().any(|x| x == b))
    .collect();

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
    if bw.probe_bytes > 0 {
        writeln!(
            sum_out,
            "\n_Bandwidth ceiling ({} MiB DRAM probe): `memcpy` ST `{:.1}` MB/s, write ST `{:.1}` MB/s, `memcpy` MT({}) `{:.1}` MB/s, write MT `{:.1}` MB/s._",
            bw.probe_bytes / (1024 * 1024), bw.memcpy_st_mbs, bw.write_st_mbs, bw.threads, bw.memcpy_mt_mbs, bw.write_mt_mbs
        )
        .unwrap();
    }
    writeln!(
        sum_out,
        "\n| Category | Codec | Files | Raw B | Out B | Ratio | Enc MB/s | Dec MB/s | Dec %BW | Fail | Joint vs zstd:3 | Joint vs br:11 | Joint vs zstd:22 | 10x(s+e) br:11 | 10x(s+e) zstd:22 |"
    )
    .unwrap();
    writeln!(sum_out, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|").unwrap();
    for ((cat, spec), (n, raw, out, enc_ms, dec_ms, jz3, jb11, jz22, t10b, t10z, fails)) in agg {
        let mb = raw as f64 / 1e6;
        let dec_mbs = if dec_ms > 0.0 { mb / (dec_ms / 1e3) } else { 0.0 };
        let dec_bw = if ref_dec_bw > 0.0 { dec_mbs / ref_dec_bw * 100.0 } else { 0.0 };
        writeln!(
            sum_out,
            "| {cat} | `{spec}` | {n} | {raw} | {out} | {:.3} | {:.2} | {:.2} | {:.1}% | {fails} | {jz3}/{n} | {jb11}/{n} | {jz22}/{n} | {t10b}/{n} | {t10z}/{n} |",
            if out > 0 { raw as f64 / out as f64 } else { 0.0 },
            if enc_ms > 0.0 { mb / (enc_ms / 1e3) } else { 0.0 },
            dec_mbs,
            dec_bw,
        )
        .unwrap();
    }

    if !pairs.is_empty() {
        writeln!(sum_out, "\n### Section 7 Comparisons (Aggregate, Equal-Weight, Tails, Excl-Largest)\n").unwrap();
        writeln!(sum_out, "| Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Cat Δ% | sm / se / joint | Size Δ p10/p50/p90/worst | Excl-Largest Δ% |").unwrap();
        writeln!(sum_out, "|---|---:|---:|---:|---:|---:|---:|").unwrap();
        for &(c, b) in &pairs {
            if let Some(p) = eval_pair(&all_stats, c, b, None, None) {
                let ex_l = largest_file
                    .and_then(|lf| eval_pair(&all_stats, c, b, Some(lf), None))
                    .map_or("-".to_string(), |r| format!("{:+.2}%", r.size_delta_pct));
                writeln!(
                    sum_out,
                    "| `{c}` vs `{b}` | {} ({}/{}) | {:+.2}% | {:+.2}% | {}/{} / {} / {} | {:+.2}% / {:+.2}% / {:+.2}% / {:+.2}% | {ex_l} |",
                    p.n_total, p.n_pass, p.n_fail, p.size_delta_pct, p.eq_cat_delta_pct,
                    p.smaller, p.n_total, p.size_enc, p.strict_joint,
                    p.d_p10, p.d_p50, p.d_p90, p.d_worst
                ).unwrap();
            }
        }
    }

    if let Some(jp) = json_path {
        let mut js = String::from("{\n");
        let (_, peak_rss) = sample_rusage();
        js.push_str(&format!(
            "  \"meta\": {{\"threads\":{},\"mt_dec\":{},\"rounds\":{},\"warmup\":{},\"seed\":{},\"shuffle_files\":{},\"zstd_mt\":{},\"zstd_mt_skipped\":{},\"rss_after_bw_probe_bytes\":{},\"proc_peak_rss_bytes\":{},\"largest_file\":{}}},\n",
            threads, mt_dec, rounds, warmup, seed, shuffle_files, zstd_mt, zstd_mt_skipped, rss_after_bw_probe, peak_rss,
            largest_file.map_or("null".to_string(), json_esc)
        ));
        unsafe {
            js.push_str(&format!(
                "  \"versions\": {{\"zstd\":{},\"brotli\":\"{:#x}\",\"lz4\":{},\"lzma\":{},\"zlib\":{},\"bz2\":{},\"lzfse\":{}}},\n",
                ZSTD_versionNumber(), BrotliEncoderVersion(), LZ4_versionNumber(), lzma_version_number(),
                json_esc(&zlib_ver), json_esc(&bz2_ver), json_esc(lzfse_ver)
            ));
        }
        js.push_str(&format!(
            "  \"bw_ceiling\": {{\"probe_bytes\":{},\"memcpy_st_mbs\":{:.2},\"write_st_mbs\":{:.2},\"memcpy_mt_mbs\":{:.2},\"write_mt_mbs\":{:.2},\"threads\":{}}},\n",
            bw.probe_bytes, bw.memcpy_st_mbs, bw.write_st_mbs, bw.memcpy_mt_mbs, bw.write_mt_mbs, bw.threads
        ));
        js.push_str("  \"comparisons\": {\n");
        for (pi, &(c, b)) in pairs.iter().enumerate() {
            if let Some(p) = eval_pair(&all_stats, c, b, None, None) {
                if pi > 0 { js.push_str(",\n"); }
                js.push_str(&format!("    {}: {{\"all\": ", json_esc(&format!("{c}_vs_{b}"))));
                write_pair_json(&mut js, &p);
                if let Some(lf) = largest_file {
                    if let Some(pl) = eval_pair(&all_stats, c, b, Some(lf), None) {
                        js.push_str(", \"excl_largest\": ");
                        write_pair_json(&mut js, &pl);
                    }
                }
                js.push_str(", \"excl_each_category\": {");
                let mut first = true;
                for cat in &cats {
                    if let Some(pc) = eval_pair(&all_stats, c, b, None, Some(cat)) {
                        if !first { js.push(','); }
                        first = false;
                        js.push_str(&format!("{}: ", json_esc(cat)));
                        write_pair_json(&mut js, &pc);
                    }
                }
                js.push_str("}}");
            }
        }
        js.push_str("\n  }\n}\n");
        std::fs::write(jp, js).expect("write json");
    }
}
