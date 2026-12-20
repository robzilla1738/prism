//! Single-thread, in-memory comparison against the installed native libraries.
//! Usage: compare ROUNDS lzx:9,zstd:14,br:9 FILE...
use std::time::Instant;

extern "C" {
    fn ZSTD_compressBound(n: usize) -> usize;
    fn ZSTD_compress(dst: *mut u8, cap: usize, src: *const u8, n: usize, level: i32) -> usize;
    fn ZSTD_decompress(dst: *mut u8, cap: usize, src: *const u8, n: usize) -> usize;
    fn ZSTD_versionNumber() -> u32;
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
}

pub(crate) fn encode(codec: &str, level: i32, data: &[u8]) -> Vec<u8> {
    let n = data.len();
    // SAFETY: each native encoder gets a fresh allocation of its advertised bound.
    // Only expose bytes it reports as initialized after checking for errors.
    unsafe {
        match codec {
            #[cfg(not(legacy_lzx))]
            "raster" => prism_lzx::raster::compress(data),
            #[cfg(not(legacy_lzx))]
            "table" => prism_lzx::table::compress(data),
            #[cfg(not(legacy_lzx))]
            "text" => prism_lzx::text::compress(data),
            "lzx" => prism_lzx::compress(data, level),
            "zstd" => {
                let mut out = Vec::with_capacity(ZSTD_compressBound(n));
                let written =
                    ZSTD_compress(out.as_mut_ptr(), out.capacity(), data.as_ptr(), n, level);
                assert!(written <= out.capacity());
                out.set_len(written);
                out
            }
            "br" => {
                let mut size = BrotliEncoderMaxCompressedSize(n);
                let mut out = Vec::with_capacity(size);
                assert_eq!(
                    BrotliEncoderCompress(
                        level,
                        24,
                        0,
                        n,
                        data.as_ptr(),
                        &mut size,
                        out.as_mut_ptr()
                    ),
                    1
                );
                assert!(size <= out.capacity());
                out.set_len(size);
                out
            }
            _ => panic!("unknown codec"),
        }
    }
}

pub(crate) fn decode(codec: &str, data: &[u8], len: usize) -> Vec<u8> {
    #[cfg(not(legacy_lzx))]
    if codec == "raster" {
        return prism_lzx::raster::decompress(data, len).unwrap();
    }
    #[cfg(not(legacy_lzx))]
    if codec == "table" {
        return prism_lzx::table::decompress(data, len).unwrap();
    }
    #[cfg(not(legacy_lzx))]
    if codec == "text" {
        return prism_lzx::text::decompress(data, len).unwrap();
    }
    if codec == "lzx" {
        return prism_lzx::decompress(data).unwrap();
    }
    let mut out = Vec::with_capacity(len);
    // SAFETY: capacity is the original size, checked against the decoder result.
    unsafe {
        if codec == "zstd" {
            assert_eq!(
                ZSTD_decompress(out.as_mut_ptr(), len, data.as_ptr(), data.len()),
                len
            );
        } else {
            let mut size = len;
            assert_eq!(
                BrotliDecoderDecompress(data.len(), data.as_ptr(), &mut size, out.as_mut_ptr()),
                1
            );
            assert_eq!(size, len);
        }
        out.set_len(len);
    }
    out
}

fn main() {
    let mut args = std::env::args().skip(1);
    let rounds: usize = args.next().unwrap().parse().unwrap();
    let specs = args.next().unwrap();
    let mut order: Vec<_> = specs.split(',').collect();
    let paths: Vec<_> = args.collect();
    let files: Vec<_> = paths
        .iter()
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    let mut breakdown = std::env::var_os("PRISM_FILE_SIZES").map(|path| {
        use std::io::Write;
        let mut file = std::fs::File::create_new(path).unwrap();
        writeln!(file, "codec,file,input_bytes,output_bytes").unwrap();
        file
    });
    assert!(rounds > 0 && !files.is_empty());
    eprintln!(
        "zstd {} brotli {:#x}",
        unsafe { ZSTD_versionNumber() },
        unsafe { BrotliEncoderVersion() }
    );
    println!("round,codec,input_bytes,output_bytes,encode_ns,decode_ns");
    for round in 0..=rounds {
        for spec in &order {
            let (codec, level) = spec.split_once(':').unwrap();
            let level: i32 = level.parse().unwrap();
            assert!(match codec {
                "lzx" | "zstd" => (1..=22).contains(&level),
                #[cfg(not(legacy_lzx))]
                "table" | "raster" => level == 6,
                #[cfg(not(legacy_lzx))]
                "text" => level == 22,
                "br" => (0..=11).contains(&level),
                _ => false,
            });
            let (mut raw, mut packed, mut enc, mut dec) = (0, 0, 0, 0);
            for (path, data) in paths.iter().zip(&files) {
                let start = Instant::now();
                let frame = encode(codec, level, data);
                enc += start.elapsed().as_nanos();
                let start = Instant::now();
                let restored = decode(codec, &frame, data.len());
                dec += start.elapsed().as_nanos();
                assert!(restored == *data, "{spec} round trip failed");
                if round == 0 {
                    if let Some(file) = &mut breakdown {
                        use std::io::Write;
                        let name = std::path::Path::new(path)
                            .file_name()
                            .unwrap()
                            .to_string_lossy();
                        writeln!(
                            file,
                            "{spec},\"{}\",{},{}",
                            name.replace('"', "\"\""),
                            data.len(),
                            frame.len()
                        )
                        .unwrap();
                    }
                }
                raw += data.len();
                packed += frame.len();
            }
            println!("{round},{spec},{raw},{packed},{enc},{dec}");
        }
        order.rotate_left(1);
    }
}
