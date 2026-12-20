//! Equal-transform control study on the frozen `phase4-checkpoint` (`PZS\x07`) snapshot.
//! Separates pre-transform gains from LZ/entropy backend gains by compressing identical
//! transformed byte streams with `zstd:3`, `zstd:22`, `br:11`, `v7_inner:l3`, and `v7_inner:l9`
//! (plus `lzx:6` on legacy `table:6` and `raster:6` intermediate streams).
//! Every transform inverse and every backend decode is verified byte-exact.
use prism_lzx::v7::dense::DenseEncoder;
use prism_lzx::v7::fast::FastEncoder;
use prism_lzx::v7::frame::{decompress_limited, write_header, write_varint, V7Options};
use prism_lzx::v7::{bcj, text_v2};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

extern "C" {
    fn ZSTD_versionNumber() -> u32;
    fn ZSTD_compressBound(n: usize) -> usize;
    fn ZSTD_compress(dst: *mut u8, cap: usize, src: *const u8, n: usize, level: i32) -> usize;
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
}

const BACKENDS: &[&str] = &["zstd:3", "zstd:22", "br:11", "v7_inner:l3", "v7_inner:l9"];

fn varint_len(v: usize) -> usize {
    let mut tmp = Vec::with_capacity(10);
    write_varint(&mut tmp, v as u64);
    tmp.len()
}

fn encode_v7_inner(data: &[u8], level: u8) -> Vec<u8> {
    let opts = V7Options {
        checksum: false,
        ..V7Options::for_level(level, data.len())
    };
    let mut frame = Vec::with_capacity(data.len().min(64 * 1024) + 32);
    write_header(&mut frame, 0, opts.window_log, Some(data.len() as u64));
    if opts.dense {
        DenseEncoder::new(opts).encode_all(data, &mut frame);
    } else {
        FastEncoder::new(opts).encode_all(data, &mut frame);
    }
    frame
}

fn encode_backend(spec: &str, data: &[u8]) -> Vec<u8> {
    let n = data.len();
    unsafe {
        match spec {
            "zstd:3" | "zstd:22" => {
                let level: i32 = spec[5..].parse().unwrap();
                let cap = ZSTD_compressBound(n);
                let mut out = Vec::with_capacity(cap);
                let w = ZSTD_compress(out.as_mut_ptr(), cap, data.as_ptr(), n, level);
                assert_eq!(ZSTD_isError(w), 0, "ZSTD_compress failed");
                out.set_len(w);
                out
            }
            "br:11" => {
                let mut size = BrotliEncoderMaxCompressedSize(n);
                let mut out = Vec::with_capacity(size);
                assert_eq!(
                    BrotliEncoderCompress(11, 24, 0, n, data.as_ptr(), &mut size, out.as_mut_ptr()),
                    1,
                    "BrotliEncoderCompress failed"
                );
                out.set_len(size);
                out
            }
            "lzx:6" => prism_lzx::compress(data, 6),
            "v7_inner:l3" => encode_v7_inner(data, 3),
            "v7_inner:l9" => encode_v7_inner(data, 9),
            _ => panic!("unknown backend: {spec}"),
        }
    }
}

fn decode_backend(spec: &str, frame: &[u8], expected_len: usize) -> Vec<u8> {
    match spec {
        "zstd:3" | "zstd:22" => unsafe {
            let mut out = Vec::with_capacity(expected_len);
            let got = ZSTD_decompress(out.as_mut_ptr(), expected_len, frame.as_ptr(), frame.len());
            assert_eq!(ZSTD_isError(got), 0, "ZSTD_decompress failed");
            assert_eq!(got, expected_len);
            out.set_len(got);
            out
        },
        "br:11" => unsafe {
            let mut out = Vec::with_capacity(expected_len);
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
        "lzx:6" => prism_lzx::decompress(frame).expect("lzx:6 decompress"),
        "v7_inner:l3" | "v7_inner:l9" => {
            decompress_limited(frame, expected_len).expect("v7_inner decompress")
        }
        _ => panic!("unknown backend: {spec}"),
    }
}

fn verify_v7_e2e(raw: &[u8]) -> (usize, usize) {
    let a = prism_lzx::v7::compress(raw, 3);
    assert_eq!(prism_lzx::v7::decompress(&a, raw.len()).unwrap(), raw, "v7:auto mismatch");
    let u = prism_lzx::v7::compress(raw, 9);
    assert_eq!(prism_lzx::v7::decompress(&u, raw.len()).unwrap(), raw, "v7:ultra mismatch");
    (a.len(), u.len())
}

struct TxCase {
    transform: &'static str,
    mode: String,
    transformed: Vec<u8>,
    meta_bytes: usize,
    fixed_prefix: usize,
    include_payload_len: bool,
    fwd_ms: f64,
    legacy_lzx6_payload: Option<usize>,
}

fn prepare_bcj(raw: &[u8]) -> Option<TxCase> {
    let t0 = Instant::now();
    let mode = bcj::probe(raw)?;
    let (transformed, meta) = bcj::forward(raw, mode)?;
    let fwd_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(bcj::inverse(&transformed, &meta, raw.len()).unwrap(), raw, "bcj inverse mismatch");
    let fixed_prefix = varint_len(raw.len()) + 1 + varint_len(meta.len()) + meta.len();
    Some(TxCase {
        transform: "bcj",
        mode: mode.to_string(),
        transformed,
        meta_bytes: meta.len(),
        fixed_prefix,
        include_payload_len: true,
        fwd_ms,
        legacy_lzx6_payload: None,
    })
}

fn prepare_text_v2(raw: &[u8]) -> Option<TxCase> {
    let t0 = Instant::now();
    let mode = text_v2::probe(raw)?;
    let (transformed, meta) = text_v2::forward(raw, mode)?;
    let fwd_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        text_v2::inverse(&transformed, &meta, raw.len()).unwrap(),
        raw,
        "text_v2 inverse mismatch"
    );
    let fixed_prefix = varint_len(raw.len()) + 1 + varint_len(meta.len()) + meta.len();
    Some(TxCase {
        transform: "text_v2",
        mode: mode.to_string(),
        transformed,
        meta_bytes: meta.len(),
        fixed_prefix,
        include_payload_len: true,
        fwd_ms,
        legacy_lzx6_payload: None,
    })
}

fn prepare_table_v5(raw: &[u8]) -> Option<TxCase> {
    let t0 = Instant::now();
    let frame = prism_lzx::table::compress(raw);
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(prism_lzx::table::decompress(&frame, raw.len()).unwrap(), raw, "table:6 mismatch");
    if !frame.starts_with(&prism_lzx::table::MAGIC) {
        return None;
    }
    let mut hdr = prism_lzx::table::MAGIC.len();
    let got = prism_lzx::read_varint(&frame, &mut hdr).unwrap();
    assert_eq!(got, raw.len() as u64);
    let columns = prism_lzx::decompress(&frame[hdr..]).unwrap();
    Some(TxCase {
        transform: "table_v5",
        mode: "col".into(),
        transformed: columns,
        meta_bytes: 0,
        fixed_prefix: hdr,
        include_payload_len: false,
        fwd_ms: total_ms,
        legacy_lzx6_payload: Some(frame.len() - hdr),
    })
}

fn prepare_raster_v6(raw: &[u8]) -> Option<TxCase> {
    let t0 = Instant::now();
    let frame = prism_lzx::raster::compress(raw);
    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(prism_lzx::raster::decompress(&frame, raw.len()).unwrap(), raw, "raster:6 mismatch");
    if !frame.starts_with(&prism_lzx::raster::MAGIC) {
        return None;
    }
    let hdr = prism_lzx::raster::MAGIC.len();
    let filtered = prism_lzx::decompress(&frame[hdr..]).unwrap();
    Some(TxCase {
        transform: "raster_v6",
        mode: "filter".into(),
        transformed: filtered,
        meta_bytes: 0,
        fixed_prefix: hdr,
        include_payload_len: false,
        fwd_ms: total_ms,
        legacy_lzx6_payload: Some(frame.len() - hdr),
    })
}

fn list_dir_sorted(dir: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {dir}: {e}"))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file() && p.file_name().is_some_and(|n| n != "manifest.tsv"))
        .collect();
    v.sort();
    v
}

fn run_file(
    out: &mut dyn Write,
    group: &str,
    path: &Path,
    tx_name: &'static str,
    tx_opt: Option<TxCase>,
) {
    let name = path.file_name().unwrap().to_string_lossy();
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (v7_auto, v7_ultra) = verify_v7_e2e(&raw);
    let Some(tx) = tx_opt else {
        for &b in BACKENDS {
            let r = encode_backend(b, &raw);
            assert_eq!(decode_backend(b, &r, raw.len()), raw, "{b} raw mismatch on {name}");
            writeln!(
                out,
                "{group},{name},{},{tx_name},none,{},0,0,{b},{},{},{},0,0.00,{v7_auto},{v7_ultra},0.000,0.000,0.000,true",
                raw.len(),
                raw.len(),
                r.len(),
                r.len(),
                r.len()
            )
            .unwrap();
        }
        return;
    };

    let mut specs: Vec<&str> = BACKENDS.to_vec();
    if tx.legacy_lzx6_payload.is_some() {
        specs.push("lzx:6");
    }

    for &b in &specs {
        let raw_b = encode_backend(b, &raw);
        assert_eq!(decode_backend(b, &raw_b, raw.len()), raw, "{b} raw mismatch on {name}");

        let t_enc = Instant::now();
        let tx_b = encode_backend(b, &tx.transformed);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        let t_dec = Instant::now();
        let dec = decode_backend(b, &tx_b, tx.transformed.len());
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        assert_eq!(dec, tx.transformed, "{b} tx mismatch on {name}");

        if b == "lzx:6" {
            if let Some(exp) = tx.legacy_lzx6_payload {
                assert_eq!(tx_b.len(), exp, "lzx:6 payload mismatch vs legacy frame on {name}");
            }
        }
        let prefix = tx.fixed_prefix + if tx.include_payload_len { varint_len(tx_b.len()) } else { 0 };
        let tx_total = prefix + tx_b.len();
        let gain = raw_b.len() as isize - tx_total as isize;
        let gain_pct = if raw_b.is_empty() { 0.0 } else { gain as f64 * 100.0 / raw_b.len() as f64 };
        writeln!(
            out,
            "{group},{name},{},{},{},{},{},{prefix},{b},{},{},{tx_total},{gain},{gain_pct:.2},{v7_auto},{v7_ultra},{:.3},{enc_ms:.3},{dec_ms:.3},true",
            raw.len(),
            tx.transform,
            tx.mode,
            tx.transformed.len(),
            tx.meta_bytes,
            raw_b.len(),
            tx_b.len(),
            tx.fwd_ms
        )
        .unwrap();
    }
    eprintln!(
        "ok {group}/{name}: raw={} tx={}({}) -> {}B meta={}B v7=({v7_auto},{v7_ultra})",
        raw.len(),
        tx.transform,
        tx.mode,
        tx.transformed.len(),
        tx.meta_bytes
    );
}

fn main() {
    let csv_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "lab/realworld/v7_bench/evidence/phase4/equal_transform_control.csv".into());
    if let Some(parent) = Path::new(&csv_path).parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    unsafe {
        eprintln!(
            "equal_transform_ctrl: phase4-checkpoint zstd={} brotli={:#x}",
            ZSTD_versionNumber(),
            BrotliEncoderVersion()
        );
    }
    let mut out = std::fs::File::create(&csv_path).expect("create csv");
    writeln!(
        out,
        "group,file,raw_bytes,transform,mode,transformed_bytes,meta_bytes,prefix_bytes,backend,raw_backend_bytes,tx_payload_bytes,tx_total_bytes,tx_gain_bytes,tx_gain_pct,v7_auto_bytes,v7_ultra_bytes,fwd_ms,enc_ms,dec_ms,roundtrip_ok"
    )
    .unwrap();

    for p in ["target/nontable/sqlite3.exe", "target/w-inmem/dev-extra/arm64_bin.macho"] {
        let path = PathBuf::from(p);
        let raw = std::fs::read(&path).unwrap();
        run_file(&mut out, "bcj", &path, "bcj", prepare_bcj(&raw));
    }

    let mut text_files: Vec<(&str, PathBuf)> = Vec::new();
    for p in list_dir_sorted("target/text.uZhazno8/web") {
        text_files.push(("text_web_dev", p));
    }
    for p in list_dir_sorted("target/text.uZhazno8/hold") {
        text_files.push(("text_web_hold", p));
    }
    text_files.push(("text_nontable", PathBuf::from("target/nontable/pg1342.txt")));
    text_files.push(("text_dev_extra", PathBuf::from("target/w-inmem/dev-extra/rust_source.rs")));
    for (grp, path) in text_files {
        let raw = std::fs::read(&path).unwrap();
        run_file(&mut out, grp, &path, "text_v2", prepare_text_v2(&raw));
    }

    for p in list_dir_sorted("target/field-fresh") {
        let raw = std::fs::read(&p).unwrap();
        run_file(&mut out, "table_v5_prod", &p, "table_v5", prepare_table_v5(&raw));
    }
    for p in list_dir_sorted("target/more-stations") {
        let raw = std::fs::read(&p).unwrap();
        run_file(&mut out, "table_v5_ctrl", &p, "table_v5", prepare_table_v5(&raw));
    }

    for name in ["tulips.pgm", "group.pgm", "testorig.ppm", "ordinary.bmp", "QCIF_00.bmp"] {
        let path = PathBuf::from("target/nontable").join(name);
        let raw = std::fs::read(&path).unwrap();
        run_file(&mut out, "raster_v6", &path, "raster_v6", prepare_raster_v6(&raw));
    }

    eprintln!("wrote {csv_path}");
}
