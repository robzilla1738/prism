//! Production-grade adversarial, corruption, bounds, differential, and cross-version
//! verification suite for Prism PZS v1–v7 decoders and streaming APIs.
//!
//! Pure safe Rust, self-contained synthetic inputs (no external fixtures required).
#![forbid(unsafe_code)]

use std::io::{Cursor, Read, Write};

use prism_lzx::v7::{
    audio, bcj, bwt_cm, checksum, frame, numeric_vec, raster_v2, records, router, table_v2,
    text_v2, FrameFlags, TransformId, V7Decoder, V7Encoder, V7Options, MAGIC,
};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            let k = chunk.len();
            chunk.copy_from_slice(&b[..k]);
        }
    }
}

fn decode_stream(bytes: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut dec = V7Decoder::new_limited(Cursor::new(bytes), max_out).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
    dec.ensure_eof().map_err(|e| e.to_string())?;
    Ok(out)
}

fn make_csv() -> Vec<u8> {
    let mut s = String::from("ts,sensor,lat,lon,temp,status\n");
    for i in 0..400usize {
        s.push_str(&format!(
            "2026-01-01T{:02}:{:02}:{:02}Z,s{:02},{:.4},{:.4},{:.2},{}\n",
            (i / 60) % 24,
            i % 60,
            (i * 7) % 60,
            i % 5,
            33.5 + (i as f64) * 0.001,
            -86.8 - (i as f64) * 0.0005,
            20.0 + ((i % 17) as f64) * 0.25,
            if i % 3 == 0 { "ok" } else { "warn" }
        ));
    }
    s.into_bytes()
}

fn make_jsonl() -> Vec<u8> {
    let mut s = String::new();
    for i in 0..240usize {
        let u = format!("u-{i:04}-{:06x}", i.wrapping_mul(2654435761) & 0xFF_FFFF);
        s.push_str(&format!(
            "{{\"ts\":\"2026-01-01T00:{:02}:{:02}Z\",\"id\":\"{u}\",\"dup\":\"{u}\",\"n\":{},\"ok\":true}}\n",
            (i / 60) % 60,
            i % 60,
            i * 3
        ));
    }
    s.into_bytes()
}

fn make_html() -> Vec<u8> {
    let mut s = String::from("<!doctype html><html><head><title>Test</title></head><body>\n");
    for i in 0..160usize {
        s.push_str(&format!(
            "<div class=\"item\" data-id=\"{i}\"><a href=\"https://example.org/p/{i}\">Paragraph {i}: lorem ipsum dolor sit amet.</a></div>\n"
        ));
    }
    s.push_str("</body></html>\n");
    s.into_bytes()
}

fn make_pgm(w: usize, h: usize) -> Vec<u8> {
    let mut v = format!("P5\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let p = ((x * 3 + y * 5) ^ ((x ^ y) >> 1)) as u8;
            v.push(p);
        }
    }
    v
}

fn make_wav(samples: usize) -> Vec<u8> {
    let data_bytes = (samples * 4) as u32; // stereo 16-bit
    let mut v = Vec::with_capacity(44 + data_bytes as usize);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes()); // PCM
    v.extend_from_slice(&2u16.to_le_bytes()); // stereo
    v.extend_from_slice(&44100u32.to_le_bytes());
    v.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    v.extend_from_slice(&4u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        let t = i as f64 * 0.03;
        let l = (t.sin() * 12000.0) as i16;
        let r = ((t * 1.002).sin() * 11500.0) as i16;
        v.extend_from_slice(&l.to_le_bytes());
        v.extend_from_slice(&r.to_le_bytes());
    }
    v
}

fn make_f32_vec(count: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(count * 4);
    for i in 0..count {
        let x = 100.0f32 + (i as f32) * 0.01 + ((i as f32) * 0.1).sin();
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

fn make_x86_stub(len: usize) -> Vec<u8> {
    let mut v = vec![0x90u8; len];
    v[..4].copy_from_slice(b"\x7fELF");
    let mut i = 16;
    while i + 5 < len {
        v[i] = if (i & 8) == 0 { 0xE8 } else { 0xE9 };
        let tgt = ((i.wrapping_mul(17)) & 0x3FF) as i32;
        v[i + 1..i + 5].copy_from_slice(&tgt.wrapping_sub(i as i32).to_le_bytes());
        i += 11;
    }
    v
}

fn wrap_single_block(tid: TransformId, raw_len: usize, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    frame::write_varint(&mut body, raw_len as u64);
    body.extend_from_slice(payload);
    let mut out = Vec::new();
    frame::write_header(
        &mut out,
        FrameFlags::HAS_CONTENT_SIZE | FrameFlags::HAS_CHECKSUM,
        18,
        Some(raw_len as u64),
    );
    frame::write_block(&mut out, tid, true, &body);
    frame::write_footer(&mut out, true, 0);
    out
}

fn all_seed_frames() -> Vec<(&'static str, Vec<u8>, Vec<u8>)> {
    let mut seeds = Vec::new();
    let mut rng = Rng(0xA5A5_1234_5678_9ABC);

    // Raw incompressible
    let mut rand_buf = vec![0u8; 8192];
    rng.fill_bytes(&mut rand_buf);
    seeds.push(("raw_l3", router::compress(&rand_buf, 3), rand_buf));

    // RLE uniform
    let rle_buf = vec![0x42u8; 16384];
    seeds.push(("rle_l3", router::compress(&rle_buf, 3), rle_buf));

    // Structured / domain inputs across L3 (auto) and L9 (ultra/BWT-CM)
    let csv = make_csv();
    seeds.push(("csv_l3", router::compress(&csv, 3), csv.clone()));
    seeds.push(("csv_l9", router::compress(&csv, 9), csv));

    let jsonl = make_jsonl();
    seeds.push(("jsonl_l3", router::compress(&jsonl, 3), jsonl.clone()));
    seeds.push(("jsonl_l9", router::compress(&jsonl, 9), jsonl));

    let html = make_html();
    seeds.push(("html_l3", router::compress(&html, 3), html.clone()));
    seeds.push(("html_l8", router::compress(&html, 8), html.clone()));
    seeds.push(("html_l9", router::compress(&html, 9), html));

    let pgm = make_pgm(64, 64);
    seeds.push(("pgm_l3", router::compress(&pgm, 3), pgm.clone()));
    seeds.push(("pgm_l9", router::compress(&pgm, 9), pgm));

    let wav = make_wav(2048);
    seeds.push(("wav_l3", router::compress(&wav, 3), wav.clone()));
    seeds.push(("wav_l9", router::compress(&wav, 9), wav));

    let f32s = make_f32_vec(1024);
    seeds.push(("f32_l3", router::compress(&f32s, 3), f32s));

    let x86 = make_x86_stub(4096);
    seeds.push(("x86_l3", router::compress(&x86, 3), x86));

    // Streaming encoder frame (exercises cross-chunk V7Encoder path)
    let mut mixed = make_csv();
    mixed.extend_from_slice(&make_jsonl());
    let mut s_out = Vec::new();
    let mut enc = V7Encoder::new(&mut s_out, V7Options::for_level(3, 0));
    enc.write_all(&mixed[..mixed.len() / 3]).unwrap();
    enc.write_all(&mixed[mixed.len() / 3..]).unwrap();
    enc.finish().unwrap();
    seeds.push(("stream_l3", s_out, mixed));

    // Segmented MT frame
    let mut big = make_html();
    while big.len() < 300_000 {
        let len = big.len();
        big.extend_from_within(0..len.min(64_000));
    }
    let mt_frame = router::compress_mt(&big, 3, 2);
    seeds.push(("segmented_mt", mt_frame, big));

    // Direct standalone BwtCm wrapper if probe/compress succeeds
    let html2 = make_html();
    if let Some(p) = bwt_cm::compress(&html2, 9) {
        let mut f = Vec::new();
        frame::write_header(&mut f, FrameFlags::HAS_CONTENT_SIZE | FrameFlags::HAS_CHECKSUM, 18, Some(html2.len() as u64));
        let mut body = Vec::new();
        frame::write_varint(&mut body, html2.len() as u64);
        body.extend_from_slice(&p);
        frame::write_block(&mut f, TransformId::BwtCm, true, &body);
        frame::write_footer(&mut f, true, checksum::crc32c(&html2));
        seeds.push(("bwt_cm_direct", f, html2));
    }

    // Legacy empty input
    seeds.push(("empty_l3", router::compress(&[], 3), Vec::new()));

    // Phase 9 synthetic seeds: RIFX BE WAV, periodic i32 WAV, FLLR zero-padded WAV,
    // PFM float raster (submode=0/1), OS/2 dib=12 4-bit BMP, synthetic safetensors
    // (PLANE_PACK_PAL / PLANE_HUFF8), and 48K random + repeated copy (DFast2 step cap + nseq==1).
    let rifx_wav = make_rifx_wav(1024);
    seeds.push(("rifx_wav_l3", router::compress(&rifx_wav, 3), rifx_wav.clone()));
    seeds.push(("rifx_wav_l6", router::compress(&rifx_wav, 6), rifx_wav));

    let fllr_wav = make_fllr_wav(512);
    seeds.push(("fllr_wav_l3", router::compress(&fllr_wav, 3), fllr_wav));

    let periodic_i32 = make_periodic_i32_wav(2048);
    seeds.push(("periodic_i32_l3", router::compress(&periodic_i32, 3), periodic_i32));

    let pfm_dedup = make_pfm_dedup(64, 32);
    seeds.push(("pfm_dedup_l3", router::compress(&pfm_dedup, 3), pfm_dedup.clone()));
    seeds.push(("pfm_dedup_l9", router::compress(&pfm_dedup, 9), pfm_dedup));

    let os2_bmp4 = make_os2_bmp4(64, 32);
    seeds.push(("os2_bmp4_l6", router::compress(&os2_bmp4, 6), os2_bmp4));

    let st_f32 = make_safetensors_f32_pal(4096);
    seeds.push(("safetensors_pal_l3", router::compress(&st_f32, 3), st_f32));

    let mixed_copy = make_random_then_repeat();
    seeds.push(("mixed_copy_l3", router::compress(&mixed_copy, 3), mixed_copy));

    // Phase 10 synthetic seeds: small ASCII (huff1 lmode=7 + SEQ_CMD_SPLIT3=5),
    // sparse zero-stripped FP32 / .npy FP64 (CHUNK_ZERO_STRIP=0x80), 8-bit indexed
    // palette BMP (MODE_BMP_IDX=12), and small 16-bit PGM (MODE_PNM16 at L3).
    let split3_small = make_split3_huff1_sample();
    seeds.push(("split3_huff1_l3", router::compress(&split3_small, 3), split3_small));

    let sparse_fp32 = make_sparse_fp32(4101);
    seeds.push(("sparse_fp32_l3", router::compress(&sparse_fp32, 3), sparse_fp32));

    let sparse_npy64 = make_sparse_npy_fp64(4103);
    seeds.push(("sparse_npy64_l3", router::compress(&sparse_npy64, 3), sparse_npy64));

    let bmp_idx8 = make_bmp_idx8(127, 64);
    seeds.push(("bmp_idx8_l3", router::compress(&bmp_idx8, 3), bmp_idx8.clone()));
    seeds.push(("bmp_idx8_l9", router::compress(&bmp_idx8, 9), bmp_idx8));

    let small_pnm16 = make_small_pnm16(20, 100);
    seeds.push(("small_pnm16_l3", router::compress(&small_pnm16, 3), small_pnm16));

    // Phase 11 synthetic seeds: >256-color flat 24-bit TGA atlas (MODE_PIX_CACHE=13)
    // and JSONL with nullable numeric + split composite columns (COL_NULLABLE=9 / COL_SPLIT=10).
    let tga_atlas = make_tga_pix_cache_atlas(64, 64);
    seeds.push(("tga_pix_cache_l3", router::compress(&tga_atlas, 3), tga_atlas.clone()));
    seeds.push(("tga_pix_cache_l9", router::compress(&tga_atlas, 9), tga_atlas));

    let nullable_split = make_nullable_split_jsonl();
    seeds.push(("nullable_split_l3", router::compress(&nullable_split, 3), nullable_split.clone()));
    seeds.push(("nullable_split_l9", router::compress(&nullable_split, 9), nullable_split));

    seeds
}

fn make_tga_pix_cache_atlas(w: usize, h: usize) -> Vec<u8> {
    let mut v = vec![0u8; 18];
    v[2] = 2; // uncompressed true-color TGA
    v[12..14].copy_from_slice(&(w as u16).to_le_bytes());
    v[14..16].copy_from_slice(&(h as u16).to_le_bytes());
    v[16] = 24;
    v[17] = 0x20; // top-left origin
    for y in 0..h {
        for x in 0..w {
            let cell = ((y / 2) * 16 + (x / 4)) as u32;
            let r = (cell.wrapping_mul(37) & 0xFF) as u8;
            let g = (cell.wrapping_mul(91).wrapping_add(17) & 0xFF) as u8;
            let b = (cell.wrapping_mul(151).wrapping_add(53) & 0xFF) as u8;
            v.extend_from_slice(&[b, g, r]);
        }
    }
    v
}

fn make_nullable_split_jsonl() -> Vec<u8> {
    let mut s = String::new();
    for i in 0..320usize {
        let val = if i % 4 == 0 {
            "null".to_string()
        } else {
            format!("{}", 1000 + i * 7)
        };
        let code = format!("srv-{:02}-zone-{:02}-{}", i % 11, (i * 3) % 7, 200 + i);
        s.push_str(&format!("{{\"n\":{val},\"code\":\"{code}\",\"ok\":true}}\n"));
    }
    s.into_bytes()
}

fn make_wav_8bit(samples: usize) -> Vec<u8> {
    let data_bytes = samples as u32;
    let mut v = Vec::with_capacity(44 + samples);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&22050u32.to_le_bytes());
    v.extend_from_slice(&22050u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&8u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        v.push((128 + ((i * 5) % 60) as i32 - 30) as u8);
    }
    v
}

fn make_split3_huff1_sample() -> Vec<u8> {
    let base = b"fn alpha_beta(val: u32, idx: usize) -> u64 { let acc = (val as u64).wrapping_mul(0x9E37) + idx as u64; acc ^ (acc >> 7) }\n";
    let mut v = Vec::from(&base[..]);
    let mut rng = Rng(0x5F17_3100_CAFE_1234);
    for i in 0..22usize {
        let off = rng.next_usize(base.len() - 28);
        let mlen = 6 + (i % 14) * 2;
        v.extend_from_slice(&base[off..off + mlen.min(base.len() - off)]);
        for _ in 0..(1 + (i % 11)) {
            v.push(b'a' + (rng.next_usize(26) as u8));
        }
    }
    v
}

fn make_sparse_fp32(count: usize) -> Vec<u8> {
    let mut rng = Rng(0xF320_0080_1010_A001);
    let mut v = Vec::with_capacity(count * 4);
    for i in 0..count {
        let u: u32 = match i {
            1 => (-0.0f32).to_bits(),
            2 => f32::INFINITY.to_bits(),
            3 => 0x7fc0_1234,
            4 => 1,
            _ if i % 4 == 0 => 0,
            _ => 0x3f80_0000 | ((rng.next_u64() as u32) & 0x007f_ffff),
        };
        v.extend_from_slice(&u.to_le_bytes());
    }
    v
}

fn make_sparse_npy_fp64(count: usize) -> Vec<u8> {
    let mut rng = Rng(0xF640_0080_1010_B002);
    let mut body = Vec::with_capacity(count * 8);
    for i in 0..count {
        let u: u64 = match i {
            1 => (-0.0f64).to_bits(),
            2 => f64::NEG_INFINITY.to_bits(),
            3 => 0x7ff8_0000_0000_5678,
            4 => 1,
            _ if i % 5 == 0 => 0,
            _ => 0x3ff0_0000_0000_0000 | (rng.next_u64() & 0x000f_ffff_ffff_ffff),
        };
        body.extend_from_slice(&u.to_le_bytes());
    }
    let mut npy = Vec::from(&b"\x93NUMPY\x01\x00"[..]);
    let mut hdr = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({count},), }}").into_bytes();
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(b' ');
    }
    hdr.push(b'\n');
    npy.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    npy.extend_from_slice(&hdr);
    npy.extend_from_slice(&body);
    npy
}

fn make_bmp_idx8(w: usize, h: usize) -> Vec<u8> {
    let stride = (w + 3) & !3;
    let start = 1078u32;
    let fsz = start + (stride * h) as u32;
    let mut v = Vec::with_capacity(fsz as usize);
    v.extend_from_slice(b"BM");
    v.extend_from_slice(&fsz.to_le_bytes());
    v.extend_from_slice(&[0; 4]);
    v.extend_from_slice(&start.to_le_bytes());
    v.extend_from_slice(&40u32.to_le_bytes());
    v.extend_from_slice(&(w as i32).to_le_bytes());
    v.extend_from_slice(&(h as i32).to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&8u16.to_le_bytes());
    v.extend_from_slice(&[0; 24]);
    for i in 0..256u32 {
        let p = i as u8;
        v.extend_from_slice(&[p, p, p, 0]);
    }
    for y in 0..h {
        for x in 0..stride {
            v.push(((x * 2 + y * 3) & 255) as u8);
        }
    }
    v
}

fn make_small_pnm16(w: usize, h: usize) -> Vec<u8> {
    let mut v = format!("P5\n{w} {h}\n65535\n").into_bytes();
    for y in 0..h {
        let val = 65535u16.wrapping_sub((y as u16).wrapping_mul(662));
        for _ in 0..w {
            v.extend_from_slice(&val.to_be_bytes());
        }
    }
    v
}

fn make_rifx_wav(samples: usize) -> Vec<u8> {
    let data_bytes = (samples * 4) as u32;
    let mut v = Vec::with_capacity(44 + data_bytes as usize);
    v.extend_from_slice(b"RIFX");
    v.extend_from_slice(&(36 + data_bytes).to_be_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_be_bytes());
    v.extend_from_slice(&1u16.to_be_bytes());
    v.extend_from_slice(&2u16.to_be_bytes());
    v.extend_from_slice(&44100u32.to_be_bytes());
    v.extend_from_slice(&(44100u32 * 4).to_be_bytes());
    v.extend_from_slice(&4u16.to_be_bytes());
    v.extend_from_slice(&16u16.to_be_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_bytes.to_be_bytes());
    for i in 0..samples {
        let t = i as f64 * 0.04;
        v.extend_from_slice(&((t.sin() * 9000.0) as i16).to_be_bytes());
        v.extend_from_slice(&((t.cos() * 8500.0) as i16).to_be_bytes());
    }
    v
}

fn make_fllr_wav(samples: usize) -> Vec<u8> {
    let fllr_sz = 512u32;
    let data_bytes = (samples * 2) as u32;
    let mut v = Vec::with_capacity(52 + fllr_sz as usize + data_bytes as usize);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(44 + fllr_sz + data_bytes).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&44100u32.to_le_bytes());
    v.extend_from_slice(&(44100u32 * 2).to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"FLLR");
    v.extend_from_slice(&fllr_sz.to_le_bytes());
    v.resize(v.len() + fllr_sz as usize, 0);
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        v.extend_from_slice(&(((i as f64 * 0.05).sin() * 10000.0) as i16).to_le_bytes());
    }
    v
}

fn make_periodic_i32_wav(samples: usize) -> Vec<u8> {
    let data_bytes = (samples * 4) as u32;
    let mut v = Vec::with_capacity(44 + data_bytes as usize);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&44100u32.to_le_bytes());
    v.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    v.extend_from_slice(&4u16.to_le_bytes());
    v.extend_from_slice(&32u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        let s = (((i % 64) as f64 * std::f64::consts::TAU / 64.0).sin() * 1_000_000.0) as i32;
        v.extend_from_slice(&s.to_le_bytes());
    }
    v
}

fn make_pfm_dedup(w: usize, h: usize) -> Vec<u8> {
    let mut v = format!("Pf\n{w} {h}\n-1.0\n").into_bytes();
    for y in 0..h {
        let row_val = ((y % 4) as f32) * 0.25 + 0.1;
        for x in 0..w {
            let px = if x % 8 == 0 { row_val + 0.5 } else { row_val };
            v.extend_from_slice(&px.to_le_bytes());
        }
    }
    v
}

fn make_os2_bmp4(w: usize, h: usize) -> Vec<u8> {
    let stride = ((w + 1) / 2 + 3) & !3;
    let start = 26u32 + 48; // OS/2 header + 16*3 RGB palette
    let fsz = start + (stride * h) as u32;
    let mut v = vec![0u8; fsz as usize];
    v[..2].copy_from_slice(b"BM");
    v[2..6].copy_from_slice(&fsz.to_le_bytes());
    v[10..14].copy_from_slice(&start.to_le_bytes());
    v[14..18].copy_from_slice(&12u32.to_le_bytes());
    v[18..20].copy_from_slice(&(w as u16).to_le_bytes());
    v[20..22].copy_from_slice(&(h as u16).to_le_bytes());
    v[22..24].copy_from_slice(&1u16.to_le_bytes());
    v[24..26].copy_from_slice(&4u16.to_le_bytes());
    for y in 0..h {
        for x in 0..stride {
            v[start as usize + y * stride + x] = (((x + y) & 0x0F) << 4 | ((x ^ y) & 0x0F)) as u8;
        }
    }
    v
}

fn make_safetensors_f32_pal(count: usize) -> Vec<u8> {
    let nbytes = count * 4;
    let hdr = format!(r#"{{"w":{{"dtype":"F32","shape":[{count}],"data_offsets":[0,{nbytes}]}}}}"#);
    let mut v = Vec::with_capacity(8 + hdr.len() + nbytes);
    v.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    v.extend_from_slice(hdr.as_bytes());
    let mut rng = Rng(0x7361_6665_5439_0001);
    for i in 0..count {
        // Low-cardinality p0={0,1}, p1={0,64,128,192}, skewed exponents (exercises PACK_PAL + HUFF8).
        let b0 = (i & 1) as u8;
        let b1 = ((i >> 1) & 3) as u8 * 64;
        let b2 = (rng.next_u64() as u8) & 0x7F;
        let b3 = if (i & 7) == 0 { 0x3E } else { 0x3F };
        v.extend_from_slice(&[b0, b1, b2, b3]);
    }
    v
}

fn make_random_then_repeat() -> Vec<u8> {
    let mut rng = Rng(0xD457_0002_CAFE_BABE);
    let mut v = vec![0u8; 48 * 1024];
    rng.fill_bytes(&mut v);
    let mut blk = vec![0u8; 4096];
    for (i, b) in blk.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) ^ (i >> 3)) as u8;
    }
    for _ in 0..8 {
        v.extend_from_slice(&blk);
    }
    v
}

#[test]
fn all_transforms_bitflip_truncation_and_trailing_bytes() {
    let seeds = all_seed_frames();
    for (name, encoded, expected) in &seeds {
        let max_out = expected.len() + 1024;
        // Baseline exact roundtrip across slice, stream, and MT decoders.
        let s1 = router::decompress(encoded, max_out).unwrap_or_else(|e| panic!("{name} slice: {e}"));
        let s2 = decode_stream(encoded, max_out).unwrap_or_else(|e| panic!("{name} stream: {e}"));
        assert_eq!(&s1, expected, "{name} slice mismatch");
        assert_eq!(&s2, expected, "{name} stream mismatch");
        if encoded.len() >= 6 && (encoded[4] & FrameFlags::SEGMENTED) != 0 {
            let s3 = router::decompress_mt(encoded, max_out, 2)
                .unwrap_or_else(|e| panic!("{name} mt: {e}"));
            assert_eq!(&s3, expected, "{name} mt mismatch");
        }

        // Trailing byte must be rejected by both slice and streaming decoders.
        let mut trailing = encoded.clone();
        trailing.push(0x00);
        assert!(router::decompress(&trailing, max_out).is_err(), "{name} accepted trailing byte (slice)");
        assert!(decode_stream(&trailing, max_out).is_err(), "{name} accepted trailing byte (stream)");

        // Truncations: every prefix length for <= 4 KiB frames, full edges + stride for larger.
        if encoded.len() <= 4096 {
            for cut in 0..encoded.len() {
                assert!(
                    router::decompress(&encoded[..cut], max_out).is_err(),
                    "{name} accepted truncated slice cut={cut}/{}",
                    encoded.len()
                );
                assert!(
                    decode_stream(&encoded[..cut], max_out).is_err(),
                    "{name} accepted truncated stream cut={cut}/{}",
                    encoded.len()
                );
            }
        } else {
            let step = (encoded.len() / 256).max(1);
            let mut cuts: Vec<usize> = (0..encoded.len()).step_by(step).collect();
            for e in 0..64.min(encoded.len()) {
                cuts.push(e);
                cuts.push(encoded.len() - 1 - e);
            }
            for cut in cuts {
                assert!(router::decompress(&encoded[..cut], max_out).is_err(), "{name} cut={cut}");
                assert!(decode_stream(&encoded[..cut], max_out).is_err(), "{name} stream cut={cut}");
            }
        }

        // Bit flips: every byte offset for <= 4 KiB frames; header+footer+strided for larger.
        let offsets: Vec<usize> = if encoded.len() <= 4096 {
            (0..encoded.len()).collect()
        } else {
            let mut v: Vec<usize> = (0..64).collect();
            let step = (encoded.len() / 256).max(1);
            v.extend((64..encoded.len().saturating_sub(32)).step_by(step));
            v.extend(encoded.len().saturating_sub(32)..encoded.len());
            v
        };
        for idx in offsets {
            let mut flipped = encoded.clone();
            // Flip bit 0 (never advisory DENSE_HINT bit 4 on flags byte 4).
            flipped[idx] ^= 0x01;
            let r_slice = router::decompress(&flipped, max_out);
            let r_stream = decode_stream(&flipped, max_out);
            if idx == 5 {
                // Header `wlog` byte is NOT covered by the plaintext CRC32C footer; raising
                // `wlog` within 10..=27 can still yield exact plaintext without corruption.
                if let Ok(plain) = &r_slice {
                    assert_eq!(plain, expected, "{name} corrupted plaintext on wlog flip");
                }
                if let Ok(plain) = &r_stream {
                    assert_eq!(plain, expected, "{name} corrupted stream plaintext on wlog flip");
                }
                continue;
            }
            // Any accepted single-byte flip (e.g. unused bit-padding inside an entropy tail)
            // MUST decode to the exact original plaintext (never silent corruption!).
            if let Ok(plain) = &r_slice {
                assert_eq!(
                    plain, expected,
                    "{name} SILENT CORRUPTION on bit-flip at offset {idx}/{}",
                    encoded.len()
                );
            }
            if let Ok(plain) = &r_stream {
                assert_eq!(
                    plain, expected,
                    "{name} SILENT CORRUPTION (stream) on bit-flip at offset {idx}/{}",
                    encoded.len()
                );
            }
            // Footer CRC32C bytes (last 4) and framing bytes (0..4, flags!=4) MUST strictly reject.
            if idx < 4 || idx >= encoded.len().saturating_sub(4) {
                assert!(r_slice.is_err(), "{name} accepted flipped magic/crc at {idx}");
                assert!(r_stream.is_err(), "{name} stream accepted flipped magic/crc at {idx}");
            }
            if idx == 4 {
                // Advisory DENSE_HINT (0x10) is defined non-fatal; reserved bits (0x08, 0x20..0x80) must fail.
                let mut res_flag = encoded.clone();
                res_flag[4] |= 0x08;
                assert!(router::decompress(&res_flag, max_out).is_err(), "{name} accepted reserved flag 0x08");
                assert!(decode_stream(&res_flag, max_out).is_err(), "{name} stream accepted reserved flag 0x08");
            }
        }
    }
}

#[test]
fn crafted_bombs_varints_and_direct_module_rejection() {
    let cap = 64 * 1024;
    let mut cases: Vec<Vec<u8>> = Vec::new();

    // Bad flags & wlog values
    for flags in [0x08u8, 0x20, 0x40, 0x80, 0xFF] {
        let mut f = MAGIC.to_vec();
        f.extend_from_slice(&[flags, 18, 0]);
        cases.push(f);
    }
    for wlog in [0u8, 9, 28, 255] {
        let mut f = MAGIC.to_vec();
        f.extend_from_slice(&[0x00, wlog, 0]);
        cases.push(f);
    }

    // Overflowing varint content size
    let mut ov = MAGIC.to_vec();
    ov.push(FrameFlags::HAS_CONTENT_SIZE);
    ov.push(18);
    ov.extend_from_slice(&[0xFF; 12]);
    cases.push(ov);

    // Giant declared content size / RLE bomb (1 TiB)
    let mut rle_bomb = Vec::new();
    frame::write_header(&mut rle_bomb, FrameFlags::HAS_CONTENT_SIZE, 18, Some(1u64 << 40));
    let mut rle_body = Vec::new();
    frame::write_varint(&mut rle_body, 1u64 << 40);
    rle_body.push(0xAA);
    frame::write_block(&mut rle_bomb, TransformId::Rle, true, &rle_body);
    cases.push(rle_bomb);

    // Giant declared raw_len on every non-Raw transform id (incl. unknown 11..=14)
    for tid in 1u8..=15 {
        let mut f = Vec::new();
        frame::write_header(&mut f, 0, 18, None);
        let mut body = Vec::new();
        frame::write_varint(&mut body, 1u64 << 36);
        body.extend_from_slice(&[0xFF, 0xFF, 0x01, 0x02, 0x03]);
        frame::write_varint(&mut f, ((body.len() as u64) << 5) | (1 << 4) | tid as u64);
        f.extend_from_slice(&body);
        cases.push(f);
    }

    // Nested BcjLz -> BcjLz and TextV2Lz -> TextV2Lz wrapper recursion bombs
    let mut nested_bcj = Vec::new();
    frame::write_header(&mut nested_bcj, 0, 18, None);
    let mut inner = vec![0u8, 0u8, TransformId::BcjLz as u8, 0x10, 0x00, 0x00];
    inner.extend_from_slice(&[0, 0, TransformId::BcjLz as u8, 0x10, 0, 0]);
    frame::write_block(&mut nested_bcj, TransformId::BcjLz, true, &inner);
    cases.push(nested_bcj);

    // Invalid INNER_BWT_FLAG (0x80) on TextV2Lz and non-WASM_V2 BcjLz mode.
    for (tid, mode) in [
        (TransformId::TextV2Lz, 0x80u8),
        (TransformId::BcjLz, 0x81u8),
        (TransformId::BcjLz, 0x84u8),
    ] {
        let mut body = Vec::new();
        frame::write_varint(&mut body, 64);
        body.push(mode);
        frame::write_varint(&mut body, 0);
        frame::write_varint(&mut body, 4);
        body.extend_from_slice(&[64, 0, 0, 0]);
        let mut f = Vec::new();
        frame::write_header(&mut f, 0, 18, None);
        frame::write_block(&mut f, tid, true, &body);
        cases.push(f);
    }

    // Invalid SEGMENTED counts (0, MAX_SEGMENTS + 1, u64::MAX)
    for seg_cnt in [0u64, (frame::MAX_SEGMENTS as u64) + 1, u64::MAX] {
        let mut sf = Vec::new();
        frame::write_header(&mut sf, FrameFlags::SEGMENTED, 18, None);
        frame::write_varint(&mut sf, seg_cnt);
        frame::write_varint(&mut sf, 128);
        frame::write_varint(&mut sf, 16);
        cases.push(sf);
    }

    // Crafted valid header with csize overflowing usize / buffer
    let mut huge_csize = Vec::new();
    frame::write_header(&mut huge_csize, 0, 18, None);
    frame::write_varint(&mut huge_csize, u64::MAX);
    cases.push(huge_csize);

    for (i, c) in cases.iter().enumerate() {
        assert!(router::decompress(c, cap).is_err(), "crafted bomb #{i} unexpectedly decoded (slice)");
        assert!(decode_stream(c, cap).is_err(), "crafted bomb #{i} unexpectedly decoded (stream)");
        assert!(router::decompress_mt(c, cap, 2).is_err(), "crafted bomb #{i} unexpectedly decoded (mt)");
    }

    // Tiny max_output guard on a valid compressed frame.
    let html = make_html();
    let enc = router::compress(&html, 3);
    assert!(router::decompress(&enc, html.len() - 1).is_err());
    assert!(decode_stream(&enc, html.len() - 1).is_err());

    // Direct submodule malformed-input sanity checks (must return Err, never panic).
    let garbage = [
        &b""[..],
        &[0x00],
        &[0xFF; 16],
        &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ];
    for g in garbage {
        assert!(table_v2::decompress(g, 1024).is_err());
        assert!(records::decompress(g, 1024).is_err());
        assert!(bwt_cm::decompress(g, 1024).is_err());
        assert!(raster_v2::decompress(g, 1024).is_err());
        assert!(audio::decompress(g, 1024).is_err());
        assert!(numeric_vec::decompress(g, 1024).is_err());
        assert!(text_v2::inverse(g, g, 1024).is_err());
        assert!(bcj::inverse(g, g, 1024).is_err());
        assert!(router::decompress(&wrap_single_block(TransformId::LzFast, 1024, g), 1024).is_err());
        assert!(router::decompress(&wrap_single_block(TransformId::LzDense, 1024, g), 1024).is_err());
    }

    // Phase 10 targeted module rejections: CHUNK_ZERO_STRIP nonzero mask padding,
    // MODE_BMP_IDX bad flags/geometry, bcj::inverse_in_place mode 3/5 rejection,
    // and malformed SEQ_CMD_SPLIT3 / lmode=7 huff1 blocks.
    let n_pad = 1_029usize;
    let mut bad_zmask = vec![0u8; n_pad.div_ceil(8)];
    *bad_zmask.last_mut().unwrap() = 0x80;
    let mut bad_ptn = Vec::from(&b"PTN\x01\x03\x80\x00"[..]);
    bad_ptn.extend_from_slice(&bad_zmask);
    assert!(prism_lzx::v7::tensor::decompress(&bad_ptn, n_pad * 4).is_err());

    assert!(raster_v2::decompress(&[12, 10, 10, 4, 4, 0, 5, 0, 0, 0], 26).is_err());
    assert!(raster_v2::decompress(&[12, 0xFF, 0xFF, 0xFF], 64).is_err());

    assert!(bcj::inverse_in_place(&mut [0u8; 8], &[3, 0, 0]).is_err());
    assert!(bcj::inverse_in_place(&mut [0u8; 8], &[5, 0, 0]).is_err());
    assert!(bcj::inverse_in_place(&mut [0u8; 8], &[1, 0, 1, 4, 8]).is_err());
    let mut x86_buf = make_x86_stub(4096);
    x86_buf[18] = 0x3E;
    x86_buf[19] = 0x00;
    let (mut x86_tr, x86_meta) = bcj::forward_fast(&x86_buf, bcj::MODE_X86).unwrap();
    bcj::inverse_in_place(&mut x86_tr, &x86_meta).unwrap();
    assert_eq!(x86_tr, x86_buf);
    let mut bad_h1 = Vec::new();
    frame::write_varint(&mut bad_h1, 32);
    frame::write_varint(&mut bad_h1, 32);
    bad_h1.push(7); // lmode=7 huff1
    frame::write_varint(&mut bad_h1, 2);
    bad_h1.extend_from_slice(&[2, 0x11]); // malformed table
    frame::write_varint(&mut bad_h1, 0);
    assert!(router::decompress(&wrap_single_block(TransformId::LzFast, 32, &bad_h1), 64).is_err());

    // Phase 11 targeted rejections & roundtrips.
    let wav8 = make_wav_8bit(2048);
    assert!(!audio::probe(&wav8), "8-bit WAV must bail out of audio::probe");
    assert!(audio::compress(&wav8, 3).is_none());
    assert!(audio::compress(&wav8, 9).is_none());

    // MODE_PIX_CACHE = 13: corrupt flag (>1), invalid channel count (1), truncated payload.
    let tga = make_tga_pix_cache_atlas(64, 64);
    let pix_enc = raster_v2::compress(&tga, 3).expect("pix_cache atlas should compress");
    assert_eq!(raster_v2::decompress(&pix_enc, tga.len()).unwrap(), tga);
    if pix_enc[0] == 13 {
        let mut bad_flag = pix_enc.clone();
        // frame_meta starts at byte 1: [fmt=1][w_varint][h_varint][hdr_len_varint][hdr][trailer_varint][trailer]
        // Flip the flag byte located right after header+trailer by testing targeted invalid synthetic header too.
        bad_flag.truncate(pix_enc.len() - 1);
        assert!(raster_v2::decompress(&bad_flag, tga.len()).is_err());
    }
    assert!(raster_v2::decompress(&[13, 0, 2, 2, 1, 0, 0, 2, 0], 32).is_err());
    assert!(raster_v2::decompress(&[13, 255, 255], 32).is_err());

    // COL_NULLABLE = 9 / COL_SPLIT = 10: nested wrappers must be rejected.
    let mut nested_null = Vec::new();
    nested_null.push(1); // REC_MODE_JSONL
    frame::write_varint(&mut nested_null, 16); // total_lines
    frame::write_varint(&mut nested_null, 1); // nschemas
    frame::write_varint(&mut nested_null, 16); // schema rows
    frame::write_varint(&mut nested_null, 1); // nslots
    nested_null.push(0); // empty literal 0
    nested_null.push(0); // empty literal 1
    nested_null.push(9); // outer COL_NULLABLE
    frame::write_varint(&mut nested_null, 0); // empty sentinel
    nested_null.extend_from_slice(&[0, 1]); // TAG_RUN=0, len/byte dummy
    nested_null.push(9); // illegal nested COL_NULLABLE
    assert!(records::decompress(&nested_null, 256).is_err());

    let mut nested_split = Vec::new();
    nested_split.push(1);
    frame::write_varint(&mut nested_split, 16);
    frame::write_varint(&mut nested_split, 1);
    frame::write_varint(&mut nested_split, 16);
    frame::write_varint(&mut nested_split, 1);
    nested_split.push(0);
    nested_split.push(0);
    nested_split.push(10); // outer COL_SPLIT
    nested_split.push(2); // nparts=2
    nested_split.push(10); // illegal nested COL_SPLIT
    assert!(records::decompress(&nested_split, 256).is_err());

    // BwtCm v5 vs v6 block-size ceiling enforcement.
    let make_bwt_hdr = |ver: u8, tag: u8, raw_len: usize| -> Vec<u8> {
        let mut p = vec![ver, 0]; // WRAP_NONE
        frame::write_varint(&mut p, 1); // nblocks = 1
        p.push(tag);
        frame::write_varint(&mut p, raw_len as u64);
        p
    };
    let over_4m = bwt_cm::MAX_BLOCK_SIZE + 1;
    let over_8m = bwt_cm::MAX_LZRC_BLOCK_SIZE + 1;
    assert!(bwt_cm::decompress(&make_bwt_hdr(bwt_cm::VERSION_V5, 4, over_4m), over_4m).is_err());
    assert!(bwt_cm::decompress(&make_bwt_hdr(bwt_cm::VERSION, 0, over_4m), over_4m).is_err());
    assert!(bwt_cm::decompress(&make_bwt_hdr(bwt_cm::VERSION, 1, over_4m), over_4m).is_err());
    assert!(bwt_cm::decompress(&make_bwt_hdr(bwt_cm::VERSION, 3, over_4m), over_4m).is_err());
    assert!(bwt_cm::decompress(&make_bwt_hdr(bwt_cm::VERSION, 4, over_8m), over_8m).is_err());
}

#[test]
fn phase11_bwt_cm_v6_lzrc_over_4m_and_coprime_stride() {
    // Valid BwtCm v6 BLK_LZRC payload strictly > 4 MiB (4.25 MiB semi-structured repetitive text).
    let mut big_lz = Vec::with_capacity(4 * 1024 * 1024 + 262_144);
    let mut rng = Rng(0xB176_C0DE_0011_2233);
    while big_lz.len() < 4 * 1024 * 1024 + 262_144 {
        let id = rng.next_u64() % 200;
        let line = format!(
            "2026-12-20T12:00:{:02}Z item={id:03} path=/assets/bundle_{:02}/chunk_{:03}.bin tag=alpha_{}\n",
            id % 60,
            id % 19,
            id % 97,
            (id * 31) % 53
        );
        big_lz.extend_from_slice(line.as_bytes());
    }
    big_lz.truncate(4 * 1024 * 1024 + 262_144);
    if let Some(comp) = bwt_cm::compress(&big_lz, 9) {
        assert!(comp[0] == bwt_cm::VERSION || comp[0] == bwt_cm::VERSION_V5);
        assert_eq!(bwt_cm::decompress(&comp, big_lz.len()).unwrap(), big_lz);
    }

    // Coprime stride 127 incompressible skip + cross-block repeat roundtrip.
    let mut stride_buf = vec![0u8; 320 * 1024];
    rng.fill_bytes(&mut stride_buf[..192 * 1024]);
    let repeat_src = stride_buf[12_345..12_345 + 32_768].to_vec();
    stride_buf[220 * 1024..220 * 1024 + 32_768].copy_from_slice(&repeat_src);
    stride_buf[260 * 1024..260 * 1024 + 32_768].copy_from_slice(&repeat_src);
    let enc = router::compress(&stride_buf, 3);
    assert_eq!(router::decompress(&enc, stride_buf.len()).unwrap(), stride_buf);
    assert_eq!(decode_stream(&enc, stride_buf.len()).unwrap(), stride_buf);
}

fn make_tiff_rgb(w: usize, h: usize, comp: u16, tiled: bool, noisy: bool) -> Vec<u8> {
    let spp = 3usize;
    let body_len = w * h * spp;
    let n_tags = if tiled { 8u16 } else { 7u16 };
    let bps_off = 8 + 2 + (n_tags as u32) * 12 + 4;
    let data_off = bps_off + 6;
    let mut v = Vec::with_capacity(data_off as usize + body_len);
    v.extend_from_slice(b"II\x2A\x00");
    v.extend_from_slice(&8u32.to_le_bytes());
    v.extend_from_slice(&n_tags.to_le_bytes());
    let mut push_tag = |tag: u16, ty: u16, cnt: u32, val: u32| {
        v.extend_from_slice(&tag.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&cnt.to_le_bytes());
        v.extend_from_slice(&val.to_le_bytes());
    };
    push_tag(256, 4, 1, w as u32);
    push_tag(257, 4, 1, h as u32);
    push_tag(258, 3, 3, bps_off);
    push_tag(259, 3, 1, comp as u32);
    push_tag(273, 4, 1, data_off);
    push_tag(277, 3, 1, spp as u32);
    push_tag(279, 4, 1, body_len as u32);
    if tiled {
        push_tag(322, 4, 1, 16);
    }
    v.extend_from_slice(&0u32.to_le_bytes()); // next_ifd = 0
    for _ in 0..3 {
        v.extend_from_slice(&8u16.to_le_bytes());
    }
    if noisy {
        let mut rng = Rng(0x5A12_FEED_0099_1122);
        let mut px = vec![0u8; body_len];
        rng.fill_bytes(&mut px);
        v.extend_from_slice(&px);
    } else {
        for y in 0..h {
            for x in 0..w {
                v.push(((x * 2 + y * 3) & 0xFF) as u8);
                v.push(((x * 2 + y * 2) & 0xFF) as u8);
                v.push(((y * 4 + x) & 0xFF) as u8);
            }
        }
    }
    v
}

fn make_fits_bintable_sample() -> Vec<u8> {
    let mut out = Vec::new();
    let pad_hdu = |buf: &mut Vec<u8>, cards: &[&str]| {
        let start = buf.len();
        for c in cards {
            let mut card = [b' '; 80];
            let b = c.as_bytes();
            card[..b.len()].copy_from_slice(b);
            buf.extend_from_slice(&card);
        }
        let mut end_card = [b' '; 80];
        end_card[..3].copy_from_slice(b"END");
        buf.extend_from_slice(&end_card);
        while (buf.len() - start) % 2880 != 0 {
            buf.extend_from_slice(&[b' '; 80]);
        }
    };
    pad_hdu(&mut out, &["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    0"]);
    let rows = 512usize;
    pad_hdu(
        &mut out,
        &[
            "XTENSION= 'BINTABLE'",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            &format!("NAXIS1  =                 {}", rows * 8),
            "NAXIS2  =                    1",
            "PCOUNT  =                    0",
            "GCOUNT  =                    1",
            "TFIELDS =                    2",
            &format!("TFORM1  = '{rows}E'"),
            &format!("TFORM2  = '{rows}J'"),
        ],
    );
    let data_start = out.len();
    for i in 0..rows {
        let f = 100.0f32 + (i as f32) * 0.125;
        out.extend_from_slice(&f.to_be_bytes());
    }
    for i in 0..rows {
        let j = (10_000i32).wrapping_add((i as i32) * 7);
        out.extend_from_slice(&j.to_be_bytes());
    }
    while (out.len() - data_start) % 2880 != 0 {
        out.push(0);
    }
    out
}

#[test]
fn phase12_bug008_fits_tiff_and_min_gain() {
    // BUG-008 regression: 128 KiB random + 4 MiB period-2 (82 ff) run must finish well under 2 s.
    let mut rng = Rng(0xB008_1951_7000_0001);
    let mut bug8 = vec![0u8; 128 * 1024 + 4 * 1024 * 1024];
    rng.fill_bytes(&mut bug8[..128 * 1024]);
    for pair in bug8[128 * 1024..].chunks_exact_mut(2) {
        pair[0] = 0x82;
        pair[1] = 0xFF;
    }
    for lvl in [8u8, 9, 10] {
        let t0 = std::time::Instant::now();
        let enc = router::compress(&bug8, lvl);
        let dt = t0.elapsed();
        assert!(dt.as_secs_f64() < 2.0, "BUG-008 regression at L{lvl}: took {dt:?}");
        assert_eq!(router::decompress(&enc, bug8.len()).unwrap(), bug8);
    }

    // FMT_FITS_BE = 0x8C roundtrip + crafted rejections (0 spans, overlap, width 3, trailing).
    let fits = make_fits_bintable_sample();
    assert!(numeric_vec::probe(&fits));
    let f_enc = numeric_vec::compress(&fits, 3).expect("fits should compress");
    assert_eq!(f_enc[0], 0x8C);
    assert_eq!(numeric_vec::decompress(&f_enc, fits.len()).unwrap(), fits);
    assert!(numeric_vec::decompress(&[0x8C, 0], 64).is_err()); // 0 spans
    let mut bad_w = vec![0x8C, 1];
    frame::write_varint(&mut bad_w, 0);
    frame::write_varint(&mut bad_w, 6);
    bad_w.push(3); // invalid width
    assert!(numeric_vec::decompress(&bad_w, 64).is_err());
    let mut bad_ov = vec![0x8C, 2];
    frame::write_varint(&mut bad_ov, 0);
    frame::write_varint(&mut bad_ov, 8);
    bad_ov.push(4);
    frame::write_varint(&mut bad_ov, 4); // overlaps prior end=8
    frame::write_varint(&mut bad_ov, 12);
    bad_ov.push(4);
    assert!(numeric_vec::decompress(&bad_ov, 64).is_err());
    let mut f_trail = f_enc.clone();
    f_trail.push(0);
    assert!(numeric_vec::decompress(&f_trail, fits.len()).is_err());

    // Baseline uncompressed 8-bit TIFF roundtrip + compressed / tiled / noisy-SAR rejections.
    let tiff_ok = make_tiff_rgb(64, 48, 1, false, false);
    assert!(raster_v2::probe(&tiff_ok));
    let t_enc = raster_v2::compress(&tiff_ok, 3).expect("smooth baseline TIFF should compress");
    assert_eq!(raster_v2::decompress(&t_enc, tiff_ok.len()).unwrap(), tiff_ok);
    assert!(!raster_v2::probe(&make_tiff_rgb(32, 32, 5, false, false))); // LZW
    assert!(!raster_v2::probe(&make_tiff_rgb(32, 32, 1, true, false))); // tiled
    assert!(raster_v2::compress(&make_tiff_rgb(64, 48, 1, false, true), 3).is_none()); // noisy SAR

    // min_gain Raw bypass on 262 KiB high-entropy input with slight byte bias.
    let mut near_raw = vec![0u8; 262_144];
    rng.fill_bytes(&mut near_raw);
    for (i, b) in near_raw.iter_mut().enumerate() {
        if i % 64 == 0 {
            *b = 0;
        }
    }
    let nr_enc = router::compress(&near_raw, 3);
    assert_eq!(router::decompress(&nr_enc, near_raw.len()).unwrap(), near_raw);
    assert_eq!(decode_stream(&nr_enc, near_raw.len()).unwrap(), near_raw);
}

#[test]
fn crc32c_differential_simd_vs_portable() {
    let mut rng = Rng(0xC3C3_5A5A_1111_2222);
    let mut buf = vec![0u8; 512 * 1024 + 32];
    rng.fill_bytes(&mut buf);

    // Exhaustive small + medium lengths across 16 alignments.
    for len in [
        0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 48, 63, 64, 65, 127, 128, 255, 256, 511, 512,
        1023, 1024, 1536, 2048, 4096, 65536,
    ] {
        for align in 0..16 {
            let s = &buf[align..align + len];
            assert_eq!(
                checksum::crc32c(s),
                checksum::crc32c_portable(s),
                "crc32c mismatch at len={len} align={align}"
            );
        }
    }

    // Large buffer full + random split updates via Crc32cHasher.
    let full = &buf[..512 * 1024];
    let want = checksum::crc32c_portable(full);
    assert_eq!(checksum::crc32c(full), want);

    let mut h = checksum::Crc32cHasher::new();
    let mut off = 0;
    while off < full.len() {
        let step = rng.next_usize(4097).max(1).min(full.len() - off);
        h.update(&full[off..off + step]);
        off += step;
    }
    assert_eq!(h.finish(), want);
}

#[test]
fn cross_version_isolation_v3_to_v7() {
    let data = make_html();
    let v7 = router::compress(&data, 3);
    let lzx = prism_lzx::compress(&data, 3);
    let txt = prism_lzx::text::compress(&data);
    let tbl = prism_lzx::table::compress(&make_csv());
    let ras = prism_lzx::raster::compress(&make_pgm(32, 32));
    let fake_v1 = b"PZS\x01\x06\x12\x00\x00\x00\x00".to_vec();

    // v7 frame must be rejected by legacy decoders.
    let mut tmp = Vec::new();
    assert!(prism_lzx::dec::decompress_into_mt_limited(&v7, &mut tmp, 1, 1 << 20).is_err());
    assert!(prism_lzx::text::decompress(&v7, 1 << 20).is_err());
    assert!(prism_lzx::table::decompress(&v7, 1 << 20).is_err());
    assert!(prism_lzx::raster::decompress(&v7, 1 << 20).is_err());

    // Legacy v1/v3/v4/v5/v6 frames must be rejected by v7 decoders.
    for (label, f) in [
        ("v1", &fake_v1),
        ("lzx_v3", &lzx),
        ("text_v4", &txt),
        ("table_v5", &tbl),
        ("raster_v6", &ras),
    ] {
        assert!(router::decompress(f, 1 << 20).is_err(), "v7 accepted {label} frame (slice)");
        assert!(decode_stream(f, 1 << 20).is_err(), "v7 accepted {label} frame (stream)");
    }

    // Legacy frames still roundtrip cleanly.
    tmp.clear();
    prism_lzx::dec::decompress_into_mt_limited(&lzx, &mut tmp, 1, 1 << 20).unwrap();
    assert_eq!(tmp, data);
    assert_eq!(prism_lzx::text::decompress(&txt, 1 << 20).unwrap(), data);
    assert_eq!(prism_lzx::table::decompress(&tbl, 1 << 20).unwrap(), make_csv());
    assert_eq!(prism_lzx::raster::decompress(&ras, 1 << 20).unwrap(), make_pgm(32, 32));
}

#[test]
fn deterministic_mutation_fuzz_50k() {
    const ITERS: usize = 50_000;
    const MAX_OUT: usize = 256 * 1024;
    let mut rng = Rng(0xF022_BADC_0FFE_E001);
    let seeds: Vec<Vec<u8>> = all_seed_frames()
        .into_iter()
        .map(|(_, enc, _)| enc)
        .chain([
            prism_lzx::compress(&make_html(), 3),
            prism_lzx::text::compress(&make_html()),
            prism_lzx::table::compress(&make_csv()),
            prism_lzx::raster::compress(&make_pgm(32, 32)),
            b"PZS\x07\x03\x12".to_vec(),
            b"PZS\x07\x06\x12\x02".to_vec(),
        ])
        .collect();

    let mut buf = Vec::with_capacity(1024);
    for iter in 0..ITERS {
        let base = &seeds[rng.next_usize(seeds.len())];
        buf.clear();
        let take = base.len().min(256 + rng.next_usize(768));
        buf.extend_from_slice(&base[..take]);
        let muts = 1 + rng.next_usize(6);
        for _ in 0..muts {
            match rng.next_usize(5) {
                0 if !buf.is_empty() => {
                    let i = rng.next_usize(buf.len());
                    buf[i] ^= 1u8 << rng.next_usize(8);
                }
                1 if !buf.is_empty() => {
                    let i = rng.next_usize(buf.len());
                    buf[i] = rng.next_u64() as u8;
                }
                2 if !buf.is_empty() => {
                    let new_len = rng.next_usize(buf.len());
                    buf.truncate(new_len);
                }
                3 if buf.len() < 1024 => {
                    let i = rng.next_usize(buf.len() + 1);
                    buf.insert(i, rng.next_u64() as u8);
                }
                _ if !buf.is_empty() => {
                    let i = rng.next_usize(buf.len());
                    let v = [0x00u8, 0x7F, 0x80, 0xFF][rng.next_usize(4)];
                    buf[i] = v;
                }
                _ => {}
            }
        }
        // Keep magic prefix intact 50% of the time to penetrate deeper parser branches.
        if (iter & 1) == 0 && buf.len() >= 4 && base.len() >= 4 {
            buf[..4].copy_from_slice(&base[..4]);
        }

        let s = router::decompress(&buf, MAX_OUT);
        let st = decode_stream(&buf, MAX_OUT);
        if let (Ok(a), Ok(b)) = (&s, &st) {
            assert_eq!(a, b, "slice/stream divergence at fuzz iter {iter}");
            assert!(a.len() <= MAX_OUT);
        }
        if let Ok(a) = &s {
            assert!(a.len() <= MAX_OUT);
        }
        if let Ok(b) = &st {
            assert!(b.len() <= MAX_OUT);
        }
        if (iter & 3) == 0 {
            let _ = router::decompress_mt(&buf, MAX_OUT, 2);
            let mut out = Vec::new();
            let _ = prism_lzx::dec::decompress_into_mt_limited(&buf, &mut out, 1, MAX_OUT);
            let _ = prism_lzx::text::decompress(&buf, MAX_OUT);
            let _ = prism_lzx::table::decompress(&buf, MAX_OUT);
            let _ = prism_lzx::raster::decompress(&buf, MAX_OUT);
        }
    }
}
