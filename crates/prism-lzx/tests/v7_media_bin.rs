#[path = "../src/v7/raster_v2.rs"]
mod raster_v2;
#[path = "../src/v7/audio.rs"]
mod audio;
#[path = "../src/v7/bcj.rs"]
mod bcj;
#[path = "../src/v7/text_v2.rs"]
mod text_v2;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

// ---------- tiny deterministic PRNG (xorshift64) ----------

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn make_bmp(w: usize, h: i32, channels: u16, pixels: &[u8], pad_fill: u8, trailer: &[u8]) -> Vec<u8> {
    let abs_h = h.unsigned_abs() as usize;
    let ch = (channels / 8) as usize;
    let used = w * ch;
    let stride = (used + 3) & !3;
    let mut out = vec![0u8; 54];
    out[0..2].copy_from_slice(b"BM");
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(w as i32).to_le_bytes());
    out[22..26].copy_from_slice(&h.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&channels.to_le_bytes());
    for y in 0..abs_h {
        out.extend_from_slice(&pixels[y * used..(y + 1) * used]);
        for _ in used..stride {
            out.push(pad_fill);
        }
    }
    out.extend_from_slice(trailer);
    let len = out.len() as u32;
    out[2..6].copy_from_slice(&len.to_le_bytes());
    out
}

fn make_tga(w: u16, h: u16, bpp: u8, id: &[u8], pixels: &[u8], footer: bool) -> Vec<u8> {
    let mut out = vec![0u8; 18];
    out[0] = id.len() as u8;
    out[2] = if bpp == 8 { 3 } else { 2 };
    out[12..14].copy_from_slice(&w.to_le_bytes());
    out[14..16].copy_from_slice(&h.to_le_bytes());
    out[16] = bpp;
    out.extend_from_slice(id);
    out.extend_from_slice(pixels);
    if footer {
        out.extend_from_slice(&[0u8; 8]);
        out.extend_from_slice(b"TRUEVISION-XFILE.\0");
    }
    out
}

fn make_wav(ch: u16, bps: u16, rate: u32, pcm: &[u8], extensible: bool, extra_chunk: bool, trailer: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    let fmt_sz: u32 = if extensible { 40 } else { 16 };
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&fmt_sz.to_le_bytes());
    body.extend_from_slice(&(if extensible { 0xFFFEu16 } else { 1u16 }).to_le_bytes());
    body.extend_from_slice(&ch.to_le_bytes());
    body.extend_from_slice(&rate.to_le_bytes());
    let align = ch * (bps / 8);
    body.extend_from_slice(&(rate * align as u32).to_le_bytes());
    body.extend_from_slice(&align.to_le_bytes());
    body.extend_from_slice(&bps.to_le_bytes());
    if extensible {
        body.extend_from_slice(&22u16.to_le_bytes());
        body.extend_from_slice(&bps.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&[
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]);
    }
    if extra_chunk {
        body.extend_from_slice(b"JUNK");
        body.extend_from_slice(&5u32.to_le_bytes());
        body.extend_from_slice(b"hello\0"); // odd length padded by 1
    }
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    body.extend_from_slice(pcm);
    if pcm.len() & 1 == 1 {
        body.push(0);
    }
    body.extend_from_slice(trailer);
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn make_aiff(ch: u16, bps: u16, frames: u32, ssnd_off: u32, pcm: &[u8], trailer: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"AIFF");
    body.extend_from_slice(b"COMM");
    body.extend_from_slice(&18u32.to_be_bytes());
    body.extend_from_slice(&ch.to_be_bytes());
    body.extend_from_slice(&frames.to_be_bytes());
    body.extend_from_slice(&bps.to_be_bytes());
    body.extend_from_slice(&[0x40, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0]);
    body.extend_from_slice(b"SSND");
    let sz = 8 + ssnd_off + pcm.len() as u32;
    body.extend_from_slice(&sz.to_be_bytes());
    body.extend_from_slice(&ssnd_off.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.resize(body.len() + ssnd_off as usize, 0x5A);
    body.extend_from_slice(pcm);
    if sz & 1 == 1 {
        body.push(0);
    }
    body.extend_from_slice(trailer);
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"FORM");
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

fn make_au(enc: u32, ch: u32, explicit_size: bool, pcm: &[u8], trailer: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b".snd");
    out.extend_from_slice(&28u32.to_be_bytes());
    out.extend_from_slice(&(if explicit_size { pcm.len() as u32 } else { u32::MAX }).to_be_bytes());
    out.extend_from_slice(&enc.to_be_bytes());
    out.extend_from_slice(&44100u32.to_be_bytes());
    out.extend_from_slice(&ch.to_be_bytes());
    out.extend_from_slice(b"info");
    out.extend_from_slice(pcm);
    if explicit_size {
        out.extend_from_slice(trailer);
    }
    out
}

fn write_leb(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn make_synth_wasm(include_simd_func: bool) -> Vec<u8> {
    let mut code = Vec::new();
    let nfuncs = if include_simd_func { 41u32 } else { 40u32 };
    write_leb(&mut code, nfuncs);
    for f in 0..40u32 {
        let mut body = Vec::new();
        write_leb(&mut body, 1); // 1 local decl
        write_leb(&mut body, 2); // 2 locals
        body.push(0x7F); // i32
        for k in 0..16u32 {
            body.push(0x20); // local.get
            write_leb(&mut body, k & 1);
            body.push(0x41); // i32.const
            write_leb(&mut body, (f + k) & 0x3F);
            body.push(0x6A); // i32.add
            body.push(0x28); // i32.load
            write_leb(&mut body, 2);
            write_leb(&mut body, k * 4);
            body.push(0x10); // call
            write_leb(&mut body, (f + 1) % 40);
            body.push(0x1A); // drop
        }
        body.push(0x0B); // end
        write_leb(&mut code, body.len() as u32);
        code.extend_from_slice(&body);
    }
    if include_simd_func {
        let body = [0u8, 0xFD, 0x0C, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0B];
        write_leb(&mut code, body.len() as u32);
        code.extend_from_slice(&body);
    }
    let mut out = b"\0asm\x01\0\0\0".to_vec();
    // Dummy type section (id=1)
    out.push(1);
    write_leb(&mut out, 4);
    out.extend_from_slice(&[1, 0x60, 0, 0]);
    // Code section (id=10)
    out.push(10);
    write_leb(&mut out, code.len() as u32);
    out.extend_from_slice(&code);
    // Custom tail section (id=0)
    out.push(0);
    write_leb(&mut out, 6);
    out.extend_from_slice(b"\x01aTail");
    out
}

fn make_synth_pe(machine: u16, code: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 0x200];
    out[0..2].copy_from_slice(b"MZ");
    out[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    out[0x80..0x84].copy_from_slice(b"PE\0\0");
    out[0x84..0x86].copy_from_slice(&machine.to_le_bytes());
    out[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // 1 section
    out[0x94..0x96].copy_from_slice(&0x60u16.to_le_bytes()); // opt hdr size
    let sh = 0x80 + 24 + 0x60;
    out[sh..sh + 8].copy_from_slice(b".text\0\0\0");
    out[sh + 16..sh + 20].copy_from_slice(&(code.len() as u32).to_le_bytes());
    out[sh + 20..sh + 24].copy_from_slice(&0x200u32.to_le_bytes());
    out[sh + 36..sh + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
    out.extend_from_slice(code);
    out.extend_from_slice(&vec![0xAA; 256]);
    out
}

fn make_synth_elf64(machine: u16, code: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 0x200];
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELF64
    out[5] = 1; // LE
    out[18..20].copy_from_slice(&machine.to_le_bytes());
    out[40..48].copy_from_slice(&0x80u64.to_le_bytes()); // shoff
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // shentsize
    out[60..62].copy_from_slice(&1u16.to_le_bytes()); // shnum
    let sh = 0x80;
    out[sh + 4..sh + 8].copy_from_slice(&1u32.to_le_bytes()); // SHT_PROGBITS
    out[sh + 8..sh + 16].copy_from_slice(&6u64.to_le_bytes()); // ALLOC|EXEC
    out[sh + 24..sh + 32].copy_from_slice(&0x200u64.to_le_bytes());
    out[sh + 32..sh + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    out.extend_from_slice(code);
    out.extend_from_slice(&[0x55; 128]);
    out
}

fn make_synth_macho64(cputype: u32, code: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 0x200];
    out[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
    out[4..8].copy_from_slice(&cputype.to_le_bytes());
    out[16..20].copy_from_slice(&1u32.to_le_bytes()); // ncmds
    out[20..24].copy_from_slice(&152u32.to_le_bytes()); // sizeofcmds = 72 + 80
    let lc = 32;
    out[lc..lc + 4].copy_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    out[lc + 4..lc + 8].copy_from_slice(&152u32.to_le_bytes());
    out[lc + 64..lc + 68].copy_from_slice(&1u32.to_le_bytes()); // nsects
    let sc = lc + 72;
    out[sc + 40..sc + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    out[sc + 48..sc + 52].copy_from_slice(&0x200u32.to_le_bytes());
    out[sc + 64..sc + 68].copy_from_slice(&0x8000_0400u32.to_le_bytes());
    out.extend_from_slice(code);
    out.extend_from_slice(&[0x33; 128]);
    out
}

// ---------- correctness & edge-case tests ----------

#[test]
fn raster_v2_roundtrips_and_edges() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);

    // PGM with comments, CRLF, whitespace pixels.
    let mut pgm = b"P5\n# hello\n64 32\n255\n".to_vec();
    for y in 0..32u8 {
        for x in 0..64u8 {
            pgm.push(x.wrapping_mul(3).wrapping_add(y.wrapping_mul(5)));
        }
    }
    assert!(raster_v2::probe(&pgm));
    let c = raster_v2::compress(&pgm, 6).expect("pgm should compress");
    assert_eq!(raster_v2::decompress(&c, pgm.len()).unwrap(), pgm);
    assert!(raster_v2::decompress(&c, pgm.len() - 1).is_err());
    let cf = raster_v2::compress(&pgm, 3).expect("pgm fast should compress");
    assert_eq!(raster_v2::decompress(&cf, pgm.len()).unwrap(), pgm);

    // PGM flat + solid breaks (exercises run-mode extensively).
    let mut flat = b"P5\r\n128 64\r\n255\r\n".to_vec();
    for y in 0..64 {
        for x in 0..128 {
            flat.push(if (x / 16 + y / 8) % 2 == 0 { 10 } else { 200 });
        }
    }
    let c = raster_v2::compress(&flat, 6).unwrap();
    assert!(c.len() < flat.len() / 10, "flat pattern should crush: {}", c.len());
    assert_eq!(raster_v2::decompress(&c, flat.len()).unwrap(), flat);

    // BMP 8/24/32-bit, top-down & bottom-up, odd width padding (zero & non-zero) + trailer.
    for ch in [1u16, 3, 4] {
        for h in [37i32, -37i32] {
            for pad_fill in [0u8, 0xAB] {
                let w = 41usize;
                let mut px = Vec::with_capacity(w * 37 * ch as usize);
                for y in 0..37 {
                    for x in 0..w {
                        // Palette-like stripes so palette mode triggers on RGB/RGBA too.
                        let v = ((x / 5 + y / 4) % 7) as u8 * 30;
                        for k in 0..ch {
                            px.push(v.wrapping_add((k as u8) * 17));
                        }
                    }
                }
                let bmp = make_bmp(w, h, ch * 8, &px, pad_fill, b"TAIL!");
                assert!(raster_v2::probe(&bmp));
                let c = raster_v2::compress(&bmp, 6).expect("bmp should compress");
                assert_eq!(raster_v2::decompress(&c, bmp.len()).unwrap(), bmp);
            }
        }
    }

    // Continuous-tone 24-bit PPM with >256 colors (exercises CT + predictor + Rice).
    let mut ppm = b"P6\n64 64\n255\n".to_vec();
    for y in 0..64u8 {
        for x in 0..64u8 {
            let r = x.wrapping_mul(4).wrapping_add(y);
            let g = r.wrapping_add((rng.u8() & 3).wrapping_sub(1));
            let b = g.wrapping_add(y >> 2);
            ppm.extend_from_slice(&[r, g, b]);
        }
    }
    let c = raster_v2::compress(&ppm, 6).unwrap();
    assert_eq!(raster_v2::decompress(&c, ppm.len()).unwrap(), ppm);

    // TGA 8/24/32-bit with ID field and footer.
    for bpp in [8u8, 24, 32] {
        let ch = (bpp / 8) as usize;
        let mut px = Vec::with_capacity(48 * 32 * ch);
        for y in 0..32u8 {
            for x in 0..48u8 {
                let v = x.wrapping_mul(5).wrapping_add(y.wrapping_mul(7));
                for k in 0..ch {
                    px.push(v.wrapping_add((k as u8) * 23));
                }
            }
        }
        let tga = make_tga(48, 32, bpp, b"id123", &px, true);
        assert!(raster_v2::probe(&tga));
        let c = raster_v2::compress(&tga, 6).unwrap();
        assert_eq!(raster_v2::decompress(&c, tga.len()).unwrap(), tga);
    }

    // 16-bit PGM (P5, maxval=65535) & 16-bit PPM (P6, maxval=1023, comment + CRLF, odd dims).
    let mut p5_16 = b"P5\n# 16-bit gray\n33 19\n65535\n".to_vec();
    for y in 0..19u16 {
        for x in 0..33u16 {
            let v = x.wrapping_mul(1024).wrapping_add(y.wrapping_mul(2048));
            p5_16.extend_from_slice(&v.to_be_bytes());
        }
    }
    assert!(raster_v2::probe(&p5_16));
    let c16g = raster_v2::compress(&p5_16, 6).expect("p5 16-bit should compress");
    assert_eq!(c16g[0], 6);
    assert_eq!(raster_v2::decompress(&c16g, p5_16.len()).unwrap(), p5_16);
    assert!(raster_v2::decompress(&c16g, p5_16.len() - 2).is_err());

    let mut p6_16 = b"P6\r\n33 19\r\n1023\r\n".to_vec();
    for y in 0..19u16 {
        for x in 0..33u16 {
            let r = (x * 19 + y * 13) & 1023;
            let g = (r + 1) & 1023;
            let b = (x * 7 + y * 29) & 1023;
            for v in [r, g, b] {
                p6_16.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    assert!(raster_v2::probe(&p6_16));
    let c16c = raster_v2::compress(&p6_16, 3).expect("p6 16-bit should compress");
    assert_eq!(c16c[0], 6); // <4096 samples uses MODE_PNM16 (avoids huff11_8way header bloat)
    assert_eq!(raster_v2::decompress(&c16c, p6_16.len()).unwrap(), p6_16);
    let mut p6_16_lg = b"P6\n48 32\n1023\n".to_vec(); // 4,608 samples >= 4,096 -> MODE_PNM16_FAST
    for y in 0..32u16 {
        for x in 0..48u16 {
            let r = (x * 19 + y * 13) & 1023;
            let g = (r + 1) & 1023;
            let b = (x * 7 + y * 29) & 1023;
            for v in [r, g, b] {
                p6_16_lg.extend_from_slice(&v.to_be_bytes());
            }
        }
    }
    let c16lg = raster_v2::compress(&p6_16_lg, 3).expect("large p6 16-bit should compress");
    assert_eq!(c16lg[0], 10);
    assert_eq!(raster_v2::decompress(&c16lg, p6_16_lg.len()).unwrap(), p6_16_lg);
    let c16c_l6 = raster_v2::compress(&p6_16, 6).expect("p6 16-bit L6 should compress");
    assert_eq!(c16c_l6[0], 6);
    assert_eq!(raster_v2::decompress(&c16c_l6, p6_16.len()).unwrap(), p6_16);
    assert!(!raster_v2::probe(b"P5\n2 2\n65535\n\x00\x01\x00\x02\x00\x03\x00\x04"));

    // Grayscale RGBA BMP (R==G==B, varying alpha) exercising CT_GRAY_DUP in MODE_CONT.
    let mut gray_rgba = Vec::with_capacity(48 * 24 * 4);
    for y in 0..24u8 {
        for x in 0..48u8 {
            let g = x.wrapping_mul(5).wrapping_add(y.wrapping_mul(7));
            let a = if (x + y) % 3 == 0 { 255 } else { 180 };
            gray_rgba.extend_from_slice(&[g, g, g, a]);
        }
    }
    let gbmp = make_bmp(48, 24, 32, &gray_rgba, 0, b"");
    let cg = raster_v2::compress(&gbmp, 6).unwrap();
    assert_eq!(raster_v2::decompress(&cg, gbmp.len()).unwrap(), gbmp);

    // Tiny & non-image must cleanly decline.
    assert!(!raster_v2::probe(b""));
    assert!(!raster_v2::probe(b"P5\n2 2\n255\n1234"));
    assert!(!raster_v2::probe(b"not an image at all"));
    // Random noise should return None (does not expand).
    let mut noise = b"P5\n64 64\n255\n".to_vec();
    for _ in 0..64 * 64 {
        noise.push(rng.u8());
    }
    assert!(raster_v2::compress(&noise, 6).is_none());
}

#[test]
fn audio_roundtrips_and_edges() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);

    // 16-bit stereo smooth wave + silence + extremes + extra chunk + extensible + trailer.
    for (ext, extra) in [(false, false), (true, true)] {
        let frames = 5000usize;
        let mut pcm = Vec::with_capacity(frames * 4);
        for i in 0..frames {
            let (l, r): (i16, i16) = if i < 1000 {
                (0, 0)
            } else if i == 1000 {
                (i16::MIN, i16::MAX)
            } else if i == 1001 {
                (i16::MAX, i16::MIN)
            } else {
                let s = (((i as f64) * 0.05).sin() * 20000.0) as i16;
                (s, s.wrapping_add(((i as f64) * 0.01).cos() as i16))
            };
            pcm.extend_from_slice(&l.to_le_bytes());
            pcm.extend_from_slice(&r.to_le_bytes());
        }
        let wav = make_wav(2, 16, 44100, &pcm, ext, extra, b"EOF!");
        assert!(audio::probe(&wav));
        for lvl in [3u8, 6] {
            let c = audio::compress(&wav, lvl).expect("wav16 should compress");
            assert_eq!(audio::decompress(&c, wav.len()).unwrap(), wav);
        }
    }

    // Exercise stereo L/S, R/S, and extreme 24-bit values on both L3 (VER_V2_FAST) & L6 (VER_V2_LPC).
    for (label, use_right_dom) in [("ls", false), ("rs", true)] {
        let mut pcm = Vec::with_capacity(4200 * 6);
        for i in 0..4200usize {
            let sig = if i == 100 {
                -(1 << 23)
            } else if i == 101 {
                (1 << 23) - 1
            } else {
                (((i as f64) * 0.03).sin() * 2_000_000.0) as i32
            };
            let diff = ((i as i32 & 15) - 8) * 3;
            let (l, r) = if use_right_dom { (sig + diff, sig) } else { (sig, sig - diff) };
            let lc = l.clamp(-(1 << 23), (1 << 23) - 1);
            let rc = r.clamp(-(1 << 23), (1 << 23) - 1);
            pcm.extend_from_slice(&lc.to_le_bytes()[..3]);
            pcm.extend_from_slice(&rc.to_le_bytes()[..3]);
        }
        let wav = make_wav(2, 24, 48000, &pcm, false, false, label.as_bytes());
        for lvl in [3u8, 6] {
            let c = audio::compress(&wav, lvl).expect("24b stereo should compress");
            assert_eq!(audio::decompress(&c, wav.len()).unwrap(), wav, "{label} L{lvl}");
        }
    }

    // Mono 16-bit & 24-bit WAV covering VER_V2_FAST mono path & tail (<64 frames).
    for bps in [16u16, 24] {
        let frames = 4120usize; // full 4096 block + 24-frame tail
        let mut pcm = Vec::new();
        for i in 0..frames {
            let s = (((i as f64) * 0.07).sin() * 10000.0) as i32;
            pcm.extend_from_slice(&s.to_le_bytes()[..(bps as usize / 8)]);
        }
        let wav = make_wav(1, bps, 44100, &pcm, false, false, b"m");
        for lvl in [3u8, 6] {
            let c = audio::compress(&wav, lvl).unwrap();
            assert_eq!(audio::decompress(&c, wav.len()).unwrap(), wav);
        }
    }

    // 8/24/32-bit mono & 4-channel WAV (including wasted LSBs and i32::MIN/MAX!).
    for bps in [8u16, 24, 32] {
        let ch = if bps == 24 { 2u16 } else { 4u16 };
        let frames = 2048usize;
        let mut pcm = Vec::new();
        for i in 0..frames {
            for c in 0..ch {
                let base = (i as i32) * 16 + (c as i32) * 32;
                match bps {
                    8 => pcm.push((base & 0xFF) as u8),
                    24 => {
                        let v = if i == 5 { -(1 << 23) } else { (base << 4) & 0x7F_FFFF };
                        pcm.extend_from_slice(&v.to_le_bytes()[..3]);
                    }
                    _ => {
                        let v = if i == 0 {
                            i32::MIN
                        } else if i == 1 {
                            i32::MAX
                        } else {
                            base << 8
                        };
                        pcm.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        let wav = make_wav(ch, bps, 48000, &pcm, false, false, b"tr");
        if bps == 8 {
            assert!(!audio::probe(&wav));
            assert!(audio::compress(&wav, 6).is_none());
        } else {
            let c = audio::compress(&wav, 6).expect("multich wav should compress");
            assert_eq!(audio::decompress(&c, wav.len()).unwrap(), wav);
        }
    }

    // AIFF 16-bit & 24-bit with non-zero SSND offset + trailer.
    let mut aiff_pcm = Vec::new();
    for i in 0..1024i16 {
        let s = i.wrapping_mul(20);
        aiff_pcm.extend_from_slice(&s.to_be_bytes());
        aiff_pcm.extend_from_slice(&s.wrapping_sub(3).to_be_bytes());
    }
    let aiff = make_aiff(2, 16, 1024, 7, &aiff_pcm, b"aiff_end");
    assert!(audio::probe(&aiff));
    let c = audio::compress(&aiff, 6).unwrap();
    assert_eq!(audio::decompress(&c, aiff.len()).unwrap(), aiff);

    // .au explicit & unspecified size.
    for explicit in [true, false] {
        let au = make_au(3, 2, explicit, &aiff_pcm, b"au_tail");
        assert!(audio::probe(&au));
        let c = audio::compress(&au, 6).unwrap();
        assert_eq!(audio::decompress(&c, au.len()).unwrap(), au);
    }

    // White-noise WAV should cleanly fall back (None) or roundtrip without corruption.
    let mut noise = Vec::with_capacity(4096 * 2);
    for _ in 0..4096 * 2 {
        noise.push(rng.u8());
    }
    let nwav = make_wav(1, 16, 44100, &noise, false, false, b"");
    if let Some(c) = audio::compress(&nwav, 6) {
        assert_eq!(audio::decompress(&c, nwav.len()).unwrap(), nwav);
    }
}

#[test]
fn bcj_roundtrips_and_edges() {
    // Synthetic x86-64 code with E8, E9, 0F 84, and 48 8D 05 (RIP-rel LEA).
    let mut x86_code = Vec::new();
    for i in 0..120u32 {
        x86_code.push(0xE8);
        x86_code.extend_from_slice(&(0x1000u32.wrapping_sub(i * 19)).to_le_bytes());
        x86_code.push(0xE9);
        x86_code.extend_from_slice(&(0x2000u32.wrapping_sub(i * 19)).to_le_bytes());
        x86_code.extend_from_slice(&[0x0F, 0x84]);
        x86_code.extend_from_slice(&(0x400u32.wrapping_sub(i * 19)).to_le_bytes());
        x86_code.extend_from_slice(&[0x48, 0x8D, 0x05]);
        x86_code.extend_from_slice(&(0x8000u32.wrapping_sub(i * 19)).to_le_bytes());
    }
    for bin in [
        make_synth_pe(0x8664, &x86_code),
        make_synth_elf64(62, &x86_code),
        make_synth_macho64(0x0100_0007, &x86_code),
    ] {
        assert_eq!(bcj::probe(&bin), Some(bcj::MODE_X86));
        let (tr, meta) = bcj::forward(&bin, bcj::MODE_X86).unwrap();
        assert_ne!(tr, bin);
        assert_eq!(bcj::inverse(&tr, &meta, bin.len()).unwrap(), bin);
    }

    // Synthetic ARM64 code with BL, B, ADRP, ADR.
    let mut arm_code = Vec::new();
    for i in 0..120u32 {
        let bl = 0x9400_0000u32 | (0x1000u32.wrapping_sub(i * 4) & 0x03FF_FFFF);
        let b = 0x1400_0000u32 | (0x2000u32.wrapping_sub(i * 4) & 0x03FF_FFFF);
        let adrp = 0x9000_0001u32 | (((i & 3) << 29) | (((0x10u32.wrapping_add(i)) & 0x7FFFF) << 5));
        let adr = 0x1000_0002u32 | (((i & 3) << 29) | (((0x40u32.wrapping_add(i)) & 0x7FFFF) << 5));
        for w in [bl, b, adrp, adr] {
            arm_code.extend_from_slice(&w.to_le_bytes());
        }
    }
    for bin in [
        make_synth_pe(0xAA64, &arm_code),
        make_synth_elf64(183, &arm_code),
        make_synth_macho64(0x0100_000C, &arm_code),
    ] {
        assert_eq!(bcj::probe(&bin), Some(bcj::MODE_ARM64));
        let (tr, meta) = bcj::forward(&bin, bcj::MODE_ARM64).unwrap();
        assert_ne!(tr, bin);
        assert_eq!(bcj::inverse(&tr, &meta, bin.len()).unwrap(), bin);
    }

    // Synthetic RISC-V RV64 ELF (e_machine=243) with JAL, standalone AUIPC, and AUIPC+JALR pairs.
    let mut rv_code = Vec::new();
    for i in 0..120u32 {
        let imm20 = 0x120u32.wrapping_sub(i * 2) & 0x000F_FFFF;
        let jal = ((imm20 >> 19) & 1) << 31
            | ((imm20 >> 11) & 0xFF) << 12
            | ((imm20 >> 10) & 1) << 20
            | (imm20 & 0x3FF) << 21
            | (1 << 7) // ra
            | 0x6F;
        let auipc_solo = ((0x40u32.wrapping_add(i) & 0xFFFFF) << 12) | (5 << 7) | 0x17;
        let auipc_pair = ((0x100u32.wrapping_add(i) & 0xFFFFF) << 12) | (6 << 7) | 0x17;
        let lo12 = (0xFE0u32.wrapping_add(i * 4)) & 0xFFF; // negative & positive signed 12-bit
        let jalr_pair = (lo12 << 20) | (6 << 15) | (1 << 7) | 0x67;
        for w in [jal, auipc_solo, 0x0000_0013u32, auipc_pair, jalr_pair] {
            rv_code.extend_from_slice(&w.to_le_bytes());
        }
    }
    let rv_elf = make_synth_elf64(243, &rv_code);
    assert_eq!(bcj::probe(&rv_elf), Some(bcj::MODE_RISCV));
    let (rv_tr, rv_meta) = bcj::forward(&rv_elf, bcj::MODE_RISCV).unwrap();
    assert_ne!(rv_tr, rv_elf);
    assert_eq!(bcj::inverse(&rv_tr, &rv_meta, rv_elf.len()).unwrap(), rv_elf);

    // Synthetic WASM (pure MVP & mixed with SIMD fallback function!).
    // probe() intentionally returns None until multi-stream entropy coding is wired.
    for with_simd in [false, true] {
        let wasm = make_synth_wasm(with_simd);
        assert_eq!(bcj::probe(&wasm), Some(bcj::MODE_WASM_V2));
        let (tr, meta) = bcj::forward(&wasm, bcj::MODE_WASM).unwrap();
        assert_eq!(bcj::inverse(&tr, &meta, wasm.len()).unwrap(), wasm);
    }

    assert_eq!(bcj::probe(b"plain text not an executable"), None);
}

#[test]
fn text_v2_roundtrips_and_edges() {
    // Multilingual UTF-8 JSON (Japanese + Cyrillic + Arabic + Emoji).
    let mut utf8 = Vec::new();
    for i in 0..400 {
        utf8.extend_from_slice(
            format!(
                "{{\"id\":{i},\"ja\":\"こんにちは世界テストデータ\",\"ru\":\"Привет мир тест\",\"ar\":\"مرحبا بالعالم\"}}\n"
            )
            .as_bytes(),
        );
    }
    assert_eq!(text_v2::probe(&utf8), Some(text_v2::MODE_UTF8));
    let (tr, meta) = text_v2::forward(&utf8, text_v2::MODE_UTF8).unwrap();
    assert_eq!(text_v2::inverse(&tr, &meta, utf8.len()).unwrap(), utf8);

    // Indented soft-wrapped LF prose & CRLF prose & tab-indented code.
    for (indent, eol) in [("    ", "\n"), ("    ", "\r\n"), ("\t\t", "\n")] {
        let mut s = String::new();
        for i in 0..600 {
            s.push_str(&format!(
                "{indent}The quick brown fox jumps over the lazy dog number {i:04} in sectionalpha.{eol}"
            ));
        }
        let data = s.as_bytes();
        let mode = text_v2::probe(data).expect("should detect fold/dict");
        if let Some((tr, meta)) = text_v2::forward(data, mode) {
            assert_eq!(text_v2::inverse(&tr, &meta, data.len()).unwrap(), data);
        }
        if let Some((tr, meta)) = text_v2::forward(data, text_v2::MODE_FOLD) {
            assert_eq!(text_v2::inverse(&tr, &meta, data.len()).unwrap(), data);
        }
        if let Some((tr, meta)) = text_v2::forward(data, text_v2::MODE_WORD_DICT) {
            assert_eq!(text_v2::inverse(&tr, &meta, data.len()).unwrap(), data);
        }
    }

    // All 256 byte values present: MODE_WORD_DICT must safely return None.
    let mut all256 = Vec::with_capacity(20_000);
    for i in 0..20_000 {
        all256.push((i % 256) as u8);
    }
    assert!(text_v2::forward(&all256, text_v2::MODE_WORD_DICT).is_none());
    assert_eq!(text_v2::probe(&all256), None);
}

// ---------- 5,000+ seeded mutation fuzz checks ----------

#[test]
fn fuzz_5000_plus_mutations_no_panics() {
    let mut rng = Rng(0xF00D_1234_5678_0001);

    let mut pgm = b"P5\n32 32\n255\n".to_vec();
    for i in 0..1024 {
        pgm.push((i % 256) as u8);
    }
    let ras_c = raster_v2::compress(&pgm, 10).unwrap();
    let ras_f = raster_v2::compress(&pgm, 3).unwrap();
    // Anti-aliased grayscale-in-RGB BMP with >200 distinct grays (exercises MODE_CONT_RAW).
    let mut edge_px = Vec::with_capacity(64 * 48 * 3);
    for y in 0..48usize {
        for x in 0..64usize {
            let g = if x < 24 {
                0u8
            } else if x < 40 {
                (((y * 17 + x * 13) % 240) + 8) as u8
            } else {
                255u8
            };
            edge_px.extend_from_slice(&[g, g, g]);
        }
    }
    let edge_bmp = make_bmp(64, 48, 24, &edge_px, 0, b"");
    let edge_c = raster_v2::compress(&edge_bmp, 6).unwrap();
    assert_eq!(raster_v2::decompress(&edge_c, edge_bmp.len()).unwrap(), edge_bmp);
    let mut pgm67 = b"P5\n35 67\n255\n".to_vec();
    for y in 0..67 {
        for x in 0..35 {
            pgm67.push(((x * 3 + y * 2) & 0xFF) as u8);
        }
    }
    let ras_rem = raster_v2::compress(&pgm67, 10).unwrap();
    assert_eq!(raster_v2::decompress(&ras_rem, pgm67.len()).unwrap(), pgm67);

    let mut bmp_px = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32 {
        for x in 0..32 {
            let v = ((x / 8 + y / 8) % 4) as u8 * 50;
            bmp_px.extend_from_slice(&[v, v + 1, v + 2]);
        }
    }
    let bmp = make_bmp(32, 32, 24, &bmp_px, 0, b"");
    let pal_c = raster_v2::compress(&bmp, 3).unwrap();
    let pal_ctx = raster_v2::compress(&bmp, 6).unwrap();

    let mut wav_pcm = Vec::new();
    for i in 0..512i16 {
        wav_pcm.extend_from_slice(&i.wrapping_mul(11).to_le_bytes());
        wav_pcm.extend_from_slice(&i.wrapping_mul(9).to_le_bytes());
    }
    let wav = make_wav(2, 16, 44100, &wav_pcm, false, false, b"");
    let aud_c = audio::compress(&wav, 6).unwrap();
    let aud_f = audio::compress(&wav, 3).unwrap();
    assert_eq!(audio::decompress(&aud_f, wav.len()).unwrap(), wav);

    let mut x86 = Vec::new();
    for i in 0..64u32 {
        x86.push(0xE8);
        x86.extend_from_slice(&i.to_le_bytes());
        x86.extend_from_slice(&[0x90; 12]);
    }
    let pe = make_synth_pe(0x8664, &x86);
    let (bcj_tr, bcj_meta) = bcj::forward(&pe, bcj::MODE_X86).unwrap();

    let mut p16 = b"P5\n32 32\n65535\n".to_vec();
    for i in 0..1024u16 {
        p16.extend_from_slice(&i.wrapping_mul(32).to_be_bytes());
    }
    let p16_c = raster_v2::compress(&p16, 6).unwrap();

    let mut rv_code = Vec::new();
    for i in 0..80u32 {
        rv_code.extend_from_slice(&(((i << 12) | (6 << 7) | 0x17u32).to_le_bytes()));
        rv_code.extend_from_slice(&((((i * 4) << 20) | (6 << 15) | (1 << 7) | 0x67u32).to_le_bytes()));
    }
    let rv_elf = make_synth_elf64(243, &rv_code);
    let (rv_tr, rv_meta) = bcj::forward(&rv_elf, bcj::MODE_RISCV).unwrap();

    let wasm = make_synth_wasm(false);
    let (wasm_tr, wasm_meta) = bcj::forward(&wasm, bcj::MODE_WASM).unwrap();

    let mut txt = Vec::new();
    for i in 0..400 {
        txt.extend_from_slice(
            format!("    function_alpha beta_gamma delta_epsilon item_{i:04} <div>hello</div>\n")
                .as_bytes(),
        );
    }
    let (txt_tr, txt_meta) = text_v2::forward(&txt, text_v2::MODE_FOLD_DICT).unwrap();
    let mut utf8 = Vec::new();
    for _ in 0..600 {
        utf8.extend_from_slice("{\"t\":\"こんにちは世界Привет\"}\n".as_bytes());
    }
    let (u_tr, u_meta) = text_v2::forward(&utf8, text_v2::MODE_UTF8).unwrap();

    let mutate = |rng: &mut Rng, src: &[u8]| -> Vec<u8> {
        let mode = rng.usize(5);
        match mode {
            0 => src[..rng.usize(src.len() + 1)].to_vec(),
            1 => {
                let mut v = src.to_vec();
                if !v.is_empty() {
                    let flips = 1 + rng.usize(4);
                    for _ in 0..flips {
                        let i = rng.usize(v.len());
                        v[i] ^= 1 << rng.usize(8);
                    }
                }
                v
            }
            2 => {
                let mut v = src.to_vec();
                v.push(rng.u8());
                v
            }
            3 => {
                let n = rng.usize(src.len().min(64) + 1);
                (0..n).map(|_| rng.u8()).collect()
            }
            _ => {
                let mut v = src.to_vec();
                if v.len() >= 4 {
                    let i = rng.usize(v.len() - 1);
                    v[i] = 0xFF;
                    v[i + 1] = 0xFF;
                }
                v
            }
        }
    };

    // 7 targets × 800 mutations = 5,600 mutation fuzz iterations (plus truncations).
    for _ in 0..800 {
        let m = mutate(&mut rng, &ras_c);
        if let Ok(out) = raster_v2::decompress(&m, pgm.len()) {
            assert_eq!(out.len(), pgm.len());
        }
        let m = mutate(&mut rng, &ras_f);
        if let Ok(out) = raster_v2::decompress(&m, pgm.len()) {
            assert_eq!(out.len(), pgm.len());
        }
        let m = mutate(&mut rng, &pal_c);
        if let Ok(out) = raster_v2::decompress(&m, bmp.len()) {
            assert_eq!(out.len(), bmp.len());
        }
        let m = mutate(&mut rng, &pal_ctx);
        if let Ok(out) = raster_v2::decompress(&m, bmp.len()) {
            assert_eq!(out.len(), bmp.len());
        }
        let m = mutate(&mut rng, &p16_c);
        if let Ok(out) = raster_v2::decompress(&m, p16.len()) {
            assert_eq!(out.len(), p16.len());
        }
        let m = mutate(&mut rng, &edge_c);
        if let Ok(out) = raster_v2::decompress(&m, edge_bmp.len()) {
            assert_eq!(out.len(), edge_bmp.len());
        }
        let m = mutate(&mut rng, &aud_c);
        if let Ok(out) = audio::decompress(&m, wav.len()) {
            assert_eq!(out.len(), wav.len());
        }
        let m = mutate(&mut rng, &aud_f);
        if let Ok(out) = audio::decompress(&m, wav.len()) {
            assert_eq!(out.len(), wav.len());
        }
        let mt = mutate(&mut rng, &bcj_tr);
        let mm = mutate(&mut rng, &bcj_meta);
        if let Ok(out) = bcj::inverse(&mt, &mm, pe.len()) {
            assert_eq!(out.len(), pe.len());
        }
        let mt = mutate(&mut rng, &rv_tr);
        let mm = mutate(&mut rng, &rv_meta);
        if let Ok(out) = bcj::inverse(&mt, &mm, rv_elf.len()) {
            assert_eq!(out.len(), rv_elf.len());
        }
        let mt = mutate(&mut rng, &wasm_tr);
        let mm = mutate(&mut rng, &wasm_meta);
        if let Ok(out) = bcj::inverse(&mt, &mm, wasm.len()) {
            assert_eq!(out.len(), wasm.len());
        }
        let mt = mutate(&mut rng, &txt_tr);
        let mm = mutate(&mut rng, &txt_meta);
        if let Ok(out) = text_v2::inverse(&mt, &mm, txt.len()) {
            assert_eq!(out.len(), txt.len());
        }
        let mt = mutate(&mut rng, &u_tr);
        let mm = mutate(&mut rng, &u_meta);
        if let Ok(out) = text_v2::inverse(&mt, &mm, utf8.len()) {
            assert_eq!(out.len(), utf8.len());
        }
    }
    // Exhaustive prefix truncations on each artifact.
    for n in 0..ras_c.len() {
        assert!(raster_v2::decompress(&ras_c[..n], pgm.len()).is_err());
    }
    for n in 0..ras_f.len() {
        assert!(raster_v2::decompress(&ras_f[..n], pgm.len()).is_err());
    }
    for n in 0..pal_c.len() {
        assert!(raster_v2::decompress(&pal_c[..n], bmp.len()).is_err());
    }
    for n in 0..pal_ctx.len() {
        assert!(raster_v2::decompress(&pal_ctx[..n], bmp.len()).is_err());
    }
    for n in 0..p16_c.len() {
        assert!(raster_v2::decompress(&p16_c[..n], p16.len()).is_err());
    }
    for n in 0..edge_c.len() {
        assert!(raster_v2::decompress(&edge_c[..n], edge_bmp.len()).is_err());
    }
    for n in 0..aud_c.len() {
        assert!(audio::decompress(&aud_c[..n], wav.len()).is_err());
    }
    for n in 0..aud_f.len() {
        assert!(audio::decompress(&aud_f[..n], wav.len()).is_err());
    }
    for n in 0..rv_meta.len() {
        let _ = bcj::inverse(&rv_tr, &rv_meta[..n], rv_elf.len());
    }
    for n in 0..bcj_meta.len() {
        let _ = bcj::inverse(&bcj_tr, &bcj_meta[..n], pe.len());
    }
    for n in 0..wasm_meta.len() {
        let _ = bcj::inverse(&wasm_tr, &wasm_meta[..n], wasm.len());
    }
    for n in 0..txt_meta.len() {
        let _ = text_v2::inverse(&txt_tr, &txt_meta[..n], txt.len());
    }
    for n in 0..u_meta.len() {
        let _ = text_v2::inverse(&u_tr, &u_meta[..n], utf8.len());
    }
}

#[test]
fn adversarial_headers_and_u64_max_no_panics() {
    // Regression 1: verifier #33 bcj::inverse short-range OOB panic (len < 5).
    assert_eq!(bcj::inverse(&[0xE8], &[1, 0, 1, 0, 1], 1).unwrap(), vec![0xE8]);
    assert_eq!(bcj::inverse(&[0xE9, 1, 2], &[1, 0, 1, 0, 3], 3).unwrap(), vec![0xE9, 1, 2]);
    assert!(bcj::inverse(&[], &[1, 0, 1, 0, 0], 0).is_err());

    // u64::MAX varint bytes: [0xFF; 9] + [0x01].
    let umax: [u8; 10] = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
    // Non-canonical overlong varint: [0x80, 0x00].
    let noncanon: [u8; 2] = [0x80, 0x00];

    // Regression 2: bcj wasm_inverse u64::MAX & upfront alloc DoS.
    let mut w_meta = vec![bcj::MODE_WASM, 0, 4, 1, 1];
    w_meta.extend_from_slice(&[0xFF, 0xFF, 0x0F]); // huge count (262,143) in 3 bytes
    assert!(bcj::inverse(&[0; 4], &w_meta, 4).unwrap_err().contains("wasm func count too large"));
    let mut w_umax = vec![bcj::MODE_WASM, 0, 4];
    w_umax.extend_from_slice(&umax);
    assert!(bcj::inverse(&[0; 4], &w_umax, 4).is_err());
    let mut w_nc = vec![bcj::MODE_WASM];
    w_nc.extend_from_slice(&noncanon);
    assert!(bcj::inverse(&[0; 4], &w_nc, 4).unwrap_err().contains("invalid varint"));

    // Regression 3: raster_v2 u64::MAX lengths across all 8 modes & non-canonical varint.
    for mode in [1u8, 2, 3, 4, 5, 6, 7, 8] {
        let mut p = vec![mode, 0, 4, 4, 1, 0, 4, 0];
        p.extend_from_slice(&umax);
        assert!(raster_v2::decompress(&p, 16).is_err());
        let mut p2 = vec![mode];
        p2.extend_from_slice(&noncanon);
        assert!(raster_v2::decompress(&p2, 16).unwrap_err().contains("invalid varint"));
    }
    // MODE_FAST_HUFF invalid Kraft sum (2 syms with len=2 -> sum=1024 != 2048).
    let bad_huff = vec![7u8, 0, 4, 4, 1, 0, 4, 0, 0, 0, 6, 2, 2, 0, 2, 1, 2];
    assert!(raster_v2::decompress(&bad_huff, 16).unwrap_err().contains("huff11 invalid kraft sum"));
    // MODE_CONT_RAW ct=CT_GRAY_DUP(5) must be rejected on 1-channel frames.
    let bad_cr_ct5 = vec![8u8, 0, 4, 4, 1, 0, 4, 0, 5];
    assert!(raster_v2::decompress(&bad_cr_ct5, 16).unwrap_err().contains("bad color transform"));
    // MODE_CONT ct=CT_GRAY_DUP(5) must be rejected on 1-channel frames.
    let bad_ct5 = vec![2u8, 0, 4, 4, 1, 0, 4, 0, 5];
    assert!(raster_v2::decompress(&bad_ct5, 16).unwrap_err().contains("bad color transform"));
    // MODE_RISCV adversarial meta (len < 4, u64::MAX, non-canonical).
    assert_eq!(bcj::inverse(&[0x17, 0x00], &[bcj::MODE_RISCV, 0, 1, 0, 2], 2).unwrap(), vec![0x17, 0x00]);
    let mut rv_nc = vec![bcj::MODE_RISCV, 0];
    rv_nc.extend_from_slice(&noncanon);
    assert!(bcj::inverse(&[0; 4], &rv_nc, 4).unwrap_err().contains("invalid varint"));
    // raster_v2 palette extras_n amplification cap (must reject 8x alloc).
    let mut pal_amp = vec![1u8, 0, 4, 4, 1, 0, 4, 0, 0, 0];
    pal_amp.extend_from_slice(&[0, 0, 0x80, 0x01]); // ops_n=0, lits_n=0, extras_n=128 > 16/8+16=18
    assert!(
        raster_v2::decompress(&pal_amp, 16)
            .unwrap_err()
            .contains("palette stream counts too large")
    );
    // raster_v2 rANS acc + f u32 overflow check (sym0 freq=128, sym1 freq=u32::MAX / u64::MAX).
    let u32max_varint: [u8; 5] = [0xFF, 0xFF, 0xFF, 0xFF, 0x0F];
    for f_bytes in [&u32max_varint[..], &umax[..]] {
        let mut comp = vec![2u8, 2, 0, 0x80, 0x01, 1];
        comp.extend_from_slice(f_bytes);
        let mut r_ovf = vec![3u8, 0, 4, 4, 1, 0, 4, 0, 0, 0];
        r_ovf.push(comp.len() as u8);
        r_ovf.extend_from_slice(&comp);
        let err = raster_v2::decompress(&r_ovf, 16).unwrap_err();
        assert!(err.contains("rANS invalid freq") || err.contains("rANS freq overflow"), "{err}");
    }

    // Regression 4: audio u64::MAX bs_len overflow & VER_V2_LPC / VER_V2_FAST guards.
    for tag in [2u8, 0x12, 0x22] {
        let mut a_umax = vec![tag, 1, 1, 0, 0]; // fmt=i16_le, ch=1, frames=1, hdr_len=0, trailer_len=0
        a_umax.extend_from_slice(&umax);
        assert!(audio::decompress(&a_umax, 2).is_err());
        let mut a_nc = vec![tag, 1];
        a_nc.extend_from_slice(&noncanon);
        assert!(audio::decompress(&a_nc, 2).unwrap_err().contains("invalid varint"));
    }
    // VER_V2_FAST bad order=0 & bad k=31.
    let a_bad_ord = vec![0x22u8, 1, 64, 0, 0, 1, 0];
    assert!(audio::decompress(&a_bad_ord, 128).is_err());
    let mut a_bad_k = vec![0x22u8, 1, 64, 0, 0, 21, 1];
    a_bad_k.extend_from_slice(&[0u8; 16]);
    a_bad_k.extend_from_slice(&[31, 0, 0, 0]);
    assert!(audio::decompress(&a_bad_k, 128).is_err());

    // Regression 5: text_v2 u64::MAX & non-canonical varints across modes 1..=4.
    for mode in [1u8, 2, 3, 4] {
        let mut t_umax = vec![mode];
        t_umax.extend_from_slice(&umax);
        assert!(text_v2::inverse(&[b'a'; 8], &t_umax, 8).is_err());
        let mut t_nc = vec![mode];
        t_nc.extend_from_slice(&noncanon);
        assert!(text_v2::inverse(&[b'a'; 8], &t_nc, 8).unwrap_err().contains("invalid varint"));
    }
}

// ---------- release benchmarks against local realworld files ----------

fn find_dir(rel: &str) -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let p = manifest.join("../..").join(rel);
    p.is_dir().then_some(p)
}

fn cli_size(tool: &str, args: &[&str], data: &[u8]) -> Option<usize> {
    use std::io::Write;
    use std::process::Stdio;
    let mut child = Command::new(tool)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdin = child.stdin.take()?;
    let buf = data.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&buf);
    });
    let out = child.wait_with_output().ok()?;
    let _ = writer.join();
    (out.status.success()).then_some(out.stdout.len())
}

fn bench_ms<T>(rounds: usize, mut f: impl FnMut() -> T) -> (T, f64) {
    let _ = f(); // warmup
    let mut times = Vec::with_capacity(rounds);
    let mut last = None;
    for _ in 0..rounds {
        let t0 = Instant::now();
        last = Some(f());
        times.push(t0.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.total_cmp(b));
    (last.unwrap(), times[rounds / 2])
}

fn mbps(bytes: usize, secs: f64) -> f64 {
    (bytes as f64) / 1_000_000.0 / secs.max(1e-9)
}

#[test]
fn benchmark_media_bin_local_realworld() {
    println!("\n=== RASTER_V2 BENCHMARK (target/nontable: fast=L3 vs ultra=L6) ===");
    if let Some(dir) = find_dir("target/nontable") {
        for name in ["tulips.pgm", "group.pgm", "testorig.ppm", "ordinary.bmp", "QCIF_00.bmp"] {
            let p = dir.join(name);
            let Ok(data) = std::fs::read(&p) else { continue };
            let (fast_opt, t_fenc) = bench_ms(5, || raster_v2::compress(&data, 3));
            let fast = fast_opt.unwrap();
            let (fdec, t_fdec) = bench_ms(5, || raster_v2::decompress(&fast, data.len()).unwrap());
            assert_eq!(fdec, data, "raster_v2 L3 mismatch on {name}");
            let (enc_opt, t_enc) = bench_ms(5, || raster_v2::compress(&data, 6));
            let enc = enc_opt.unwrap();
            let (dec, t_dec) = bench_ms(5, || raster_v2::decompress(&enc, data.len()).unwrap());
            assert_eq!(dec, data, "raster_v2 L6 mismatch on {name}");
            let (arch_opt, t_aenc) = bench_ms(3, || raster_v2::compress(&data, 10));
            let arch = arch_opt.unwrap();
            let (adec, t_adec) = bench_ms(3, || raster_v2::decompress(&arch, data.len()).unwrap());
            assert_eq!(adec, data, "raster_v2 L10 mismatch on {name}");
            let (leg, t_lenc) = bench_ms(3, || prism_lzx::raster::compress(&data));
            let (ldec, t_ldec) = bench_ms(3, || prism_lzx::raster::decompress(&leg, data.len()).unwrap());
            assert_eq!(ldec, data);
            let z3 = cli_size("zstd", &["-3", "-c"], &data).unwrap_or(0);
            let z22 = cli_size("zstd", &["-22", "--ultra", "-c"], &data).unwrap_or(0);
            let br11 = cli_size("brotli", &["-q", "11", "-c"], &data).unwrap_or(0);
            println!(
                "  {name:13} raw={:7} | L3={:6} m={} ({:6.1}/{:6.1}) | L6={:6} m={} ({:5.1}/{:6.1}) | L10={:6} m={} ({:5.1}/{:5.1}) | v6={:6} | z3={:6} br11={:6}",
                data.len(),
                fast.len(),
                fast[0],
                mbps(data.len(), t_fenc),
                mbps(data.len(), t_fdec),
                enc.len(),
                enc[0],
                mbps(data.len(), t_enc),
                mbps(data.len(), t_dec),
                arch.len(),
                arch[0],
                mbps(data.len(), t_aenc),
                mbps(data.len(), t_adec),
                leg.len(),
                z3,
                br11,
            );
            let _ = (z22, t_lenc, t_ldec);
        }
    } else {
        println!("  (target/nontable not found)");
    }

    println!("\n=== AUDIO BENCHMARK (dev-extra + synthetic 16/24-bit stereo WAV) ===");
    let mut wavs: Vec<(String, Vec<u8>)> = Vec::new();
    if let Some(dir) = find_dir("target/w-inmem/dev-extra") {
        for fn_name in ["harmonic_16b.wav", "quiet_24b.wav"] {
            if let Ok(d) = std::fs::read(dir.join(fn_name)) {
                wavs.push((format!("dev:{fn_name}"), d));
            }
        }
    }
    let frames = 131_072usize; // ~3 sec @ 44.1kHz
    for (label, bps) in [("synth_harmonic_16b.wav", 16u16), ("synth_quiet_24b.wav", 24u16)] {
        let mut pcm = Vec::with_capacity(frames * 2 * (bps as usize / 8));
        for i in 0..frames {
            let t = i as f64 / 44100.0;
            let amp = if bps == 16 { 12000.0 } else { 400_000.0 };
            let m = ((t * 440.0 * 6.28318).sin() * 0.6 + (t * 880.0 * 6.28318).sin() * 0.3) * amp;
            let s = (t * 110.0 * 6.28318).sin() * amp * 0.08;
            let l = (m + s) as i32;
            let r = (m - s) as i32;
            if bps == 16 {
                pcm.extend_from_slice(&(l as i16).to_le_bytes());
                pcm.extend_from_slice(&(r as i16).to_le_bytes());
            } else {
                pcm.extend_from_slice(&l.to_le_bytes()[..3]);
                pcm.extend_from_slice(&r.to_le_bytes()[..3]);
            }
        }
        wavs.push((label.to_string(), make_wav(2, bps, 44100, &pcm, false, false, b"")));
    }
    for (label, wav) in wavs {
        let (f_opt, t_fenc) = bench_ms(5, || audio::compress(&wav, 3));
        let f_enc = f_opt.unwrap();
        let (f_dec, t_fdec) = bench_ms(5, || audio::decompress(&f_enc, wav.len()).unwrap());
        assert_eq!(f_dec, wav, "audio L3 mismatch on {label}");
        let (enc_opt, t_enc) = bench_ms(3, || audio::compress(&wav, 6));
        let enc = enc_opt.unwrap();
        let (dec, t_dec) = bench_ms(3, || audio::decompress(&enc, wav.len()).unwrap());
        assert_eq!(dec, wav, "audio L6 mismatch on {label}");
        let z3 = cli_size("zstd", &["-3", "-c"], &wav).unwrap_or(0);
        let br11 = cli_size("brotli", &["-q", "11", "-c"], &wav).unwrap_or(0);
        println!(
            "  {label:24} raw={:7} | L3={:7} ({:6.1}/{:6.1}) | L6={:7} ({:5.1}/{:5.1}) | z3={:7} br11={:7}",
            wav.len(),
            f_enc.len(),
            mbps(wav.len(), t_fenc),
            mbps(wav.len(), t_fdec),
            enc.len(),
            mbps(wav.len(), t_enc),
            mbps(wav.len(), t_dec),
            z3,
            br11,
        );
    }

    println!("\n=== BCJ BENCHMARK (sqlite3.exe x86-64 + current_exe Mach-O ARM64 + synth WASM) ===");
    let mut bins: Vec<(String, Vec<u8>)> = Vec::new();
    if let Some(dir) = find_dir("target/nontable") {
        if let Ok(d) = std::fs::read(dir.join("sqlite3.exe")) {
            bins.push(("sqlite3.exe".to_string(), d));
        }
    }
    if let Some(dir) = find_dir("target/w-inmem/dev-extra") {
        if let Ok(d) = std::fs::read(dir.join("arm64_bin.macho")) {
            bins.push(("arm64.macho".to_string(), d));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(d) = std::fs::read(&exe) {
            bins.push(("self_arm64".to_string(), d));
        }
    }
    bins.push(("synth.wasm".to_string(), make_synth_wasm(false)));
    if let Some(dir) = find_dir("target/doc-verify/wasm32-unknown-unknown/release") {
        if let Ok(d) = std::fs::read(dir.join("prism_wasm.wasm")) {
            bins.push(("prism.wasm".to_string(), d));
        }
    }
    for (name, data) in bins {
        let mode = bcj::probe(&data).or_else(|| {
            data.starts_with(b"\0asm\x01\0\0\0").then_some(bcj::MODE_WASM)
        });
        let raw_l6 = prism_lzx::compress(&data, 6).len();
        let raw_z3 = cli_size("zstd", &["-3", "-c"], &data).unwrap_or(0);
        let raw_br11 = if data.len() <= 4_000_000 {
            cli_size("brotli", &["-q", "11", "-c"], &data).unwrap_or(0)
        } else {
            0
        };
        if let Some(m) = mode {
            let ((tr, meta), t_fwd) = bench_ms(5, || bcj::forward(&data, m).unwrap());
            let (inv, t_inv) = bench_ms(5, || bcj::inverse(&tr, &meta, data.len()).unwrap());
            assert_eq!(inv, data);
            let tr_l6 = prism_lzx::compress(&tr, 6).len() + meta.len();
            let tr_z3 = cli_size("zstd", &["-3", "-c"], &tr).unwrap_or(0) + meta.len();
            println!(
                "  {name:12} m={m} raw={:7} | fwd={:7.1} inv={:7.1} MB/s | l6: {raw_l6:7} -> {tr_l6:7} ({:+.1}%) | z3: {raw_z3:7} -> {tr_z3:7} ({:+.1}%) | br11={raw_br11:7}",
                data.len(),
                mbps(data.len(), t_fwd),
                mbps(data.len(), t_inv),
                100.0 * (tr_l6 as f64 - raw_l6 as f64) / raw_l6 as f64,
                100.0 * (tr_z3 as f64 - raw_z3 as f64) / raw_z3 as f64,
            );
        } else {
            println!("  {name:12} probe=None");
        }
    }

    println!("\n=== TEXT_V2 BENCHMARK (target/text.uZhazno8/{{web,hold}} + pg1342.txt) ===");
    let mut texts: Vec<(String, Vec<u8>)> = Vec::new();
    for rel in ["target/text.uZhazno8/web", "target/text.uZhazno8/hold"] {
        if let Some(dir) = find_dir(rel) {
            let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                if let Ok(d) = std::fs::read(e.path()) {
                    texts.push((e.file_name().to_string_lossy().to_string(), d));
                }
            }
        }
    }
    if let Some(dir) = find_dir("target/nontable") {
        if let Ok(d) = std::fs::read(dir.join("pg1342.txt")) {
            texts.push(("pg1342.txt".to_string(), d));
        }
    }
    // Also test synthetic multilingual UTF-8 prose/JSON!
    let mut multi = Vec::new();
    for i in 0..400 {
        multi.extend_from_slice(
            format!("{{\"id\":{i},\"ja\":\"今日はとても良い天気です。圧縮テストを実行しています。\",\"ru\":\"Привет мир, проверка сжатия UTF-8 данных!\",\"ar\":\"مرحبا بالعالم اختبار ضغط البيانات\"}}\n").as_bytes(),
        );
    }
    texts.push(("synth_utf8_multi.jsonl".to_string(), multi));
    for (name, data) in texts {
        let mode = text_v2::probe(&data);
        let raw_l22 = prism_lzx::compress(&data, 22).len();
        let (leg_v4, t_v4) = bench_ms(1, || prism_lzx::text::compress(&data));
        let br11 = cli_size("brotli", &["-q", "11", "-c"], &data).unwrap_or(0);
        if let Some(m) = mode {
            let t0 = Instant::now();
            let res = text_v2::forward(&data, m);
            let fwd_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some((tr, meta)) = res {
                let (inv, t_inv) = bench_ms(3, || text_v2::inverse(&tr, &meta, data.len()).unwrap());
                assert_eq!(inv, data);
                let tr_l22 = prism_lzx::compress(&tr, 22).len() + meta.len();
                println!(
                    "  {name:24} m={m} raw={:7} | tr={:7} meta={:4} (fwd {:5.2}ms inv {:6.0} MB/s) | v2+l22={:7} v4={:7}({:4.1} MB/s) l22={:7} br11={:7}",
                    data.len(),
                    tr.len(),
                    meta.len(),
                    fwd_ms,
                    mbps(data.len(), t_inv),
                    tr_l22,
                    leg_v4.len(),
                    mbps(data.len(), t_v4),
                    raw_l22,
                    br11,
                );
            } else {
                println!(
                    "  {name:24} m={m} raw={:7} | skipped (None, {:4.2}ms) | v4={:7} l22={:7} br11={:7}",
                    data.len(),
                    fwd_ms,
                    leg_v4.len(),
                    raw_l22,
                    br11,
                );
            }
        } else {
            println!(
                "  {name:24} m=- raw={:7} | probe=None | v4={:7} l22={:7} br11={:7}",
                data.len(),
                leg_v4.len(),
                raw_l22,
                br11,
            );
        }
    }
}

#[test]
fn phase8_v4_pfor_fast_up_wasm_v2_and_adversarial() {
    let mut rng = 0x5068_6173_6538_u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. Audio VER_V4_PFOR roundtrips (mono/stereo, 16/24-bit, odd lengths, spikes/exceptions).
    for frames in [16usize, 63, 64, 65, 255, 256, 257, 4095, 4096, 4097, 8195] {
        for (ch, bps) in [(1usize, 16u16), (2, 16), (1, 24), (2, 24)] {
            let mut pcm = Vec::with_capacity(frames * ch * (bps as usize / 8));
            for i in 0..frames {
                for c in 0..ch {
                    let base = ((i as f64 * 0.07 + c as f64 * 0.4).sin() * 9000.0) as i32;
                    let spike = if i % 97 == 13 {
                        if bps == 16 {
                            if (i + c) % 2 == 0 { i16::MAX as i32 } else { i16::MIN as i32 }
                        } else if (i + c) % 2 == 0 {
                            (1 << 23) - 1
                        } else {
                            -(1 << 23)
                        }
                    } else {
                        base
                    };
                    if bps == 16 {
                        pcm.extend_from_slice(&(spike as i16).to_le_bytes());
                    } else {
                        pcm.extend_from_slice(&spike.to_le_bytes()[..3]);
                    }
                }
            }
            let wav = make_wav(ch as u16, bps, 44100, &pcm, false, false, b"");
            if let Some(comp) = audio::compress(&wav, 3) {
                assert_eq!(comp[0] & 0xF0, 0x40, "expected VER_V4_PFOR tag");
                assert_eq!(audio::decompress(&comp, wav.len()).unwrap(), wav);
            }
            if let Some(comp6) = audio::compress(&wav, 6) {
                assert_eq!(audio::decompress(&comp6, wav.len()).unwrap(), wav);
            }
        }
    }
    let mut spcm = Vec::with_capacity(8192 * 2);
    for i in 0..8192 {
        let v = ((i as f64 * 0.05).sin() * 14000.0) as i16;
        spcm.extend_from_slice(&v.to_le_bytes());
    }
    let wav_pfor = make_wav(1, 16, 16000, &spcm, false, false, b"");
    let c_pfor = audio::compress(&wav_pfor, 3).unwrap();
    for cut in (0..c_pfor.len()).step_by(17) {
        let _ = audio::decompress(&c_pfor[..cut], wav_pfor.len());
    }
    for _ in 0..1500 {
        let mut bad = c_pfor.clone();
        let idx = (next_u64() as usize) % bad.len();
        bad[idx] ^= (next_u64() as u8).max(1);
        let _ = audio::decompress(&bad, wav_pfor.len());
    }
    let mut adv = c_pfor.clone();
    if let Some(p) = adv.iter().position(|&b| b == 1 || b == 2 || b == 3) {
        adv[p] = 4;
        let _ = audio::decompress(&adv, wav_pfor.len());
    }

    // 2. Raster MODE_FAST_UP (9) direct + branchless (zrun, lit) Zero-RLE (>512 zeros) + Sub-G RGBA + MODE_PNM16_FAST (10).
    let (w, h) = (96usize, 64usize);
    let mut ui_rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            if y < 6 {
                ui_rgb[o] = (x * 2 + y * 13) as u8;
                ui_rgb[o + 1] = (x * 3 + y * 7) as u8;
                ui_rgb[o + 2] = (x * 5 + y * 11) as u8;
            } else {
                ui_rgb[o] = ui_rgb[5 * w * 3 + x * 3];
                ui_rgb[o + 1] = ui_rgb[5 * w * 3 + x * 3 + 1];
                ui_rgb[o + 2] = ui_rgb[5 * w * 3 + x * 3 + 2];
            }
        }
    }
    let mut ppm_ui = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm_ui.extend_from_slice(&ui_rgb);
    let c_ui = raster_v2::compress(&ppm_ui, 3).unwrap();
    assert_eq!(c_ui[0], 9, "expected MODE_FAST_UP (9) for ui_rgb");
    assert_eq!(raster_v2::decompress(&c_ui, ppm_ui.len()).unwrap(), ppm_ui);
    for _ in 0..1000 {
        let mut bad = c_ui.clone();
        let idx = (next_u64() as usize) % bad.len();
        bad[idx] ^= (next_u64() as u8).max(1);
        let _ = raster_v2::decompress(&bad, ppm_ui.len());
    }
    let mut rgba_hdr = Vec::new();
    let stride = w * 4;
    let pix_off = 54u32;
    let total_sz = pix_off + (stride * h) as u32;
    rgba_hdr.extend_from_slice(b"BM");
    rgba_hdr.extend_from_slice(&total_sz.to_le_bytes());
    rgba_hdr.extend_from_slice(&0u32.to_le_bytes());
    rgba_hdr.extend_from_slice(&pix_off.to_le_bytes());
    rgba_hdr.extend_from_slice(&40u32.to_le_bytes());
    rgba_hdr.extend_from_slice(&(w as i32).to_le_bytes());
    rgba_hdr.extend_from_slice(&(h as i32).to_le_bytes());
    rgba_hdr.extend_from_slice(&1u16.to_le_bytes());
    rgba_hdr.extend_from_slice(&32u16.to_le_bytes());
    rgba_hdr.extend_from_slice(&[0u8; 24]);
    for y in 0..h {
        for x in 0..w {
            let g = ((x * 5 + y * 3) ^ (x.wrapping_mul(y) >> 2)) as u8;
            let r = g.wrapping_add((x % 7) as u8);
            let b = g.wrapping_sub((y % 5) as u8);
            let a = (200 + (x + y) % 56) as u8;
            rgba_hdr.extend_from_slice(&[b, g, r, a]);
        }
    }
    let c_rgba = raster_v2::compress(&rgba_hdr, 3).unwrap();
    assert_eq!(raster_v2::decompress(&c_rgba, rgba_hdr.len()).unwrap(), rgba_hdr);
    for _ in 0..500 {
        let mut bad = c_rgba.clone();
        let idx = (next_u64() as usize) % bad.len();
        bad[idx] ^= (next_u64() as u8).max(1);
        let _ = raster_v2::decompress(&bad, rgba_hdr.len());
    }
    let mut p16 = "P6\n48 48\n65535\n".as_bytes().to_vec();
    for y in 0..48usize {
        for x in 0..48usize {
            let v0 = ((x * 900 + y * 400) & 0xFFFF) as u16;
            let v1 = ((x * 600 + y * 700) & 0xFFFF) as u16;
            let v2 = ((x * 300 + y * 1100) & 0xFFFF) as u16;
            p16.extend_from_slice(&v0.to_be_bytes());
            p16.extend_from_slice(&v1.to_be_bytes());
            p16.extend_from_slice(&v2.to_be_bytes());
        }
    }
    let c_p16_l3 = raster_v2::compress(&p16, 3).unwrap();
    assert_eq!(c_p16_l3[0], 10, "expected MODE_PNM16_FAST (10)");
    assert_eq!(raster_v2::decompress(&c_p16_l3, p16.len()).unwrap(), p16);
    let c_p16_l6 = raster_v2::compress(&p16, 6).unwrap();
    assert_eq!(c_p16_l6[0], 6, "expected MODE_PNM16 (6)");
    assert_eq!(raster_v2::decompress(&c_p16_l6, p16.len()).unwrap(), p16);
    for _ in 0..500 {
        let mut bad = c_p16_l3.clone();
        let idx = (next_u64() as usize) % bad.len();
        bad[idx] ^= (next_u64() as u8).max(1);
        let _ = raster_v2::decompress(&bad, p16.len());
    }
    assert!(raster_v2::decompress(&[9u8, 0, 1, 1, 1, 1, 1, 0, 4, 0], 100).is_err());

    // 3. BCJ forward_fast (x86-64 E8/E9-only) + filtered SWAR ext_flag=1 + MODE_WASM_V2 (0xFC + noncanon + 0xFD raw).
    let mut x86 = make_x86_pe_like();
    let (tf, mf) = bcj::forward_fast(&x86, bcj::MODE_X86).unwrap();
    assert_eq!(mf[1], 0, "forward_fast must set ext_flag=0");
    assert_eq!(bcj::inverse(&tf, &mf, x86.len()).unwrap(), x86);
    for o in [120usize, 127, 128, 129, 130, 136, 137] {
        if o + 8 < x86.len() {
            x86[o] = 0x48;
            x86[o + 1] = 0x8D;
            x86[o + 2] = 0x05;
        }
    }
    let (te, me) = bcj::forward(&x86, bcj::MODE_X86).unwrap();
    assert_eq!(bcj::inverse(&te, &me, x86.len()).unwrap(), x86);

    let mut wasm_sec = Vec::new();
    let n_funcs = 20u32;
    wasm_sec.push(n_funcs as u8);
    for fi in 0..n_funcs {
        let mut body = vec![0u8];
        if fi == 3 {
            body.extend_from_slice(&[0xFD, 0x00, 0x0B]);
        } else {
            body.extend_from_slice(&[
                0x20, 0x00, 0x41, 0x05, 0x28, 0x02, 0x04, 0x10, (fi % 5) as u8,
                0xFC, 0x00,
                0xFC, 0x0A, 0x00, 0x00,
                0xFC, 0x0B, 0x00,
                0x02, 0x40, 0x41, 0x01, 0x0B,
                0x0B,
            ]);
        }
        if fi == 2 {
            wasm_sec.push((body.len() as u8) | 0x80);
            wasm_sec.push(0x00);
        } else {
            wasm_sec.push(body.len() as u8);
        }
        wasm_sec.extend_from_slice(&body);
    }
    let mut wasm_v2 = b"\0asm\x01\0\0\0".to_vec();
    wasm_v2.push(10);
    let mut sl = wasm_sec.len();
    while sl >= 0x80 {
        wasm_v2.push((sl as u8) | 0x80);
        sl >>= 7;
    }
    wasm_v2.push(sl as u8);
    wasm_v2.extend_from_slice(&wasm_sec);
    while wasm_v2.len() < 1100 {
        wasm_v2.push(0);
    }
    assert_eq!(bcj::probe(&wasm_v2), Some(bcj::MODE_WASM_V2));
    let (wtr, wmeta) = bcj::forward(&wasm_v2, bcj::MODE_WASM_V2).unwrap();
    assert_eq!(wmeta[0], bcj::MODE_WASM_V2);
    assert_eq!(bcj::inverse(&wtr, &wmeta, wasm_v2.len()).unwrap(), wasm_v2);
    for _ in 0..1000 {
        let mut bm = wmeta.clone();
        let idx = (next_u64() as usize) % bm.len();
        bm[idx] ^= (next_u64() as u8).max(1);
        let _ = bcj::inverse(&wtr, &bm, wasm_v2.len());
    }
    for _ in 0..500 {
        let mut bt = wtr.clone();
        let idx = (next_u64() as usize) % bt.len();
        bt[idx] ^= (next_u64() as u8).max(1);
        let _ = bcj::inverse(&bt, &wmeta, wasm_v2.len());
    }
    assert!(bcj::inverse(&wtr, &[bcj::MODE_WASM_V2, 0xFF, 0xFF, 0xFF], wasm_v2.len()).is_err());
    assert!(bcj::inverse(&wtr, &[bcj::MODE_WASM_V2, 0x80, 0x00], wasm_v2.len()).is_err());
    let mut wmeta_trail = wmeta.clone();
    wmeta_trail.push(0);
    assert!(bcj::inverse(&wtr, &wmeta_trail, wasm_v2.len()).is_err());
}

fn make_x86_pe_like() -> Vec<u8> {
    let mut v = vec![0x90u8; 4096];
    v[0] = b'M'; v[1] = b'Z';
    v[0x3C..0x40].copy_from_slice(&64u32.to_le_bytes());
    v[64..68].copy_from_slice(b"PE\0\0");
    v[68..70].copy_from_slice(&0x8664u16.to_le_bytes());
    v[70..72].copy_from_slice(&1u16.to_le_bytes());
    v[84..86].copy_from_slice(&0u16.to_le_bytes());
    v[88..94].copy_from_slice(b".text\0");
    v[104..108].copy_from_slice(&3584u32.to_le_bytes());
    v[108..112].copy_from_slice(&256u32.to_le_bytes());
    v[124..128].copy_from_slice(&0x6000_0020u32.to_le_bytes());
    for i in (256..3800).step_by(32) {
        v[i] = 0xE8;
        v[i + 1..i + 5].copy_from_slice(&(0x1000u32.wrapping_sub(i as u32)).to_le_bytes());
        v[i + 10] = 0x0F;
        v[i + 11] = 0x84;
        v[i + 12..i + 16].copy_from_slice(&0x40u32.to_le_bytes());
    }
    v
}

#[test]
fn phase9_rifx_hdr_rle_period_pfm_os2_bmp_and_adversarial() {
    let mut seed = 0x9A9A_2026_CAFE_1337u64;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    // 1. Audio: FLLR zero-padded header & trailer RLE roundtrip (CH_HDR_RLE_FLAG = 0x80).
    let mut fllr_wav = Vec::new();
    let mut pcm_16 = Vec::new();
    for i in 0..4200i32 {
        let s = (((i as f64) * 0.04).sin() * 14000.0) as i16;
        pcm_16.extend_from_slice(&s.to_le_bytes());
    }
    let fllr_size = 4044usize;
    let riff_size = 4 + (8 + 16) + (8 + fllr_size) + (8 + pcm_16.len()) + (8 + 512);
    fllr_wav.extend_from_slice(b"RIFF");
    fllr_wav.extend_from_slice(&(riff_size as u32).to_le_bytes());
    fllr_wav.extend_from_slice(b"WAVE");
    fllr_wav.extend_from_slice(b"fmt ");
    fllr_wav.extend_from_slice(&16u32.to_le_bytes());
    fllr_wav.extend_from_slice(&1u16.to_le_bytes());
    fllr_wav.extend_from_slice(&1u16.to_le_bytes());
    fllr_wav.extend_from_slice(&44100u32.to_le_bytes());
    fllr_wav.extend_from_slice(&88200u32.to_le_bytes());
    fllr_wav.extend_from_slice(&2u16.to_le_bytes());
    fllr_wav.extend_from_slice(&16u16.to_le_bytes());
    fllr_wav.extend_from_slice(b"FLLR");
    fllr_wav.extend_from_slice(&(fllr_size as u32).to_le_bytes());
    fllr_wav.resize(fllr_wav.len() + fllr_size, 0);
    fllr_wav.extend_from_slice(b"data");
    fllr_wav.extend_from_slice(&(pcm_16.len() as u32).to_le_bytes());
    fllr_wav.extend_from_slice(&pcm_16);
    fllr_wav.extend_from_slice(b"PAD ");
    fllr_wav.extend_from_slice(&512u32.to_le_bytes());
    fllr_wav.resize(fllr_wav.len() + 512, 0);
    assert!(audio::probe(&fllr_wav));
    for lvl in [3u8, 6] {
        let c = audio::compress(&fllr_wav, lvl).expect("fllr wav must compress");
        assert_ne!(c[2] & 0x80, 0, "expected CH_HDR_RLE_FLAG on L{lvl}");
        assert_eq!(audio::decompress(&c, fllr_wav.len()).unwrap(), fllr_wav);
        for _ in 0..400 {
            let mut m = c.clone();
            let idx = (next_u64() as usize) % m.len();
            m[idx] ^= (next_u64() as u8).max(1);
            let _ = audio::decompress(&m, fllr_wav.len());
        }
        for n in 0..c.len().min(64) {
            assert!(audio::decompress(&c[..n], fllr_wav.len()).is_err());
        }
    }

    // 2. Audio: RIFX big-endian WAV (non-periodic smooth ramp roundtrips; periodic sine bails out).
    let make_rifx_i32 = |pcm: &[u8]| {
        let mut v = Vec::with_capacity(44 + pcm.len());
        v.extend_from_slice(b"RIFX");
        v.extend_from_slice(&((36 + pcm.len()) as u32).to_be_bytes());
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&16u32.to_be_bytes());
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&1u16.to_be_bytes());
        v.extend_from_slice(&44100u32.to_be_bytes());
        v.extend_from_slice(&(44100u32 * 4).to_be_bytes());
        v.extend_from_slice(&4u16.to_be_bytes());
        v.extend_from_slice(&32u16.to_be_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(pcm.len() as u32).to_be_bytes());
        v.extend_from_slice(pcm);
        v
    };
    let mut smooth_be = Vec::with_capacity(2048 * 4);
    for i in 0..2048i32 {
        smooth_be.extend_from_slice(&(i * 1024).to_be_bytes());
    }
    let rifx_smooth = make_rifx_i32(&smooth_be);
    assert!(audio::probe(&rifx_smooth));
    let rc = audio::compress(&rifx_smooth, 6).expect("smooth rifx i32 should compress");
    assert_eq!(audio::decompress(&rc, rifx_smooth.len()).unwrap(), rifx_smooth);

    // Periodic 1 kHz / 44.1 kHz (period 441) i32 BE & LE WAVs must bail out cleanly (None).
    let mut per_be = Vec::with_capacity(4410 * 4);
    let mut per_le = Vec::with_capacity(4410 * 4);
    for i in 0..4410usize {
        let s = (((i % 441) as f64) * std::f64::consts::TAU / 441.0).sin() * 1_000_000_000.0;
        let v = s as i32;
        per_be.extend_from_slice(&v.to_be_bytes());
        per_le.extend_from_slice(&v.to_le_bytes());
    }
    let rifx_per = make_rifx_i32(&per_be);
    let riff_per = make_wav(1, 32, 44100, &per_le, false, false, b"");
    assert!(audio::compress(&rifx_per, 3).is_none());
    assert!(audio::compress(&rifx_per, 6).is_none());
    assert!(audio::compress(&riff_per, 3).is_none());
    assert!(audio::compress(&riff_per, 6).is_none());

    // Float WAVs must not match PCM audio::probe.
    let mut fwav = make_wav(1, 32, 44100, &per_le, false, false, b"");
    fwav[20..22].copy_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    assert!(!audio::probe(&fwav));

    // Reject corrupt RLE header flag & overflowed zero_rle_decode.
    let mut bad_rle = vec![0x42u8, 1, 0x81, 1, 4, 0x80, 0x05, 0];
    bad_rle.extend_from_slice(&[0; 8]);
    assert!(audio::decompress(&bad_rle, 16).is_err());

    // 3. Raster: PFM submode=1 (dedup + gray + lane) & submode=0 (continuous noisy HDR) & Pf grayscale.
    let mut pfm_dedup = b"PF\n64 64\n-1.0\n".to_vec();
    for y in 0..64usize {
        for x in 0..64usize {
            let v: f32 = if y == 17 && x >= 10 && x < 22 {
                // Non-gray exception pixels.
                pfm_dedup.extend_from_slice(&((x as f32) * 0.013).to_le_bytes());
                pfm_dedup.extend_from_slice(&(0.2f32).to_le_bytes());
                pfm_dedup.extend_from_slice(&(-(x as f32) * 0.007).to_le_bytes());
                continue;
            } else if (y / 8 + x / 16) % 2 == 0 {
                35.0 / 255.0
            } else {
                0.0
            };
            let vb = v.to_le_bytes();
            pfm_dedup.extend_from_slice(&vb);
            pfm_dedup.extend_from_slice(&vb);
            pfm_dedup.extend_from_slice(&vb);
        }
    }
    assert!(raster_v2::probe(&pfm_dedup));
    for lvl in [3u8, 6, 10] {
        let c = raster_v2::compress(&pfm_dedup, lvl).expect("pfm dedup must compress");
        assert_eq!(c[0], 11);
        assert_eq!(raster_v2::decompress(&c, pfm_dedup.len()).unwrap(), pfm_dedup);
        for _ in 0..600 {
            let mut m = c.clone();
            let idx = (next_u64() as usize) % m.len();
            m[idx] ^= (next_u64() as u8).max(1);
            let _ = raster_v2::decompress(&m, pfm_dedup.len());
        }
        for n in 0..c.len().min(64) {
            assert!(raster_v2::decompress(&c[..n], pfm_dedup.len()).is_err());
        }
    }

    // Grayscale Pf PFM with big-endian scale (+1.0) and smooth gradient (submode 0 or 1).
    let mut pf_grad = b"Pf\n32 32\n1.0\n".to_vec();
    for y in 0..32usize {
        for x in 0..32usize {
            let v = ((y * 32 + x) as f32) * 0.001 + (((y ^ x) & 7) as f32) * 0.1;
            pf_grad.extend_from_slice(&v.to_be_bytes());
        }
    }
    assert!(raster_v2::probe(&pf_grad));
    for lvl in [3u8, 6] {
        let c = raster_v2::compress(&pf_grad, lvl).expect("pf_grad must compress");
        assert_eq!(c[0], 11);
        assert_eq!(raster_v2::decompress(&c, pf_grad.len()).unwrap(), pf_grad);
    }

    // Invalid PFM headers (zero scale, NaN scale, bad length) must be rejected.
    assert!(!raster_v2::probe(b"PF\n4 4\n0.0\n01234567890123456789"));
    assert!(!raster_v2::probe(b"PF\n4 4\nnan\n01234567890123456789"));
    assert!(!raster_v2::probe(b"PF\n4 4\n-1.0\nshort"));
    assert!(raster_v2::decompress(&[11, 14, 64, 64, 3], 64 * 64 * 12 + 14).is_err());
    assert!(raster_v2::decompress(&[11, 0xFF, 0xFF, 0xFF], 64).is_err());

    // 4. Raster: OS/2 BITMAPCOREHEADER (dib=12) 4-bit (L3=None, L6=MODE_PAL_CTX), 24-bit, and BI_BITFIELDS 32-bit RGBA.
    let make_os2_bmp = |w: u16, h: u16, bpp: u16, pal_len: usize, body: &[u8]| {
        let start = 26 + pal_len;
        let mut v = Vec::with_capacity(start + body.len());
        v.extend_from_slice(b"BM");
        v.extend_from_slice(&((start + body.len()) as u32).to_le_bytes());
        v.extend_from_slice(&[0; 4]);
        v.extend_from_slice(&(start as u32).to_le_bytes());
        v.extend_from_slice(&12u32.to_le_bytes());
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&bpp.to_le_bytes());
        v.resize(start, 0x11);
        v.extend_from_slice(body);
        v
    };
    let st4 = (((64 + 1) / 2) + 3) & !3;
    let mut b4_body = vec![0u8; st4 * 64];
    for y in 0..64usize {
        for x in 0..32usize {
            b4_body[y * st4 + x] = (((y / 8) & 15) * 17) as u8;
        }
    }
    let os2_4 = make_os2_bmp(64, 64, 4, 16 * 3, &b4_body);
    assert!(raster_v2::probe(&os2_4));
    assert!(raster_v2::compress(&os2_4, 3).is_none());
    let os2_4_c = raster_v2::compress(&os2_4, 6).expect("os2 4-bit L6 should compress");
    assert_eq!(os2_4_c[0], 4);
    assert_eq!(raster_v2::decompress(&os2_4_c, os2_4.len()).unwrap(), os2_4);

    let os2_1 = make_os2_bmp(64, 64, 1, 2 * 3, &vec![0u8; 8 * 64]);
    assert!(!raster_v2::probe(&os2_1));
    let os2_8 = make_os2_bmp(64, 64, 8, 256 * 3, &vec![0u8; 64 * 64]);
    assert!(raster_v2::probe(&os2_8));
    let os2_8_c = raster_v2::compress(&os2_8, 3).expect("small os2 8-bit should compress via MODE_BMP_IDX");
    assert_eq!(os2_8_c[0], 12);
    assert_eq!(raster_v2::decompress(&os2_8_c, os2_8.len()).unwrap(), os2_8);
    // Larger (>64 KiB body) OS/2 8-bit BMP returns None so LZ/BWT handles it.
    let os2_8_lg = make_os2_bmp(256, 260, 8, 256 * 3, &vec![0u8; 256 * 260]);
    assert!(raster_v2::compress(&os2_8_lg, 6).is_none());

    let st24 = (32 * 3 + 3) & !3;
    let mut b24_body = vec![0u8; st24 * 32];
    for y in 0..32usize {
        for x in 0..32usize {
            let o = y * st24 + x * 3;
            b24_body[o] = (x * 8) as u8;
            b24_body[o + 1] = (y * 8) as u8;
            b24_body[o + 2] = ((x + y) * 4) as u8;
        }
    }
    let os2_24 = make_os2_bmp(32, 32, 24, 0, &b24_body);
    assert!(raster_v2::probe(&os2_24));
    for lvl in [3u8, 6] {
        let c = raster_v2::compress(&os2_24, lvl).expect("os2 24-bit should compress");
        assert_eq!(raster_v2::decompress(&c, os2_24.len()).unwrap(), os2_24);
    }

    // BI_BITFIELDS (comp=3) 32-bit RGBA BMP.
    let mut bf32 = vec![0u8; 138 + 32 * 32 * 4];
    bf32[0..2].copy_from_slice(b"BM");
    let blen = bf32.len() as u32;
    bf32[2..6].copy_from_slice(&blen.to_le_bytes());
    bf32[10..14].copy_from_slice(&138u32.to_le_bytes());
    bf32[14..18].copy_from_slice(&124u32.to_le_bytes());
    bf32[18..22].copy_from_slice(&32i32.to_le_bytes());
    bf32[22..26].copy_from_slice(&32i32.to_le_bytes());
    bf32[26..28].copy_from_slice(&1u16.to_le_bytes());
    bf32[28..30].copy_from_slice(&32u16.to_le_bytes());
    bf32[30..34].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
    for y in 0..32usize {
        for x in 0..32usize {
            let o = 138 + (y * 32 + x) * 4;
            bf32[o] = (x * 7) as u8;
            bf32[o + 1] = (y * 7) as u8;
            bf32[o + 2] = (x * 3 + y * 5) as u8;
            bf32[o + 3] = 255;
        }
    }
    assert!(raster_v2::probe(&bf32));
    for lvl in [3u8, 6, 10] {
        let c = raster_v2::compress(&bf32, lvl).expect("bf32 should compress");
        assert_eq!(raster_v2::decompress(&c, bf32.len()).unwrap(), bf32);
    }
}

#[test]
fn phase10_bmp_idx_small_pnm16_and_bcj_in_place() {
    let mut seed = 0x1010_2026_BEEF_7777u64;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    // 1. MODE_BMP_IDX = 12: 8-bit BMP with linear 256-entry RGBQUAD palette + planar ramp body.
    let mut bmp8 = Vec::with_capacity(1078 + 128 * 64);
    bmp8.extend_from_slice(b"BM");
    bmp8.extend_from_slice(&((1078u32 + 128 * 64)).to_le_bytes());
    bmp8.extend_from_slice(&[0; 4]);
    bmp8.extend_from_slice(&1078u32.to_le_bytes());
    bmp8.extend_from_slice(&40u32.to_le_bytes());
    bmp8.extend_from_slice(&127i32.to_le_bytes());
    bmp8.extend_from_slice(&64i32.to_le_bytes());
    bmp8.extend_from_slice(&1u16.to_le_bytes());
    bmp8.extend_from_slice(&8u16.to_le_bytes());
    bmp8.extend_from_slice(&[0; 24]);
    for i in 0..256u32 {
        let v = i as u8;
        bmp8.extend_from_slice(&[v, v, v, 0]);
    }
    for y in 0..64usize {
        for x in 0..128usize {
            bmp8.push(((x * 2 + y * 3) & 255) as u8);
        }
    }
    assert!(raster_v2::probe(&bmp8));
    for lvl in [3u8, 6, 10] {
        let c = raster_v2::compress(&bmp8, lvl).expect("bmp_idx must compress");
        assert_eq!(c[0], 12);
        assert!(c.len() < 700, "unexpectedly large MODE_BMP_IDX: {}", c.len());
        assert_eq!(raster_v2::decompress(&c, bmp8.len()).unwrap(), bmp8);
        for _ in 0..300 {
            let mut m = c.clone();
            let idx = (next_u64() as usize) % m.len();
            m[idx] ^= (next_u64() as u8).max(1);
            let _ = raster_v2::decompress(&m, bmp8.len());
        }
        for n in 0..c.len().min(64) {
            assert!(raster_v2::decompress(&c[..n], bmp8.len()).is_err());
        }
    }
    // Reject bad MODE_BMP_IDX flags & truncated payloads.
    assert!(raster_v2::decompress(&[12, 10, 10, 4, 4, 0, 5, 0, 0, 0], 26).is_err());
    assert!(raster_v2::decompress(&[12, 0xFF, 0xFF, 0xFF], 64).is_err());

    // 2. Small 16-bit PGM (<4096 samples) uses MODE_PNM16 (6) even at L3.
    let mut p16_small = b"P5\n20 100\n65535\n".to_vec();
    for y in 0..100u16 {
        let val = 65535u16.wrapping_sub(y.wrapping_mul(662));
        for _ in 0..20 {
            p16_small.extend_from_slice(&val.to_be_bytes());
        }
    }
    let c16 = raster_v2::compress(&p16_small, 3).expect("small p16 should compress");
    assert_eq!(c16[0], 6);
    assert!(c16.len() < 265, "small p16 L3 too large: {}", c16.len());
    assert_eq!(raster_v2::decompress(&c16, p16_small.len()).unwrap(), p16_small);

    // 3. bcj::inverse_in_place for fixed-length modes (1=x86, 2=ARM64, 4=RISC-V) + WASM rejection.
    let pe = make_x86_pe_like();
    let (mut pe_tr, pe_meta) = bcj::forward_fast(&pe, bcj::MODE_X86).unwrap();
    assert_eq!(pe_meta[1], 0);
    bcj::inverse_in_place(&mut pe_tr, &pe_meta).unwrap();
    assert_eq!(pe_tr, pe);
    let (mut pe_ext, pe_ext_meta) = bcj::forward(&pe, bcj::MODE_X86).unwrap();
    bcj::inverse_in_place(&mut pe_ext, &pe_ext_meta).unwrap();
    assert_eq!(pe_ext, pe);

    // Dense random E8/E9 x86 buffer (exercises 16B lazy dual-SWAR tail & spillover edges).
    let mut x86_rand = vec![0u8; 4097];
    for b in &mut x86_rand {
        let r = next_u64() as u8;
        *b = if r < 80 { 0xE8 | (r & 1) } else { r };
    }
    let (mut xr_tr, xr_meta) = bcj::forward_fast(&x86_rand, bcj::MODE_X86).unwrap();
    let xr_ref = bcj::inverse(&xr_tr, &xr_meta, x86_rand.len()).unwrap();
    assert_eq!(xr_ref, x86_rand);
    bcj::inverse_in_place(&mut xr_tr, &xr_meta).unwrap();
    assert_eq!(xr_tr, x86_rand);

    // ARM64 branchless 4-word unroll + tail (length not divisible by 16).
    let mut arm_code = Vec::new();
    for i in 0..131u32 {
        let insn = match i % 3 {
            0 => 0x9400_0000u32 | (0x1234u32.wrapping_sub(i * 4) & 0x03FF_FFFF),
            1 => 0x9000_0001u32 | (((i & 3) << 29) | (((0x20u32 + i) & 0x7FFFF) << 5)),
            _ => 0xD503_201Fu32, // NOP
        };
        arm_code.extend_from_slice(&insn.to_le_bytes());
    }
    let arm_elf = make_synth_elf64(183, &arm_code);
    let (mut arm_tr, arm_meta) = bcj::forward_fast(&arm_elf, bcj::MODE_ARM64).unwrap();
    bcj::inverse_in_place(&mut arm_tr, &arm_meta).unwrap();
    assert_eq!(arm_tr, arm_elf);

    // RISC-V MODE_RISCV = 4.
    let mut rv_code = Vec::new();
    for i in 0..64u32 {
        rv_code.extend_from_slice(&(((i << 12) | (6 << 7) | 0x17u32).to_le_bytes()));
        rv_code.extend_from_slice(&((((i * 4) << 20) | (6 << 15) | (1 << 7) | 0x67u32).to_le_bytes()));
    }
    let rv_elf = make_synth_elf64(243, &rv_code);
    let (mut rv_tr, rv_meta) = bcj::forward(&rv_elf, bcj::MODE_RISCV).unwrap();
    bcj::inverse_in_place(&mut rv_tr, &rv_meta).unwrap();
    assert_eq!(rv_tr, rv_elf);

    // Variable-length WASM modes (3 and 5) and corrupt meta must return Err in inverse_in_place.
    let wasm = make_synth_wasm(false);
    let (mut w1, wm1) = bcj::forward(&wasm, bcj::MODE_WASM).unwrap();
    assert!(bcj::inverse_in_place(&mut w1, &wm1).is_err());
    let (mut w2, wm2) = bcj::forward(&wasm, bcj::MODE_WASM_V2).unwrap();
    assert!(bcj::inverse_in_place(&mut w2, &wm2).is_err());
    assert!(bcj::inverse_in_place(&mut [0u8; 8], &[]).is_err());
    assert!(bcj::inverse_in_place(&mut [0u8; 8], &[1, 2, 1, 0, 8]).is_err());
    assert!(bcj::inverse_in_place(&mut [0u8; 8], &[1, 0, 1, 4, 8]).is_err());
}

#[test]
fn phase11_audio8_bail_bmp_idx_guard_and_pix_cache() {
    let mut seed = 0x1111_2026_FACE_9999u64;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    // 1. 8-bit unsigned PCM WAVs cleanly bail out so LZ/BWT handles SFX/chiptunes.
    let pcm8: Vec<u8> = (0..4096usize).map(|i| if (i / 16) % 2 == 0 { 128 } else { 200 }).collect();
    let wav8 = make_wav(1, 8, 22050, &pcm8, false, false, b"");
    assert!(!audio::probe(&wav8));
    assert!(audio::compress(&wav8, 3).is_none());
    assert!(audio::compress(&wav8, 6).is_none());

    // 2. MODE_BMP_IDX = 12 >=4x residual gain guard rejects textured/noisy 8-bit BMPs.
    let mut bmp_noisy = Vec::with_capacity(1078 + 128 * 64);
    bmp_noisy.extend_from_slice(b"BM");
    bmp_noisy.extend_from_slice(&((1078u32 + 128 * 64)).to_le_bytes());
    bmp_noisy.extend_from_slice(&[0; 4]);
    bmp_noisy.extend_from_slice(&1078u32.to_le_bytes());
    bmp_noisy.extend_from_slice(&40u32.to_le_bytes());
    bmp_noisy.extend_from_slice(&128i32.to_le_bytes());
    bmp_noisy.extend_from_slice(&64i32.to_le_bytes());
    bmp_noisy.extend_from_slice(&1u16.to_le_bytes());
    bmp_noisy.extend_from_slice(&8u16.to_le_bytes());
    bmp_noisy.extend_from_slice(&[0; 24]);
    for i in 0..256u32 {
        let v = i as u8;
        bmp_noisy.extend_from_slice(&[v, v, v, 0]);
    }
    for _ in 0..(128 * 64) {
        bmp_noisy.push(((next_u64() >> 32) as u8) & 0x7F);
    }
    assert!(raster_v2::compress(&bmp_noisy, 3).is_none());
    assert!(raster_v2::compress(&bmp_noisy, 6).is_none());

    // 3. MODE_PIX_CACHE = 13: flat >256-color 24-bit TGA & 32-bit BMP atlas roundtrips + fuzz.
    let mut tga24 = vec![0u8; 18];
    tga24[2] = 2; // uncompressed true-color
    tga24[12..14].copy_from_slice(&128u16.to_le_bytes());
    tga24[14..16].copy_from_slice(&128u16.to_le_bytes());
    tga24[16] = 24;
    let pal300: Vec<[u8; 3]> = (0..300usize)
        .map(|_| {
            let v = next_u64() >> 16;
            [v as u8, (v >> 8) as u8, (v >> 16) as u8]
        })
        .collect();
    for y in 0..128usize {
        for x in 0..128usize {
            if y >= 52 && y < 76 && x >= 24 && x < 104 {
                // >256 distinct pseudo-random colors repeated in small texel islands.
                let idx = ((x / 2) * 7 + (y / 2) * 13 + x % 3) % pal300.len();
                tga24.extend_from_slice(&pal300[idx]);
            } else if (x / 64 + y / 64) % 2 == 0 {
                tga24.extend_from_slice(&[0x00, 0xD8, 0xFF]);
            } else {
                tga24.extend_from_slice(&[0x12, 0x34, 0x56]);
            }
        }
    }
    assert!(raster_v2::probe(&tga24));
    for lvl in [3u8, 6, 10] {
        let c = raster_v2::compress(&tga24, lvl).expect("tga24 atlas should compress");
        assert_eq!(c[0], 13, "expected MODE_PIX_CACHE on L{lvl}");
        assert_eq!(raster_v2::decompress(&c, tga24.len()).unwrap(), tga24);
        for _ in 0..300 {
            let mut m = c.clone();
            let idx = (next_u64() as usize) % m.len();
            m[idx] ^= (next_u64() as u8).max(1);
            let _ = raster_v2::decompress(&m, tga24.len());
        }
        for n in 0..c.len().min(64) {
            assert!(raster_v2::decompress(&c[..n], tga24.len()).is_err());
        }
    }

    // 32-bit RGBA atlas exercising ch == 4 path in MODE_PIX_CACHE.
    let mut px32 = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64usize {
        for x in 0..64usize {
            if y >= 24 && y < 40 && x >= 16 && x < 48 {
                px32.extend_from_slice(&[(x * 5) as u8, (y * 6) as u8, (x + y) as u8, 255]);
            } else {
                px32.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xFF]);
            }
        }
    }
    let bmp32 = make_bmp(64, 64, 32, &px32, 0, b"");
    let c32 = raster_v2::compress(&bmp32, 3).expect("bmp32 atlas should compress");
    assert_eq!(raster_v2::decompress(&c32, bmp32.len()).unwrap(), bmp32);

    // Reject corrupt MODE_PIX_CACHE flags & invalid geometry.
    assert!(raster_v2::decompress(&[13, 0, 4, 4, 1, 0, 4, 0, 0], 16).is_err()); // ch == 1 rejected
    assert!(raster_v2::decompress(&[13, 0, 4, 4, 3, 0, 12, 0, 2], 48).is_err()); // flag == 2 rejected
    assert!(raster_v2::decompress(&[13, 0xFF, 0xFF, 0xFF], 48).is_err());
}

#[test]
fn phase12_tiff_and_wasm_v2_fast() {
    let make_tiff = |le: bool, w: u32, h: u32, spp: u16, bps: u16, comp: u16, tiled: bool, next_ifd: u32, two_strips: bool, body: &[u8]| -> Vec<u8> {
        let pu16 = |buf: &mut Vec<u8>, v: u16| {
            buf.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        };
        let pu32 = |buf: &mut Vec<u8>, v: u32| {
            buf.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        };
        let mut v = Vec::new();
        v.extend_from_slice(if le { b"II\x2A\x00" } else { b"MM\x00\x2A" });
        let data_off = 8u32;
        let body_end = data_off + body.len() as u32;
        // Put extra tables after body, IFD right after tables.
        let bps_off = body_end;
        let mut extra = Vec::new();
        if spp > 2 {
            for _ in 0..spp { pu16(&mut extra, bps); }
        }
        let strip_off_pos = bps_off + extra.len() as u32;
        let half = (body.len() / 2) as u32;
        if two_strips {
            pu32(&mut extra, data_off);
            pu32(&mut extra, data_off + half);
        }
        let strip_bc_pos = bps_off + extra.len() as u32;
        if two_strips {
            pu32(&mut extra, half);
            pu32(&mut extra, body.len() as u32 - half);
        }
        let ifd_off = bps_off + extra.len() as u32;
        // Patch IFD offset at byte 4.
        pu32(&mut v, ifd_off);
        v.extend_from_slice(body);
        v.extend_from_slice(&extra);

        let n_tags: u16 = if tiled { 8 } else { 7 };
        pu16(&mut v, n_tags);
        let add_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32, short_inline: Option<u16>| {
            pu16(buf, tag);
            pu16(buf, ty);
            pu32(buf, cnt);
            if let Some(sv) = short_inline {
                pu16(buf, sv);
                pu16(buf, 0);
            } else {
                pu32(buf, val);
            }
        };
        add_entry(&mut v, 256, 4, 1, w, None);
        add_entry(&mut v, 257, 4, 1, h, None);
        if spp > 2 {
            add_entry(&mut v, 258, 3, spp as u32, bps_off, None);
        } else {
            add_entry(&mut v, 258, 3, 1, 0, Some(bps));
        }
        add_entry(&mut v, 259, 3, 1, 0, Some(comp));
        if two_strips {
            add_entry(&mut v, 273, 4, 2, strip_off_pos, None);
        } else {
            add_entry(&mut v, 273, 4, 1, data_off, None);
        }
        add_entry(&mut v, 277, 3, 1, 0, Some(spp));
        if two_strips {
            add_entry(&mut v, 279, 4, 2, strip_bc_pos, None);
        } else {
            add_entry(&mut v, 279, 4, 1, body.len() as u32, None);
        }
        if tiled {
            add_entry(&mut v, 322, 4, 1, 16, None);
        }
        pu32(&mut v, next_ifd);
        v
    };

    // Smooth RGB 8-bit LE (two contiguous strips) & grayscale 8-bit BE (single strip).
    let mut rgb = Vec::with_capacity(64 * 48 * 3);
    for y in 0..48usize {
        for x in 0..64usize {
            let g = ((x * 3 + y * 2) & 255) as u8;
            rgb.extend_from_slice(&[g.wrapping_add(1), g, g.wrapping_sub(1)]);
        }
    }
    let tif_le = make_tiff(true, 64, 48, 3, 8, 1, false, 0, true, &rgb);
    assert!(raster_v2::probe(&tif_le));
    for lvl in [3u8, 6, 10] {
        let c = raster_v2::compress(&tif_le, lvl).expect("uncompressed LE RGB TIFF should compress");
        assert_eq!(raster_v2::decompress(&c, tif_le.len()).unwrap(), tif_le);
    }

    let gray: Vec<u8> = (0..48usize).flat_map(|y| (0..64usize).map(move |x| ((x * 3 + (y / 4)) & 255) as u8)).collect();
    let tif_be = make_tiff(false, 64, 48, 1, 8, 1, false, 0, false, &gray);
    assert!(raster_v2::probe(&tif_be));
    let cb = raster_v2::compress(&tif_be, 3).expect("uncompressed BE gray TIFF should compress");
    assert_eq!(raster_v2::decompress(&cb, tif_be.len()).unwrap(), tif_be);

    // Reject compressed (comp=7), tiled (tag 322), multi-page (next_ifd!=0), and 16-bit TIFFs.
    assert!(!raster_v2::probe(&make_tiff(true, 64, 48, 3, 8, 7, false, 0, false, &rgb)));
    assert!(!raster_v2::probe(&make_tiff(true, 64, 48, 3, 8, 1, true, 0, false, &rgb)));
    assert!(!raster_v2::probe(&make_tiff(true, 64, 48, 3, 8, 1, false, 12, false, &rgb)));
    assert!(!raster_v2::probe(&make_tiff(true, 64, 48, 1, 16, 1, false, 0, false, &vec![0u8; 64 * 48 * 2])));

    // Noisy SAR-like 8-bit TIFF must bail out via tiff_delta_worthwhile (None).
    let mut seed = 0x1212_2026_ABCD_4321u64;
    let noisy: Vec<u8> = (0..(64 * 48)).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as u8) & 0x7F
    }).collect();
    let tif_noisy = make_tiff(true, 64, 48, 1, 8, 1, false, 0, false, &noisy);
    assert!(raster_v2::compress(&tif_noisy, 3).is_none());

    // MODE_WASM_V2 fast 1-byte + slow multi-byte LEB128 roundtrip & truncation check.
    let mut sec = vec![1u8]; // 1 function
    let mut body = vec![0x00u8]; // 0 local decls
    for i in 0..80u32 {
        body.push(0x41); // i32.const
        let mut v = if i % 4 == 0 { 300 + i * 17 } else { i & 0x3F };
        loop {
            if v >= 0x80 { body.push((v as u8) | 0x80); v >>= 7; } else { body.push(v as u8); break; }
        }
        body.push(0x10); // call
        if i % 5 == 0 { body.extend_from_slice(&[0x82, 0x01]); } else { body.push(0x01); }
        body.extend_from_slice(&[0x6A, 0x1A]); // i32.add, drop
    }
    body.push(0x0B); // end
    let mut bl = body.len();
    while bl >= 0x80 { sec.push((bl as u8) | 0x80); bl >>= 7; }
    sec.push(bl as u8);
    sec.extend_from_slice(&body);
    let mut wasm = b"\0asm\x01\0\0\0\x0A".to_vec();
    let mut sl = sec.len();
    while sl >= 0x80 { wasm.push((sl as u8) | 0x80); sl >>= 7; }
    wasm.push(sl as u8);
    wasm.extend_from_slice(&sec);
    wasm.resize(wasm.len().max(1100), 0);
    assert_eq!(bcj::probe(&wasm), Some(bcj::MODE_WASM_V2));
    let (wtr, wmeta) = bcj::forward(&wasm, bcj::MODE_WASM_V2).unwrap();
    assert_eq!(bcj::inverse(&wtr, &wmeta, wasm.len()).unwrap(), wasm);
    assert!(bcj::inverse(&wtr[..wtr.len() - 1], &wmeta, wasm.len()).is_err());
}
