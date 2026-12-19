#![forbid(unsafe_code)]

use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use prism_isa::{adler32, crc32_ieee, crc32_update};
use prism_peel::{
    peel_gzip_verified, peel_jpeg_v2_verified, peel_jpeg_verified, peel_pdf_verified,
    peel_png_verified, peel_raw_deflate_verified, peel_tar_verified, peel_zip_verified,
    peel_zlib_verified, JpegDctHint, PeeledPdfContainer, PeeledTarContainer, PeeledZipContainer,
};
use prism_vm::archive_reader::MemoryArchiveReader;
use prism_vm::deflate_replay::replay_deflate_decode;
use prism_vm::jpeg_replay::{replay_jpeg_10streams, replay_jpeg_v2_multiscan};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn usize(&mut self, max_excl: usize) -> usize {
        if max_excl == 0 {
            0
        } else {
            (self.next_u64() as usize) % max_excl
        }
    }

    fn u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

fn demo_showcase_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("samples")
        .join("demo_showcase.pzm")
}

fn extract_demo_entry(demo_bytes: &[u8], name: &str) -> Vec<u8> {
    let reader = MemoryArchiveReader::open(demo_bytes).expect("open demo_showcase.pzm");
    let idx = reader
        .index
        .files
        .iter()
        .position(|f| f.path.ends_with(name))
        .unwrap_or_else(|| panic!("missing {name} in demo_showcase.pzm"));
    reader.extract_file(idx).expect("extract demo fixture")
}

fn stored_deflate(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if data.is_empty() {
        out.push(1);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
        return out;
    }
    let mut chunks = data.chunks(65535).peekable();
    while let Some(chunk) = chunks.next() {
        out.push(if chunks.peek().is_none() { 1 } else { 0 });
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    out.extend_from_slice(&stored_deflate(data));
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn gzip_stored(data: &[u8], flg: u8, name: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1F, 0x8B, 8, flg, 0x11, 0x22, 0x33, 0x44, 0, 255];
    if flg & 0x04 != 0 {
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(b"ABCD");
    }
    if flg & 0x08 != 0 {
        out.extend_from_slice(name);
        out.push(0);
    }
    if flg & 0x10 != 0 {
        out.extend_from_slice(b"comment");
        out.push(0);
    }
    if flg & 0x02 != 0 {
        out.extend_from_slice(&0x1234u16.to_le_bytes());
    }
    out.extend_from_slice(&stored_deflate(data));
    out.extend_from_slice(&crc32_ieee(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

fn png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(ctype);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0, ctype);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

fn make_png(width: u32, height: u32, color_type: u8, idat_payloads: &[&[u8]]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    for payload in idat_payloads {
        out.extend_from_slice(&png_chunk(b"IDAT", payload));
    }
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

fn make_synthetic_png() -> Vec<u8> {
    let w = 8u32;
    let h = 4u32;
    let stride = (w as usize) * 3;
    let mut scanlines = Vec::new();
    for r in 0..h as usize {
        scanlines.push((r % 5) as u8);
        for x in 0..stride {
            scanlines.push(((r * 31 + x * 7) & 0xFF) as u8);
        }
    }
    let zl = zlib_stored(&scanlines);
    let split = zl.len() / 2;
    make_png(w, h, 2, &[&zl[..split], &zl[split..]])
}

fn make_synthetic_pdf() -> Vec<u8> {
    let s1 = zlib_stored(b"BT /F1 12 Tf 72 720 Td (Hello Prism PDF stream 1!) Tj ET\n");
    let s2 = zlib_stored(b"q 1 0 0 1 10 20 cm 0 0 100 50 re S Q\n");
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n%");
    out.resize(160, b'a');
    for (idx, (st, sep)) in [(&s1, &b"\n"[..]), (&s2, &b"\r\n"[..])].iter().enumerate() {
        out.extend_from_slice(format!("\n{} 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n", idx + 1, st.len()).as_bytes());
        out.extend_from_slice(st);
        out.extend_from_slice(sep);
        out.extend_from_slice(b"endstream\nendobj\n");
    }
    out.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    out
}

fn make_synthetic_zip() -> Vec<u8> {
    let entries: &[(&str, &[u8], u16)] = &[
        ("doc/a.txt", b"zip deflated alpha payload alpha payload!", 8),
        ("doc/b.bin", b"\x00\x01\x02\x03stored entry bytes", 0),
    ];
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for &(name, data, method) in entries {
        let payload = if method == 8 {
            stored_deflate(data)
        } else {
            data.to_vec()
        };
        let crc = crc32_ieee(data);
        let lh_off = out.len() as u32;
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&payload);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&method.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lh_off.to_le_bytes());
        cd.extend_from_slice(name.as_bytes());
    }
    let cd_off = out.len() as u32;
    out.extend_from_slice(&cd);
    let cd_size = cd.len() as u32;
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn write_tar_checksum(hdr: &mut [u8]) {
    hdr[148..156].fill(b' ');
    let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
    hdr[148..154].copy_from_slice(format!("{sum:06o}").as_bytes());
    hdr[154] = 0;
    hdr[155] = b' ';
}

fn make_synthetic_tar() -> Vec<u8> {
    let records: &[(&str, &[u8], u8)] = &[
        ("PaxHeaders/a.txt", b"22 path=dir/a.txt\n", b'x'),
        ("dir/a.txt", b"hello tar alpha payload!", b'0'),
        ("dir/", b"", b'5'),
        ("dir/b.bin", &[1, 2, 3, 4, 5, 250, 255, 0], b'0'),
    ];
    let mut out = Vec::new();
    for &(name, data, typeflag) in records {
        let mut hdr = [0u8; 512];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
        hdr[156] = typeflag;
        hdr[257..262].copy_from_slice(b"ustar");
        write_tar_checksum(&mut hdr);
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        let pad = (512 - data.len() % 512) % 512;
        out.resize(out.len() + pad, 0);
    }
    out.resize(out.len() + 1024, 0);
    out
}

fn jpeg_segment(marker: u8, data: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFF, marker];
    out.extend_from_slice(&((data.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(data);
    out
}

fn make_synthetic_jpeg(w: u16, h: u16) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    let mut sof = vec![8];
    sof.extend_from_slice(&h.to_be_bytes());
    sof.extend_from_slice(&w.to_be_bytes());
    sof.extend_from_slice(&[1, 1, 0x11, 0]);
    out.extend_from_slice(&jpeg_segment(0xC0, &sof));
    let mut dht_dc = vec![0x00, 0, 1];
    dht_dc.resize(17, 0);
    dht_dc.push(0x00);
    out.extend_from_slice(&jpeg_segment(0xC4, &dht_dc));
    let mut dht_ac = vec![0x10, 0, 1];
    dht_ac.resize(17, 0);
    dht_ac.push(0x00);
    out.extend_from_slice(&jpeg_segment(0xC4, &dht_ac));
    out.extend_from_slice(&jpeg_segment(0xDA, &[1, 1, 0x00, 0, 63, 0]));
    out.push(0x0F);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn reconstruct_pdf(orig_len: usize, p: &PeeledPdfContainer) -> Vec<u8> {
    let mut out = Vec::with_capacity(orig_len);
    for seg in &p.segments {
        let s = seg.prefix_offset as usize;
        out.extend_from_slice(&p.gap_blob[s..s + seg.prefix_len as usize]);
        let comp = replay_deflate_decode(
            &seg.peeled.plaintext,
            &seg.peeled.recipe,
            seg.compressed_len as usize,
        )
        .expect("PDF segment replay must succeed");
        out.extend_from_slice(&comp);
    }
    let s = p.suffix_offset as usize;
    out.extend_from_slice(&p.gap_blob[s..s + p.suffix_len as usize]);
    out
}

fn reconstruct_zip(orig_len: usize, z: &PeeledZipContainer) -> Vec<u8> {
    let mut out = Vec::with_capacity(orig_len);
    for e in &z.entries {
        let s = e.prefix_offset as usize;
        out.extend_from_slice(&z.gap_blob[s..s + e.prefix_len as usize]);
        if e.is_deflated {
            let rc = e.deflate_recipe.as_deref().expect("deflated entry has recipe");
            let comp = replay_deflate_decode(&e.inner_bytes, rc, e.compressed_len as usize)
                .expect("ZIP entry replay must succeed");
            out.extend_from_slice(&comp);
        } else {
            out.extend_from_slice(&e.inner_bytes);
        }
    }
    let s = z.suffix_offset as usize;
    out.extend_from_slice(&z.gap_blob[s..s + z.suffix_len as usize]);
    out
}

fn reconstruct_tar(orig_len: usize, t: &PeeledTarContainer) -> Vec<u8> {
    let mut out = Vec::with_capacity(orig_len);
    for e in &t.entries {
        let s = e.prefix_offset as usize;
        out.extend_from_slice(&t.gap_blob[s..s + e.prefix_len as usize]);
        out.extend_from_slice(&e.inner_bytes);
    }
    let s = t.suffix_offset as usize;
    out.extend_from_slice(&t.gap_blob[s..s + t.suffix_len as usize]);
    out
}

fn reconstruct_png(orig_len: usize, p: &prism_peel::PeeledPngData) -> Vec<u8> {
    let raw_pixels = if p.ycocg {
        prism_vm::transforms::ycocg8_decode(&p.pixels, p.bpp as usize)
    } else {
        p.pixels.clone()
    };
    let stride = p.stride_bytes as usize;
    let rows = p.filters.len();
    let mut scanlines = vec![0u8; rows * (stride + 1)];
    let mut prev = vec![0u8; stride];
    for r in 0..rows {
        let ftype = p.filters[r];
        let src = &raw_pixels[r * stride..(r + 1) * stride];
        let dst = &mut scanlines[r * (stride + 1)..(r + 1) * (stride + 1)];
        dst[0] = ftype;
        let out = &mut dst[1..];
        let bpp = p.bpp as usize;
        match ftype {
            0 => out.copy_from_slice(src),
            1 => {
                for x in 0..stride {
                    let a = if x >= bpp { src[x - bpp] } else { 0 };
                    out[x] = src[x].wrapping_sub(a);
                }
            }
            2 => {
                for x in 0..stride {
                    out[x] = src[x].wrapping_sub(prev[x]);
                }
            }
            3 => {
                for x in 0..stride {
                    let a = if x >= bpp { src[x - bpp] } else { 0 };
                    let b = prev[x];
                    out[x] = src[x].wrapping_sub((((a as u16) + (b as u16)) >> 1) as u8);
                }
            }
            4 => {
                for x in 0..stride {
                    let a = if x >= bpp { src[x - bpp] } else { 0 };
                    let b = prev[x];
                    let c = if x >= bpp { prev[x - bpp] } else { 0 };
                    out[x] = src[x].wrapping_sub(prism_vm::transforms::paeth_predictor(a, b, c));
                }
            }
            _ => panic!("invalid PNG filter {ftype}"),
        }
        prev.copy_from_slice(src);
    }
    replay_deflate_decode(&scanlines, &p.recipe, orig_len).expect("PNG replay must succeed")
}

fn mutate_container(buf: &mut Vec<u8>, rng: &mut Rng) {
    let op = rng.usize(8);
    match op {
        0 if !buf.is_empty() => {
            let idx = rng.usize(buf.len());
            buf[idx] ^= 1u8 << rng.usize(8);
        }
        1 if !buf.is_empty() => {
            let idx = rng.usize(buf.len());
            buf[idx] = rng.u8();
        }
        2 if !buf.is_empty() => {
            let new_len = rng.usize(buf.len());
            buf.truncate(new_len);
        }
        3 if buf.len() >= 4 => {
            // Poison 2 or 4 bytes with boundary values.
            let idx = rng.usize(buf.len() - 3);
            let pat: [u8; 4] = match rng.usize(5) {
                0 => [0x00, 0x00, 0x00, 0x00],
                1 => [0xFF, 0xFF, 0xFF, 0xFF],
                2 => [0x7F, 0xFF, 0xFF, 0xFF],
                3 => [0x80, 0x00, 0x00, 0x00],
                _ => [0xFF, 0xC0, 0x00, 0x0B],
            };
            buf[idx..idx + 4].copy_from_slice(&pat);
        }
        4 => {
            // Inject JPEG marker pair or zlib/PK bytes.
            let pair = match rng.usize(5) {
                0 => [0xFF, 0xD9],
                1 => [0xFF, 0xDA],
                2 => [0xFF, 0xD0],
                3 => [0x78, 0x9C],
                _ => [0xFF, 0xFF],
            };
            let idx = if buf.is_empty() { 0 } else { rng.usize(buf.len()) };
            buf.splice(idx..idx, pair);
        }
        5 if buf.len() >= 2 => {
            let a = rng.usize(buf.len());
            let b = rng.usize(buf.len());
            buf.swap(a, b);
        }
        6 if !buf.is_empty() => {
            let start = rng.usize(buf.len());
            let len = 1 + rng.usize((buf.len() - start).min(16));
            let chunk = buf[start..start + len].to_vec();
            let dst = rng.usize(buf.len());
            buf.splice(dst..dst, chunk);
        }
        7 if !buf.is_empty() => {
            let start = rng.usize(buf.len());
            let len = 1 + rng.usize((buf.len() - start).min(8));
            buf.drain(start..start + len);
        }
        _ => {}
    }
}

#[test]
fn demo_showcase_conformance_and_jpeg_dct_hint_helper() {
    let demo = fs::read(demo_showcase_path()).expect("read samples/demo_showcase.pzm");

    let atlas = extract_demo_entry(&demo, "atlas_panels.pdf");
    let pdf = peel_pdf_verified(&atlas).expect("demo atlas_panels.pdf must peel");
    assert_eq!(pdf.segments.len(), 4);
    assert_eq!(reconstruct_pdf(atlas.len(), &pdf), atlas);

    let jpg_base = extract_demo_entry(&demo, "tiles_baseline_sof0.jpg");
    let peeled_base = peel_jpeg_v2_verified(&jpg_base).expect("demo SOF0 JPEG must peel");
    assert!(!peeled_base.is_progressive);
    let base_hints: Vec<JpegDctHint> = peeled_base.dct_hints();
    assert_eq!(base_hints.len(), peeled_base.components.len());
    for (comp, hint) in peeled_base.components.iter().zip(base_hints.iter()) {
        assert_eq!(comp.dct_hint(), *hint);
        assert_eq!(comp.expected_byte_len(), Some(comp.grid_le.len()));
    }
    let refs: Vec<&[u8]> = peeled_base.components.iter().map(|c| c.grid_le.as_slice()).collect();
    assert_eq!(
        replay_jpeg_v2_multiscan(&refs, &peeled_base.recipe, jpg_base.len()).unwrap(),
        jpg_base
    );

    let jpg_prog = extract_demo_entry(&demo, "tiles_progressive_sof2.jpg");
    let peeled_prog = peel_jpeg_v2_verified(&jpg_prog).expect("demo SOF2 JPEG must peel");
    assert!(peeled_prog.is_progressive);
    assert_eq!(peeled_prog.dct_hints(), base_hints);
    let prefs: Vec<&[u8]> = peeled_prog.components.iter().map(|c| c.grid_le.as_slice()).collect();
    assert_eq!(prefs, refs, "SOF0/SOF2 pair shares every coefficient");
    assert_eq!(
        replay_jpeg_v2_multiscan(&prefs, &peeled_prog.recipe, jpg_prog.len()).unwrap(),
        jpg_prog
    );

    // Also confirm synthetic PNG, ZIP, TAR, GZIP peel bit-identically.
    let png = make_synthetic_png();
    assert_eq!(reconstruct_png(png.len(), &peel_png_verified(&png).unwrap()), png);
    let zip = make_synthetic_zip();
    assert_eq!(reconstruct_zip(zip.len(), &peel_zip_verified(&zip).unwrap()), zip);
    let tar = make_synthetic_tar();
    assert_eq!(reconstruct_tar(tar.len(), &peel_tar_verified(&tar).unwrap()), tar);
    let gz = gzip_stored(b"hello gzip prism peel", 0x1F, b"sample.bin");
    let pgz = peel_gzip_verified(&gz).unwrap();
    assert_eq!(replay_deflate_decode(&pgz.plaintext, &pgz.recipe, gz.len()).unwrap(), gz);
}

#[test]
fn targeted_hardening_regressions() {
    // 1. ZIP with total_entries = 65534 and cd_size = 0 must reject without allocating ~2.6 MiB.
    let mut zip_bomb_cd = make_synthetic_zip();
    let eocd = zip_bomb_cd.len() - 22;
    zip_bomb_cd[eocd + 10..eocd + 12].copy_from_slice(&65534u16.to_le_bytes());
    zip_bomb_cd[eocd + 12..eocd + 16].copy_from_slice(&0u32.to_le_bytes());
    assert!(peel_zip_verified(&zip_bomb_cd).is_none());

    // 2. PNG with stride_bytes > u32::MAX (width = 2^30, RGBA) and IHDR dimension bomb.
    let tiny_zl = zlib_stored(&[0, 1, 2, 3, 4]);
    let huge_stride_png = make_png(1 << 30, 1, 6, &[&tiny_zl]);
    assert!(peel_png_verified(&huge_stride_png).is_none());
    let huge_dim_png = make_png(u32::MAX, u32::MAX, 6, &[&tiny_zl]);
    assert!(peel_png_verified(&huge_dim_png).is_none());

    // 3. JPEG SOF0 dimension bomb rejected in O(1) for both v2 and legacy peelers.
    let bomb_jpg = make_synthetic_jpeg(65535, 65535);
    assert!(peel_jpeg_v2_verified(&bomb_jpg).is_none());
    assert!(peel_jpeg_verified(&bomb_jpg).is_none());

    // 4. Multi-component progressive-like SOF2 dimension bomb rejected without 256 MiB alloc.
    let mut sof2_bomb = vec![0xFF, 0xD8];
    let mut sof2 = vec![8];
    sof2.extend_from_slice(&5120u16.to_be_bytes());
    sof2.extend_from_slice(&5120u16.to_be_bytes());
    sof2.push(4);
    for cid in 1..=4u8 {
        sof2.extend_from_slice(&[cid, 0x11, 0]);
    }
    sof2_bomb.extend_from_slice(&jpeg_segment(0xC2, &sof2));
    let mut dht_dc = vec![0x00, 0, 1];
    dht_dc.resize(17, 0);
    dht_dc.push(0x00);
    sof2_bomb.extend_from_slice(&jpeg_segment(0xC4, &dht_dc));
    sof2_bomb.extend_from_slice(&jpeg_segment(0xDA, &[1, 1, 0x00, 0, 0, 0]));
    sof2_bomb.push(0x00);
    sof2_bomb.extend_from_slice(&[0xFF, 0xD9]);
    assert!(peel_jpeg_v2_verified(&sof2_bomb).is_none());

    // 5. Oversubscribed dynamic Huffman DEFLATE block rejected cleanly (bl_count[1] = 3).
    // Header: BFINAL=1, BTYPE=10 (dynamic), HLIT=0 (257), HDIST=0 (1), HCLEN=0 (4).
    // Then CL lengths for [16,17,18,0] = [1,1,1,0] -> oversubscribed code-length tree.
    let oversub = [0b0000_0101u8, 0b0000_0000, 0b0010_0100, 0b0000_1001, 0b0000_0000];
    assert!(peel_raw_deflate_verified(&oversub).is_none());

    // 6. TAR with GNU base-256 checksum overflowing u32 must fail cleanly.
    let mut bad_tar = make_synthetic_tar();
    bad_tar[148] = 0x80;
    bad_tar[149..156].copy_from_slice(&[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    assert!(peel_tar_verified(&bad_tar).is_none());
}

#[test]
fn adversarial_mutation_fuzz_24000_containers() {
    let demo = fs::read(demo_showcase_path()).expect("read samples/demo_showcase.pzm");
    let demo_pdf = extract_demo_entry(&demo, "atlas_panels.pdf");
    let demo_sof0 = extract_demo_entry(&demo, "tiles_baseline_sof0.jpg");
    let demo_sof2 = extract_demo_entry(&demo, "tiles_progressive_sof2.jpg");

    let syn_pdf = make_synthetic_pdf();
    let syn_zip = make_synthetic_zip();
    let syn_tar = make_synthetic_tar();
    let syn_png = make_synthetic_png();
    let syn_gz = gzip_stored(b"gzip fuzz seed payload repeated repeated!", 0x1E, b"fuzz.bin");
    let syn_zl = zlib_stored(b"zlib fuzz seed payload repeated repeated!");
    let syn_raw = stored_deflate(b"raw deflate fuzz seed payload repeated!");
    let syn_jpg = make_synthetic_jpeg(8, 8);

    let mut rng = Rng::new(0xFA22_2026_BEEF_C0DE);
    let mut total = 0usize;
    let mut accepted = 0usize;
    let mut panics = 0usize;

    // 1. PDF: 4,000 mutations (minimal synthetic + four-stream demo PDF)
    let pdf_seeds = [syn_pdf.as_slice(), demo_pdf.as_slice()];
    for i in 0..4_000usize {
        let mut data = pdf_seeds[i % pdf_seeds.len()].to_vec();
        for _ in 0..1 + rng.usize(3) {
            mutate_container(&mut data, &mut rng);
        }
        total += 1;
        let res = catch_unwind(AssertUnwindSafe(|| peel_pdf_verified(&data)));
        match res {
            Ok(Some(p)) => {
                assert_eq!(reconstruct_pdf(data.len(), &p), data, "PDF silent-wrong roundtrip");
                accepted += 1;
            }
            Ok(None) => {}
            Err(_) => panics += 1,
        }
    }

    // 2. ZIP: 4,000 mutations
    for _ in 0..4_000usize {
        let mut data = syn_zip.clone();
        for _ in 0..1 + rng.usize(3) {
            mutate_container(&mut data, &mut rng);
        }
        total += 1;
        let res = catch_unwind(AssertUnwindSafe(|| peel_zip_verified(&data)));
        match res {
            Ok(Some(z)) => {
                assert_eq!(reconstruct_zip(data.len(), &z), data, "ZIP silent-wrong roundtrip");
                accepted += 1;
            }
            Ok(None) => {}
            Err(_) => panics += 1,
        }
    }

    // 3. TAR: 4,000 mutations
    for _ in 0..4_000usize {
        let mut data = syn_tar.clone();
        for _ in 0..1 + rng.usize(3) {
            mutate_container(&mut data, &mut rng);
        }
        total += 1;
        let res = catch_unwind(AssertUnwindSafe(|| peel_tar_verified(&data)));
        match res {
            Ok(Some(t)) => {
                assert_eq!(reconstruct_tar(data.len(), &t), data, "TAR silent-wrong roundtrip");
                accepted += 1;
            }
            Ok(None) => {}
            Err(_) => panics += 1,
        }
    }

    // 4. PNG: 4,000 mutations
    for _ in 0..4_000usize {
        let mut data = syn_png.clone();
        for _ in 0..1 + rng.usize(3) {
            mutate_container(&mut data, &mut rng);
        }
        total += 1;
        let res = catch_unwind(AssertUnwindSafe(|| peel_png_verified(&data)));
        match res {
            Ok(Some(p)) => {
                assert_eq!(reconstruct_png(data.len(), &p), data, "PNG silent-wrong roundtrip");
                accepted += 1;
            }
            Ok(None) => {}
            Err(_) => panics += 1,
        }
    }

    // 5. GZIP + ZLIB + raw DEFLATE: 4,000 mutations
    for i in 0..4_000usize {
        total += 1;
        match i % 3 {
            0 => {
                let mut data = syn_gz.clone();
                for _ in 0..1 + rng.usize(3) {
                    mutate_container(&mut data, &mut rng);
                }
                match catch_unwind(AssertUnwindSafe(|| peel_gzip_verified(&data))) {
                    Ok(Some(p)) => {
                        assert_eq!(
                            replay_deflate_decode(&p.plaintext, &p.recipe, data.len()).unwrap(),
                            data,
                            "GZIP silent-wrong roundtrip"
                        );
                        accepted += 1;
                    }
                    Ok(None) => {}
                    Err(_) => panics += 1,
                }
            }
            1 => {
                let mut data = syn_zl.clone();
                for _ in 0..1 + rng.usize(3) {
                    mutate_container(&mut data, &mut rng);
                }
                match catch_unwind(AssertUnwindSafe(|| peel_zlib_verified(&data))) {
                    Ok(Some(p)) => {
                        assert_eq!(
                            replay_deflate_decode(&p.plaintext, &p.recipe, data.len()).unwrap(),
                            data,
                            "ZLIB silent-wrong roundtrip"
                        );
                        accepted += 1;
                    }
                    Ok(None) => {}
                    Err(_) => panics += 1,
                }
            }
            _ => {
                let mut data = syn_raw.clone();
                for _ in 0..1 + rng.usize(3) {
                    mutate_container(&mut data, &mut rng);
                }
                match catch_unwind(AssertUnwindSafe(|| peel_raw_deflate_verified(&data))) {
                    Ok(Some(p)) => {
                        assert_eq!(
                            replay_deflate_decode(&p.plaintext, &p.recipe, data.len()).unwrap(),
                            data,
                            "raw DEFLATE silent-wrong roundtrip"
                        );
                        accepted += 1;
                    }
                    Ok(None) => {}
                    Err(_) => panics += 1,
                }
            }
        }
    }

    // 6. Single-block + demo JPEG SOF0 and SOF2 + legacy peeler: 4,000 mutations
    let jpg_seeds = [syn_jpg.as_slice(), demo_sof0.as_slice(), demo_sof2.as_slice()];
    for i in 0..4_000usize {
        let mut data = jpg_seeds[i % jpg_seeds.len()].to_vec();
        for _ in 0..1 + rng.usize(3) {
            mutate_container(&mut data, &mut rng);
        }
        total += 1;
        match catch_unwind(AssertUnwindSafe(|| peel_jpeg_v2_verified(&data))) {
            Ok(Some(p)) => {
                let refs: Vec<&[u8]> = p.components.iter().map(|c| c.grid_le.as_slice()).collect();
                assert_eq!(
                    replay_jpeg_v2_multiscan(&refs, &p.recipe, data.len()).unwrap(),
                    data,
                    "JPEG v2 silent-wrong roundtrip"
                );
                accepted += 1;
            }
            Ok(None) => {}
            Err(_) => panics += 1,
        }
        if i % 4 == 0 {
            match catch_unwind(AssertUnwindSafe(|| peel_jpeg_verified(&data))) {
                Ok(Some(p)) => {
                    let refs: [&[u8]; 10] = std::array::from_fn(|k| p.streams[k].as_slice());
                    assert_eq!(
                        replay_jpeg_10streams(&refs, &p.recipe, data.len()).unwrap(),
                        data,
                        "JPEG legacy silent-wrong roundtrip"
                    );
                }
                Ok(None) => {}
                Err(_) => panics += 1,
            }
        }
    }

    eprintln!(
        "prism-peel adversarial fuzz: {total} container mutations (+1000 legacy JPEG probes), accepted_bit_exact={accepted}, panics={panics}"
    );
    assert_eq!(total, 24_000);
    assert_eq!(panics, 0, "expected 0 panics across {total} adversarial mutations");
}
