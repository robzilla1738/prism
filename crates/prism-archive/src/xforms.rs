#![forbid(unsafe_code)]

//! Self-describing `PZX1` pre-transform envelope for Phase 2B reversible transforms
//! feeding Prism's own `PZS\x07` / `DagRecipe` cluster encoders.
//!
//! Layout: `b"PZX1" (4B) || kind:u8 || orig_len:u32le || orig_crc32:u32le || inner_frame`
//! Byte 0 is `0x50` (`80 > MAX_DAG_NODES = 64`), so untouched v1 decoders reject cleanly.

use prism_isa::{crc32_ieee, IsaError};

use crate::limits::MAX_CLUSTER_UNCOMP_BYTES;

pub const PZX_MAGIC: [u8; 4] = *b"PZX1";
pub const PZX_HEADER_LEN: usize = 13;
/// Self-describing `CMX1` frame wrapping `prism-lzx::v7::cm_max` (byte 0 = `0x43 = 67 > 64`).
/// Layout: `b"CMX1" (4B) || orig_len:u32le || orig_crc32:u32le || cm_max_payload`
pub const CMX_MAGIC: [u8; 4] = *b"CMX1";
pub const CMX_HEADER_LEN: usize = 12;

pub const XFORM_CCST: u8 = 1;
pub const XFORM_CCST_VL: u8 = 2;
pub const XFORM_PAGE_CCST: u8 = 3;
pub const XFORM_C03_REPLAY: u8 = 4;
pub const XFORM_BCJ: u8 = 5;
pub const XFORM_PNG_RASTER_V2: u8 = 7;
pub const XFORM_A06_A12: u8 = 8;
pub const XFORM_CVNA_V3: u8 = 9;
pub const XFORM_WAV_FLAC: u8 = 10;
pub const XFORM_CVNA_TINY: u8 = 11;

/// Wrap `orig` in a self-describing `CMX1` frame using `prism-lzx::v7::cm_max`.
pub fn wrap_cmx(orig: &[u8], max_ram_mib: usize) -> Option<Vec<u8>> {
    let orig_len = u32::try_from(orig.len()).ok()?;
    let payload = prism_lzx::v7::cm_max::compress(orig, max_ram_mib)?;
    if CMX_HEADER_LEN + payload.len() >= orig.len() {
        return None;
    }
    let crc = crc32_ieee(orig);
    let mut out = Vec::with_capacity(CMX_HEADER_LEN + payload.len());
    out.extend_from_slice(&CMX_MAGIC);
    out.extend_from_slice(&orig_len.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&payload);
    Some(out)
}

/// Decode a `CMX1` cluster frame and verify `orig_len` + `CRC32`.
pub fn decode_cmx(frame: &[u8]) -> Result<Vec<u8>, IsaError> {
    if frame.len() < CMX_HEADER_LEN || frame[..4] != CMX_MAGIC {
        return Err(IsaError::CorruptStream("invalid CMX1 header"));
    }
    let orig_len = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
    let want_crc = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
    if orig_len as u64 > MAX_CLUSTER_UNCOMP_BYTES {
        return Err(IsaError::CorruptStream("CMX1 orig_len exceeds resource limit"));
    }
    let out = prism_lzx::v7::cm_max::decompress(&frame[CMX_HEADER_LEN..], orig_len)
        .map_err(|_| IsaError::CorruptStream("corrupted CMX1 payload"))?;
    if out.len() != orig_len || crc32_ieee(&out) != want_crc {
        return Err(IsaError::CorruptStream("CMX1 length or CRC32 mismatch"));
    }
    Ok(out)
}

pub fn describe_cmx() -> String {
    "CmMax".to_string()
}

/// Build a synthetic `P5`/`P6`/`BM` header around peeled PNG pixel planes and feed
/// `prism-lzx::v7::raster_v2` (lossless MED/Paeth/YCoCg/Golomb-Rice).
pub fn encode_png_raster_v2_payload(raw: &[u8], bpp: u8, stride: u32) -> Option<Vec<u8>> {
    let st = stride as usize;
    if st == 0 || raw.is_empty() || raw.len() % st != 0 || !matches!(bpp, 1 | 3 | 4) {
        return None;
    }
    if st % (bpp as usize) != 0 {
        return None;
    }
    let w = st / (bpp as usize);
    let h = raw.len() / st;
    if w == 0 || h == 0 || w > 65536 || h > 65536 {
        return None;
    }
    let mut wrapped = Vec::with_capacity(64 + raw.len());
    let hdr_len = match bpp {
        1 => {
            let hdr = format!("P5\n{w} {h}\n255\n");
            wrapped.extend_from_slice(hdr.as_bytes());
            hdr.len()
        }
        3 => {
            let hdr = format!("P6\n{w} {h}\n255\n");
            wrapped.extend_from_slice(hdr.as_bytes());
            hdr.len()
        }
        4 => {
            let file_sz = u32::try_from(54 + raw.len()).ok()?;
            wrapped.extend_from_slice(b"BM");
            wrapped.extend_from_slice(&file_sz.to_le_bytes());
            wrapped.extend_from_slice(&0u32.to_le_bytes());
            wrapped.extend_from_slice(&54u32.to_le_bytes());
            wrapped.extend_from_slice(&40u32.to_le_bytes());
            wrapped.extend_from_slice(&(w as i32).to_le_bytes());
            wrapped.extend_from_slice(&(-(h as i32)).to_le_bytes());
            wrapped.extend_from_slice(&1u16.to_le_bytes());
            wrapped.extend_from_slice(&32u16.to_le_bytes());
            wrapped.extend_from_slice(&0u32.to_le_bytes());
            wrapped.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            wrapped.extend_from_slice(&[0u8; 16]);
            54
        }
        _ => return None,
    };
    wrapped.extend_from_slice(raw);
    let comp = prism_lzx::v7::raster_v2::compress(&wrapped, 9)?;
    let mut out = Vec::with_capacity(1 + comp.len());
    out.push(hdr_len as u8);
    out.extend_from_slice(&comp);
    Some(out)
}

fn decode_png_raster_v2_payload(transformed: &[u8], orig_len: usize) -> Result<Vec<u8>, IsaError> {
    if transformed.len() < 2 {
        return Err(IsaError::UnexpectedEof);
    }
    let hdr_len = transformed[0] as usize;
    let total = orig_len.checked_add(hdr_len).ok_or(IsaError::CorruptStream("PngRasterV2 len overflow"))?;
    let full = prism_lzx::v7::raster_v2::decompress(&transformed[1..], total)
        .map_err(|_| IsaError::CorruptStream("PngRasterV2 decode failed"))?;
    if full.len() != total || hdr_len > full.len() {
        return Err(IsaError::CorruptStream("PngRasterV2 length mismatch"));
    }
    Ok(full[hdr_len..].to_vec())
}

/// Wrap `prism-lzx::v7::bcj::forward` output + metadata so `max_pack` can feed it into `BwtCm`.
pub fn encode_bcj_payload(raw: &[u8]) -> Option<Vec<u8>> {
    let mode = prism_lzx::v7::bcj::probe(raw)?;
    let (tx, meta) = prism_lzx::v7::bcj::forward(raw, mode)?;
    let mlen = u32::try_from(meta.len()).ok()?;
    let mut out = Vec::with_capacity(4 + meta.len() + tx.len());
    out.extend_from_slice(&mlen.to_le_bytes());
    out.extend_from_slice(&meta);
    out.extend_from_slice(&tx);
    Some(out)
}

fn decode_bcj_payload(transformed: &[u8], orig_len: usize) -> Result<Vec<u8>, IsaError> {
    if transformed.len() < 4 {
        return Err(IsaError::UnexpectedEof);
    }
    let mlen = u32::from_le_bytes([transformed[0], transformed[1], transformed[2], transformed[3]]) as usize;
    let body_off = 4usize.checked_add(mlen).ok_or(IsaError::UnexpectedEof)?;
    if body_off > transformed.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let meta = &transformed[4..body_off];
    let tx = &transformed[body_off..];
    prism_lzx::v7::bcj::inverse(tx, meta, orig_len)
        .map_err(|_| IsaError::CorruptStream("BCJ inverse decode failed"))
}

/// Wrap an already-encoded inner cluster frame (`PZS\x07` or `DagRecipe`).
pub fn wrap_pzx(kind: u8, orig: &[u8], inner_frame: &[u8]) -> Option<Vec<u8>> {
    let orig_len = u32::try_from(orig.len()).ok()?;
    let crc = crc32_ieee(orig);
    let mut out = Vec::with_capacity(PZX_HEADER_LEN + inner_frame.len());
    out.extend_from_slice(&PZX_MAGIC);
    out.push(kind);
    out.extend_from_slice(&orig_len.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(inner_frame);
    Some(out)
}

/// Decode a `PZX1` cluster frame by decoding its inner frame via `decode_inner`,
/// running the matching bit-exact inverse transform, and verifying `orig_len` + `CRC32`.
pub fn decode_pzx_with(
    frame: &[u8],
    decode_inner: impl FnOnce(&[u8]) -> Result<Vec<u8>, IsaError>,
) -> Result<Vec<u8>, IsaError> {
    if frame.len() < PZX_HEADER_LEN || frame[..4] != PZX_MAGIC {
        return Err(IsaError::CorruptStream("invalid PZX1 header"));
    }
    let kind = frame[4];
    let orig_len = u32::from_le_bytes([frame[5], frame[6], frame[7], frame[8]]) as usize;
    let want_crc = u32::from_le_bytes([frame[9], frame[10], frame[11], frame[12]]);
    if orig_len as u64 > MAX_CLUSTER_UNCOMP_BYTES {
        return Err(IsaError::CorruptStream("PZX1 orig_len exceeds resource limit"));
    }
    let restored = if kind == XFORM_C03_REPLAY {
        crate::c03_replay::decode_c03_frame_with(&frame[PZX_HEADER_LEN..], orig_len, decode_inner)?
    } else if kind == XFORM_PNG_RASTER_V2 {
        decode_png_raster_v2_payload(&frame[PZX_HEADER_LEN..], orig_len)?
    } else if kind == XFORM_A06_A12 {
        crate::a06_a12::decode_a06_a12_payload(&frame[PZX_HEADER_LEN..], orig_len)?
    } else if kind == XFORM_CVNA_V3 {
        crate::cvna_v3::decode_cvna_v3_payload(&frame[PZX_HEADER_LEN..], orig_len)?
    } else if kind == XFORM_WAV_FLAC {
        crate::wav_flac::decode_wav_flac_payload(&frame[PZX_HEADER_LEN..], orig_len)?
    } else if kind == XFORM_CVNA_TINY {
        crate::cvna_tiny::decode_cvna_tiny_payload(&frame[PZX_HEADER_LEN..], orig_len)?
    } else {
        let transformed = decode_inner(&frame[PZX_HEADER_LEN..])?;
        match kind {
            XFORM_CCST => crate::ccst::decode_ccst(&transformed, orig_len)?,
            XFORM_CCST_VL => crate::ccst_vl::decode_ccst_vl(&transformed, orig_len)?,
            XFORM_PAGE_CCST => crate::page_ccst::decode_page_ccst(&transformed, orig_len)?,
            XFORM_BCJ => decode_bcj_payload(&transformed, orig_len)?,
            _ => return Err(IsaError::CorruptStream("unknown PZX1 transform kind")),
        }
    };
    if restored.len() != orig_len || crc32_ieee(&restored) != want_crc {
        return Err(IsaError::CorruptStream("PZX1 inverse length or CRC32 mismatch"));
    }
    Ok(restored)
}

pub fn describe_pzx(frame: &[u8]) -> String {
    if frame.len() < PZX_HEADER_LEN || frame[..4] != PZX_MAGIC {
        return "PZX1".to_string();
    }
    let name = match frame[4] {
        XFORM_CCST => "CCST+d1",
        XFORM_CCST_VL => "CCST-VL",
        XFORM_PAGE_CCST => "PageCCST",
        XFORM_C03_REPLAY => "C03Replay",
        XFORM_BCJ => "BCJ",
        XFORM_PNG_RASTER_V2 => return "PZX1(RasterV2)".to_string(),
        XFORM_A06_A12 => return "PZX1(A06+A12)".to_string(),
        XFORM_CVNA_V3 => return "PZX1(CVNAv3)".to_string(),
        XFORM_WAV_FLAC => return "PZX1(FlacLpc6)".to_string(),
        XFORM_CVNA_TINY => return "PZX1(CVN3)".to_string(),
        _ => "Unknown",
    };
    let inner = if frame[4] == XFORM_C03_REPLAY && frame.len() >= PZX_HEADER_LEN + 4 {
        let rc_len = u32::from_le_bytes([
            frame[PZX_HEADER_LEN],
            frame[PZX_HEADER_LEN + 1],
            frame[PZX_HEADER_LEN + 2],
            frame[PZX_HEADER_LEN + 3],
        ]) as usize;
        let off = PZX_HEADER_LEN.saturating_add(4).saturating_add(rc_len);
        if off < frame.len() { &frame[off..] } else { &[] }
    } else {
        &frame[PZX_HEADER_LEN..]
    };
    if inner.starts_with(&CMX_MAGIC) {
        return format!("PZX1({name})+CmMax");
    }
    if inner.starts_with(&prism_lzx::v7::MAGIC) {
        if let Ok(hdr) = prism_lzx::v7::frame::parse_header(inner) {
            let mut p = hdr.body_offset;
            if let Ok(bhdr) = prism_lzx::v7::frame::read_varint(inner, &mut p) {
                if let Ok(tid) = prism_lzx::v7::TransformId::from_u8((bhdr & 0x0F) as u8) {
                    return format!("PZX1({name})+PzsV7({tid:?})");
                }
            }
        }
        return format!("PZX1({name})+PzsV7");
    }
    format!("PZX1({name})")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_sqlite_varint(out: &mut Vec<u8>, mut v: u64) {
        // Minimal 1- or 2-byte big-endian SQLite varint encoder for synthetic unit tests.
        if v < 0x80 {
            out.push(v as u8);
        } else {
            let lo = (v & 0x7F) as u8;
            v >>= 7;
            out.push(0x80 | (v as u8));
            out.push(lo);
        }
    }

    fn make_synthetic_sqlite(n_rows: usize) -> Vec<u8> {
        let page_size = 4096usize;
        let mut db = vec![0u8; page_size * 2];
        db[..16].copy_from_slice(b"SQLite format 3\0");
        db[16..18].copy_from_slice(&(page_size as u16).to_be_bytes());
        // Page 1 (index 1): table B-tree leaf page (0x0D) with 3-column records.
        let p_off = page_size;
        db[p_off] = 0x0D;
        let mut cell_end = page_size;
        let mut ptrs = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let col0 = format!("cat_{}", i % 5);
            let col1 = format!("group_{}", (i % 5) * 10 + (i % 3));
            let col2 = ((i as u32) * 37).to_be_bytes();
            let mut rec_hdr = Vec::new();
            put_sqlite_varint(&mut rec_hdr, (col0.len() * 2 + 13) as u64);
            put_sqlite_varint(&mut rec_hdr, (col1.len() * 2 + 13) as u64);
            put_sqlite_varint(&mut rec_hdr, 4); // 4-byte int
            let hdr_total = rec_hdr.len() + 1;
            let payload_len = hdr_total + col0.len() + col1.len() + col2.len();
            let mut cell = Vec::new();
            put_sqlite_varint(&mut cell, payload_len as u64);
            put_sqlite_varint(&mut cell, (i + 1) as u64);
            cell.push(hdr_total as u8);
            cell.extend_from_slice(&rec_hdr);
            cell.extend_from_slice(col0.as_bytes());
            cell.extend_from_slice(col1.as_bytes());
            cell.extend_from_slice(&col2);
            cell_end -= cell.len();
            db[p_off + cell_end..p_off + cell_end + cell.len()].copy_from_slice(&cell);
            ptrs.push(cell_end as u16);
        }
        db[p_off + 3..p_off + 5].copy_from_slice(&(n_rows as u16).to_be_bytes());
        db[p_off + 5..p_off + 7].copy_from_slice(&(cell_end as u16).to_be_bytes());
        for (i, ptr) in ptrs.into_iter().enumerate() {
            db[p_off + 8 + i * 2..p_off + 10 + i * 2].copy_from_slice(&ptr.to_be_bytes());
        }
        db
    }

    #[test]
    fn page_ccst_roundtrips_and_rejects_bad_payload() {
        let db = make_synthetic_sqlite(48);
        let xform = crate::page_ccst::try_encode_page_ccst(&db).expect("synthetic sqlite encodes");
        let back = crate::page_ccst::decode_page_ccst(&xform, db.len()).expect("decodes cleanly");
        assert_eq!(back, db);
        let inner = prism_lzx::v7::compress(&xform, 3);
        let frame = wrap_pzx(XFORM_PAGE_CCST, &db, &inner).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&frame).unwrap(), db);
        let mut flipped = frame.clone();
        flipped[10] ^= 0xFF; // corrupt CRC32
        assert!(crate::decode_cluster_frame_any(&flipped).is_err());
        assert!(crate::page_ccst::decode_page_ccst(&xform[..xform.len() - 3], db.len()).is_err());
    }

    #[test]
    fn ccst_and_ccst_vl_roundtrip_and_bounds() {
        let mut bin = Vec::new();
        for i in 0u32..512 {
            bin.push((i % 5) as u8);
            bin.push(((i / 5) % 9) as u8);
            bin.extend_from_slice(&(i.wrapping_mul(17)).to_le_bytes());
        }
        bin.extend_from_slice(&[0xAA, 0xBB, 0xCC]); // tail
        let cands = crate::ccst::try_encode_ccst_candidates(&bin);
        assert_eq!(cands.len(), 2);
        for c in &cands {
            assert_eq!(crate::ccst::decode_ccst(c, bin.len()).unwrap(), bin);
        }
        assert!(crate::ccst::decode_ccst(&cands[0][..10], bin.len()).is_err());

        let mut csv = String::from("a,b,c\n");
        for i in 0..160 {
            csv.push_str(&format!("{},\"x,y\",{}\n", i % 4, i * 3));
        }
        let xcsv = crate::ccst_vl::try_encode_ccst_vl(csv.as_bytes()).expect("csv encodes");
        assert_eq!(crate::ccst_vl::decode_ccst_vl(&xcsv, csv.len()).unwrap(), csv.as_bytes());
        assert!(crate::ccst_vl::decode_ccst_vl(&xcsv[..xcsv.len() - 1], csv.len()).is_err());
    }

    #[test]
    fn c03_replay_roundtrips_and_rejects_bad_crc() {
        let mut recipes = Vec::new();
        let mut parsed = Vec::new();
        let mut concat = Vec::new();
        for k in 0..3u64 {
            let mut plain = Vec::with_capacity(32768);
            let mut s = 0x1234_5678_9ABC_DEF0u64 ^ k.wrapping_mul(0x9E37);
            let words = [
                &b"function"[..], b"return", b"struct", b"module", b"import", b"const", b"value",
                b"result", b"header", b"buffer", b"stream", b"decode", b"encode", b"packet",
            ];
            while plain.len() < 32768 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let w = words[((s >> 52) as usize) % words.len()];
                plain.extend_from_slice(w);
                plain.push(if ((s >> 48) & 7) == 0 { b'\n' } else { b' ' });
            }
            plain.truncate(32768);
            let tmp = std::env::temp_dir().join(format!("prism_c03_t_{}_{k}.bin", std::process::id()));
            std::fs::write(&tmp, &plain).unwrap();
            let gz = std::process::Command::new("gzip")
                .args(["-6", "-n", "-c", tmp.to_str().unwrap()])
                .output()
                .unwrap()
                .stdout;
            let _ = std::fs::remove_file(&tmp);
            let peeled = prism_peel::peel_gzip_verified(&gz).expect("peel gzip");
            let tok = crate::c03_replay::split_recipe_with_plaintext(&peeled.recipe, &peeled.plaintext)
                .expect("split gzip recipe");
            concat.extend_from_slice(&peeled.recipe);
            recipes.push(peeled.recipe);
            parsed.push(tok);
        }
        let refs: Vec<&crate::c03_replay::C03RecipeTokens> = parsed.iter().collect();
        fn enc(b: &[u8]) -> Vec<u8> {
            prism_lzx::v7::compress(b, 3)
        }
        let frame = crate::c03_replay::encode_c03_parsed(&concat, &refs, enc).expect("c03 frame");
        assert_eq!(crate::decode_cluster_frame_any(&frame).unwrap(), concat);
        assert!(describe_pzx(&frame).starts_with("PZX1(C03Replay)+PzsV7("));
        let mut flipped = frame.clone();
        flipped[11] ^= 0x01;
        assert!(crate::decode_cluster_frame_any(&flipped).is_err());
    }

    #[test]
    fn bcj_pzx_roundtrips_synthetic_elf_x86() {
        let mut bin = vec![0x90u8; 32768];
        bin[..4].copy_from_slice(b"\x7fELF");
        bin[5] = 1;
        bin[18..20].copy_from_slice(&62u16.to_le_bytes()); // x86_64
        for i in (1024..30000).step_by(32) {
            let target: i32 = 20000;
            let rel = target - (i as i32 + 5);
            bin[i] = 0xE8;
            bin[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
        }
        let xbuf = encode_bcj_payload(&bin).expect("bcj payload");
        let inner = prism_lzx::v7::compress(&xbuf, 3);
        let frame = wrap_pzx(XFORM_BCJ, &bin, &inner).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&frame).unwrap(), bin);
        assert!(describe_pzx(&frame).starts_with("PZX1(BCJ)+PzsV7("));
    }

    #[test]
    fn cmx1_and_png_raster_v2_roundtrip_and_reject_corrupt() {
        let txt = b"{\"id\":1,\"name\":\"alpha\",\"role\":\"eng\",\"ok\":true}\n".repeat(120);
        let cmx = wrap_cmx(&txt, 32).expect("cmx shrinks");
        assert_eq!(crate::decode_cluster_frame_any(&cmx).unwrap(), txt);
        let mut bad = cmx.clone();
        bad[10] ^= 0xFF;
        assert!(crate::decode_cluster_frame_any(&bad).is_err());
        assert!(prism_vm::execute_cluster_frame(&cmx).is_err());

        // Synthetic 64x64 3-bpp gradient image (PNG RasterV2 path).
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for y in 0..64u8 {
            for x in 0..64u8 {
                rgb.push(x.wrapping_mul(3));
                rgb.push(y.wrapping_mul(3));
                rgb.push(x.wrapping_add(y).wrapping_mul(2));
            }
        }
        let rv2 = encode_png_raster_v2_payload(&rgb, 3, 64 * 3).expect("rv2 encodes");
        let pzx = wrap_pzx(XFORM_PNG_RASTER_V2, &rgb, &rv2).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&pzx).unwrap(), rgb);
        assert_eq!(describe_pzx(&pzx), "PZX1(RasterV2)");
    }

    #[test]
    fn phase3c2_a06_cvna_wav_roundtrip_and_reject_corrupt() {
        // 1. A06+A12 structured 8-byte float-like records
        let mut sci = Vec::with_capacity(8192);
        for i in 0u32..1024 {
            let v = 100.0f64 + (i as f64) * 0.125;
            sci.extend_from_slice(&v.to_le_bytes());
        }
        let a06 = crate::a06_a12::encode_a06_a12_payload(&sci).expect("a06 encodes");
        let pzx_a06 = wrap_pzx(XFORM_A06_A12, &sci, &a06).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&pzx_a06).unwrap(), sci);
        assert_eq!(describe_pzx(&pzx_a06), "PZX1(A06+A12)");
        for cut in [0usize, 1, 4, 8, a06.len() / 2, a06.len() - 1] {
            let _ = crate::a06_a12::decode_a06_a12_payload(&a06[..cut], sci.len());
        }
        assert!(crate::a06_a12::decode_a06_a12_payload(&a06, sci.len() + 1).is_err());

        // 2. CVNA v3-fast tabular CSV
        let mut csv = String::from("id,region,price,qty,total\n");
        let regions = ["north", "south", "east", "west"];
        for i in 0..400u32 {
            let price = 10 + (i % 50);
            let qty = 1 + (i % 7);
            csv.push_str(&format!("{},{},{},{},{}\n", i, regions[(i as usize) & 3], price, qty, price * qty));
        }
        let cvn = crate::cvna_v3::encode_cvna_v3_payload(csv.as_bytes()).expect("cvna encodes");
        let pzx_cvn = wrap_pzx(XFORM_CVNA_V3, csv.as_bytes(), &cvn).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&pzx_cvn).unwrap(), csv.as_bytes());
        assert_eq!(describe_pzx(&pzx_cvn), "PZX1(CVNAv3)");
        for cut in [0usize, 1, 4, 12, cvn.len() / 2, cvn.len() - 1] {
            let _ = crate::cvna_v3::decode_cvna_v3_payload(&cvn[..cut], csv.len());
        }
        assert!(crate::cvna_v3::decode_cvna_v3_payload(&cvn, csv.len() + 1).is_err());

        // 3. FLAC+LPC6 16-bit mono PCM WAV
        let n_samples = 2048u32;
        let data_len = n_samples * 2;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&(44100u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..n_samples {
            let s = ((i as f64 * 0.08).sin() * 12000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let flc = crate::wav_flac::encode_wav_flac_payload(&wav).expect("flc4 encodes");
        let pzx_flc = wrap_pzx(XFORM_WAV_FLAC, &wav, &flc).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&pzx_flc).unwrap(), wav);
        assert_eq!(describe_pzx(&pzx_flc), "PZX1(FlacLpc6)");
        for cut in [0usize, 1, 4, 16, flc.len() / 2, flc.len() - 1] {
            let _ = crate::wav_flac::decode_wav_flac_payload(&flc[..cut], wav.len());
        }
        assert!(crate::wav_flac::decode_wav_flac_payload(&flc, wav.len() + 1).is_err());

        // 4. CVN3 compact bilinear CSV (zero row sorting)
        let mut bcsv = String::from("a,b,c,d\n");
        for i in 0..300u32 {
            let a = 10 + (i % 40);
            let b = 20 + (i % 30);
            let c = 30 + (i % 25);
            let d = (a * (b + c)) / 2;
            bcsv.push_str(&format!("{a},{b},{c},{d}\n"));
        }
        let cvt = crate::cvna_tiny::encode_cvna_tiny_payload(bcsv.as_bytes()).expect("cvn3 encodes");
        let pzx_cvt = wrap_pzx(XFORM_CVNA_TINY, bcsv.as_bytes(), &cvt).unwrap();
        assert_eq!(crate::decode_cluster_frame_any(&pzx_cvt).unwrap(), bcsv.as_bytes());
        assert_eq!(describe_pzx(&pzx_cvt), "PZX1(CVN3)");
        for cut in [0usize, 1, 4, 12, cvt.len() / 2, cvt.len() - 1] {
            let _ = crate::cvna_tiny::decode_cvna_tiny_payload(&cvt[..cut], bcsv.len());
        }
        assert!(crate::cvna_tiny::decode_cvna_tiny_payload(&cvt, bcsv.len() + 1).is_err());
    }
}
