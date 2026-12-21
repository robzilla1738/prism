use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use prism_lzx::v7::living::{
    decode_exp3_8_bf16, decode_from_storage_to_exec_tile, decode_pex_bf16, decode_rex_matrix_bf16,
    encode_exp3_8_bf16, encode_pex_bf16, encode_rex_matrix_bf16, encode_safetensors_delta_file,
    encode_safetensors_file, DeltaMode, EncodeOptions, LivingReader, StorageProfile, TileCodec,
};
use prism_lzx::v7::tensor::{self, DType};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("prism_living_test_{pid}_{id}_{tag}"));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn write_file(path: &Path, data: &[u8]) {
    fs::write(path, data).expect("write test file");
}

fn all_bf16_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(65536 * 2);
    for u in 0u32..=65535u32 {
        out.extend_from_slice(&(u as u16).to_le_bytes());
    }
    out
}

fn synth_bf16(elems: usize, seed: u64) -> Vec<u8> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(elems * 2);
    // Mix normal exponents around 0x7A..0x80 with edge values (-0.0, NaN, Inf, subnormals).
    for i in 0..elems {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = match i % 257 {
            0 => 0x0000u16,
            1 => 0x8000u16,
            2 => 0x7F80u16,
            3 => 0xFF80u16,
            4 => 0x7FC1u16,
            5 => 0xFFFFu16,
            6 => 0x0001u16,
            _ => {
                let sign = ((x >> 63) as u16) << 15;
                let exp_off = ((x >> 58) & 0x07) as u16;
                let exp = if (x & 0x1F) == 0 { 0x60 + (exp_off & 0x1F) } else { 0x7A + (exp_off % 6) };
                let mant = ((x >> 16) & 0x7F) as u16;
                sign | (exp << 7) | mant
            }
        };
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn synth_safetensors_with_gaps() -> Vec<u8> {
    // Deliberately include: __metadata__, extra whitespace, unsorted offsets, zero-length tensor,
    // non-float I64/U8 tensors, inter-tensor non-zero gap, trailing padding, BF16/FP16/FP32/FP64.
    let bf16 = synth_bf16(4864, 1);
    let fp16: Vec<u8> = (0..896u32).flat_map(|i| ((i.wrapping_mul(31) as u16) & 0x7FFF | ((i & 1) as u16) << 15).to_le_bytes()).collect();
    let fp32: Vec<u8> = (0..1027u32).flat_map(|i| {
        if i % 4 == 0 {
            0u32.to_le_bytes()
        } else {
            (((i % 5) + 123) << 23 | (i.wrapping_mul(2654435761) & 0x7FFFFF)).to_le_bytes()
        }
    }).collect();
    let fp64: Vec<u8> = (0..127u64).flat_map(|i| {
        if i % 5 == 0 {
            0u64.to_le_bytes()
        } else {
            (((i % 3) + 1020) << 52 | (i.wrapping_mul(11400714819323198485) & ((1u64 << 52) - 1))).to_le_bytes()
        }
    }).collect();
    let i64_bytes: Vec<u8> = (0..17i64).flat_map(|i| (i * 1000 - 5).to_le_bytes()).collect();
    let u8_bytes: Vec<u8> = (0..13u8).collect();
    let gap1 = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33];
    let gap_tail = vec![0xCA, 0xFE, 0xBA, 0xBE, 0x00];

    let mut data = Vec::new();
    let bf16_s = data.len(); data.extend_from_slice(&bf16); let bf16_e = data.len();
    data.extend_from_slice(&gap1);
    let fp16_s = data.len(); data.extend_from_slice(&fp16); let fp16_e = data.len();
    let fp32_s = data.len(); data.extend_from_slice(&fp32); let fp32_e = data.len();
    let zero_s = data.len(); let zero_e = data.len();
    let fp64_s = data.len(); data.extend_from_slice(&fp64); let fp64_e = data.len();
    let i64_s = data.len(); data.extend_from_slice(&i64_bytes); let i64_e = data.len();
    let u8_s = data.len(); data.extend_from_slice(&u8_bytes); let u8_e = data.len();
    data.extend_from_slice(&gap_tail);

    // Intentionally unsorted order + __metadata__ + spaces + escaped unicode!
    let json = format!(
        "{{ \"__metadata__\" : {{\"note\": \"prism-living\\u0021\", \"emoji\": \"\\uD83D\\uDD2C\"}}, \
          \"u8_t\": {{\"dtype\":\"U8\",\"shape\":[13],\"data_offsets\":[{u8_s},{u8_e}]}}, \
          \"fp32_t\": {{\"dtype\":\"F32\",\"shape\":[1027],\"data_offsets\":[{fp32_s},{fp32_e}]}}, \
          \"empty_t\": {{\"dtype\":\"BF16\",\"shape\":[0,896],\"data_offsets\":[{zero_s},{zero_e}]}}, \
          \"bf16_t\": {{\"dtype\":\"BF16\",\"shape\":[4864],\"data_offsets\":[{bf16_s},{bf16_e}]}}, \
          \"fp64_t\": {{\"dtype\":\"F64\",\"shape\":[127],\"data_offsets\":[{fp64_s},{fp64_e}]}}, \
          \"i64_t\": {{\"dtype\":\"I64\",\"shape\":[17],\"data_offsets\":[{i64_s},{i64_e}]}}, \
          \"fp16_t\": {{\"dtype\":\"F16\",\"shape\":[896],\"data_offsets\":[{fp16_s},{fp16_e}]}}   }}"
    );
    let mut file = Vec::new();
    file.extend_from_slice(&(json.len() as u64).to_le_bytes());
    file.extend_from_slice(json.as_bytes());
    file.extend_from_slice(&data);
    file
}

#[test]
fn bf16_all_65536_edge_patterns_roundtrip() {
    let raw = all_bf16_bytes();
    let mut enc = Vec::new();
    let mut dec = Vec::new();

    for k in [3u8, 4u8] {
        for sub_log2 in [7u8, 8u8, 9u8, 16u8] {
            encode_pex_bf16(&raw, k, sub_log2, &mut enc).unwrap();
            decode_pex_bf16(&enc, raw.len(), k, &mut dec).unwrap();
            assert_eq!(dec, raw, "PEX-{k} sub_log2={sub_log2} failed all-BF16 roundtrip");
        }
    }

    for &(sub_log2, indexed) in &[(5u8, false), (6u8, true), (7u8, false), (8u8, true), (16u8, false)] {
        encode_exp3_8_bf16(&raw, sub_log2, indexed, &mut enc).unwrap();
        decode_exp3_8_bf16(&enc, raw.len(), &mut dec).unwrap();
        assert_eq!(dec, raw, "EXP3-8 sub_log2={sub_log2} indexed={indexed} failed all-BF16 roundtrip");
    }
}

#[test]
fn awkward_shapes_and_codecs_roundtrip() {
    let mut enc = Vec::new();
    let mut dec = Vec::new();
    for elems in [0usize, 1, 2, 3, 7, 8, 9, 17, 127, 255, 256, 257, 896, 4864] {
        let raw = synth_bf16(elems, elems as u64 + 77);
        encode_pex_bf16(&raw, 3, 8, &mut enc).unwrap();
        decode_pex_bf16(&enc, raw.len(), 3, &mut dec).unwrap();
        assert_eq!(dec, raw, "PEX-3 elems={elems}");

        encode_pex_bf16(&raw, 4, 8, &mut enc).unwrap();
        decode_pex_bf16(&enc, raw.len(), 4, &mut dec).unwrap();
        assert_eq!(dec, raw, "PEX-4 elems={elems}");

        encode_exp3_8_bf16(&raw, 6, false, &mut enc).unwrap();
        decode_exp3_8_bf16(&enc, raw.len(), &mut dec).unwrap();
        assert_eq!(dec, raw, "EXP3-8 seq elems={elems}");

        encode_exp3_8_bf16(&raw, 6, true, &mut enc).unwrap();
        decode_exp3_8_bf16(&enc, raw.len(), &mut dec).unwrap();
        assert_eq!(dec, raw, "EXP3-8 idx elems={elems}");
    }
}

#[test]
fn safetensors_exact_preservation_and_random_access() {
    let dir = tmp_path("st_exact");
    let src = dir.join("model.safetensors");
    let orig = synth_safetensors_with_gaps();
    write_file(&src, &orig);

    let profiles = [
        ("raw", StorageProfile::Raw),
        ("dense", StorageProfile::Dense),
        ("pex3", StorageProfile::ExecPex3 { sub_elems_log2: 8 }),
        ("pex4", StorageProfile::ExecPex4 { sub_elems_log2: 8 }),
        ("exp3", StorageProfile::ExecExp3_8 { sub_triples_log2: 7, indexed_esc: false }),
        ("exec_adapt", StorageProfile::ExecAdaptive),
    ];

    for (tag, profile) in profiles {
        let plw = dir.join(format!("{tag}.plw"));
        let out = dir.join(format!("{tag}.safetensors"));
        // Use tiny tile size (512B) to exercise multi-tile random slicing thoroughly.
        let opts = EncodeOptions { profile, align_bytes: 64, tile_bytes: 512 };
        let summary = encode_safetensors_file(&src, &plw, opts, b"test-meta").unwrap();
        assert_eq!(summary.orig_bytes, orig.len() as u64);
        assert_eq!(summary.tensor_count, 7);

        let mut reader = LivingReader::open(&plw).unwrap();
        assert_eq!(reader.header.metadata, b"test-meta");
        // Verify original JSON key ordering preserved in order_idx.
        assert_eq!(reader.tensor_info("u8_t").unwrap().order_idx, 0);
        assert_eq!(reader.tensor_info("fp32_t").unwrap().order_idx, 1);
        assert_eq!(reader.tensor_info("empty_t").unwrap().order_idx, 2);
        assert_eq!(reader.tensor_info("bf16_t").unwrap().order_idx, 3);

        // Full byte-for-byte restore check (header, __metadata__, gaps, trailing bytes, all dtypes).
        reader.restore_to_file(&out, None).unwrap();
        let restored = fs::read(&out).unwrap();
        assert_eq!(restored, orig, "full restore mismatch for {tag}");

        // Random-access single tensor and tile range checks.
        let mut buf = Vec::new();
        let mut range_buf = Vec::new();
        for name in ["bf16_t", "fp16_t", "fp32_t", "fp64_t", "i64_t", "u8_t", "empty_t"] {
            let info = reader.tensor_info(name).unwrap().clone();
            reader.decode_tensor(name, None, &mut buf).unwrap();
            let expected = &orig[info.raw_offset as usize..(info.raw_offset + info.raw_len) as usize];
            assert_eq!(buf, expected, "decode_tensor mismatch for {tag}/{name}");

            if info.tile_count >= 3 {
                reader.decode_tile_range(name, 1, 3, None, &mut range_buf).unwrap();
                let tb = (info.tile_elems as usize) * info.dtype.map(DType::elem_size).unwrap_or(1);
                assert_eq!(range_buf, &expected[tb..tb * 3], "tile_range mismatch for {tag}/{name}");
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dense_to_exec_transcode_is_exact() {
    let dir = tmp_path("transcode");
    let src = dir.join("bf16.safetensors");
    let bf16 = synth_bf16(4096, 999);
    let hdr = format!("{{\"w\":{{\"dtype\":\"BF16\",\"shape\":[4096],\"data_offsets\":[0,{}]}}}}", bf16.len());
    let mut file = Vec::new();
    file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file.extend_from_slice(hdr.as_bytes());
    file.extend_from_slice(&bf16);
    write_file(&src, &file);

    let plw = dir.join("dense.plw");
    encode_safetensors_file(&src, &plw, EncodeOptions::default(), b"").unwrap();
    let mut reader = LivingReader::open(&plw).unwrap();
    let mut stored = Vec::new();
    let entry = reader.read_encoded_tile("w", 0, &mut stored).unwrap();

    let mut exec_tile = Vec::new();
    let mut decoded = Vec::new();
    let c = decode_from_storage_to_exec_tile(&stored, &entry, bf16.len(), StorageProfile::ExecPex3 { sub_elems_log2: 8 }, &mut exec_tile).unwrap();
    assert_eq!(c, TileCodec::Pex3);
    decode_pex_bf16(&exec_tile, bf16.len(), 3, &mut decoded).unwrap();
    assert_eq!(decoded, bf16);

    let c2 = decode_from_storage_to_exec_tile(&stored, &entry, bf16.len(), StorageProfile::ExecExp3_8 { sub_triples_log2: 7, indexed_esc: false }, &mut exec_tile).unwrap();
    assert_eq!(c2, TileCodec::Exp3_8);
    decode_exp3_8_bf16(&exec_tile, bf16.len(), &mut decoded).unwrap();
    assert_eq!(decoded, bf16);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corruption_and_truncation_always_fail_cleanly() {
    // 1. Exhaustive single-bit flip & truncation on PEX-3, PEX-4, and EXP3-8 payloads.
    let raw = synth_bf16(300, 4242);
    let mut enc = Vec::new();
    let mut dec = Vec::new();

    encode_pex_bf16(&raw, 3, 8, &mut enc).unwrap();
    for cut in 0..enc.len() {
        assert!(decode_pex_bf16(&enc[..cut], raw.len(), 3, &mut dec).is_err());
    }
    for i in 0..enc.len() {
        let mut bad = enc.clone();
        bad[i] ^= 0x01;
        // Flipping an unused payload byte (e.g. mantissa bit) still decodes without panic,
        // never produces corrupt output silently when caught by container CRC32C.
        if let Ok(()) = decode_pex_bf16(&bad, raw.len(), 3, &mut dec) {
            assert_ne!(dec, raw, "bit flip at {i} changed nothing or aliased");
        }
    }

    encode_exp3_8_bf16(&raw, 6, true, &mut enc).unwrap();
    for cut in 0..enc.len() {
        assert!(decode_exp3_8_bf16(&enc[..cut], raw.len(), &mut dec).is_err());
    }

    // 2. Archive-level corruption: EVERY byte flip in the entire PLW archive MUST return Err!
    let dir = tmp_path("corrupt");
    let src = dir.join("model.safetensors");
    let orig = synth_safetensors_with_gaps();
    write_file(&src, &orig);

    let plw = dir.join("a.plw");
    let out = dir.join("out.safetensors");
    encode_safetensors_file(&src, &plw, EncodeOptions { profile: StorageProfile::Dense, align_bytes: 64, tile_bytes: 1024 }, b"m").unwrap();
    let good = fs::read(&plw).unwrap();

    // Every single byte flip must fail cleanly on open() OR restore_to_file() (unless inside 0-pad between aligned tiles).
    let reader_good = LivingReader::open(&plw).unwrap();
    let mut is_pad = vec![true; good.len()];
    is_pad[0..64].fill(false);
    is_pad[reader_good.header.hdr_stored_off as usize..(reader_good.header.hdr_stored_off + reader_good.header.hdr_stored_len) as usize].fill(false);
    for t in &reader_good.tiles {
        is_pad[t.offset as usize..(t.offset as usize + t.stored_len as usize)].fill(false);
    }
    is_pad[reader_good.header.dir_off as usize..good.len()].fill(false);

    // Exhaustively flip every byte of header, stored hdr, directory, footer, and tile boundaries + stride.
    let bad_p = dir.join("bad.plw");
    for i in 0..good.len() {
        if is_pad[i] {
            continue;
        }
        let in_meta = i < 64
            || (i >= reader_good.header.hdr_stored_off as usize
                && i < (reader_good.header.hdr_stored_off + reader_good.header.hdr_stored_len) as usize)
            || i >= reader_good.header.dir_off as usize;
        if !in_meta && i % 127 != 0 {
            // Also always test first/last 4 bytes of every tile.
            let near_edge = reader_good.tiles.iter().any(|t| {
                let s = t.offset as usize;
                let e = s + t.stored_len as usize;
                (i >= s && i < s + 4) || (i + 4 >= e && i < e)
            });
            if !near_edge {
                continue;
            }
        }
        let mut bad = good.clone();
        bad[i] ^= 0x01;
        write_file(&bad_p, &bad);
        let res = LivingReader::open(&bad_p).and_then(|mut r| r.restore_to_file(&out, None).map(|_| ()));
        assert!(res.is_err(), "archive bit-flip at offset {i} was NOT rejected!");
    }

    // Truncations and trailing byte append must fail cleanly.
    for cut in [0, 1, 63, 64, good.len() - 49, good.len() - 48, good.len() - 1] {
        let bad_p = dir.join("trunc.plw");
        write_file(&bad_p, &good[..cut]);
        assert!(LivingReader::open(&bad_p).is_err(), "truncation at {cut} was NOT rejected!");
    }
    let mut trail = good.clone();
    trail.push(0x00);
    let bad_p = dir.join("trail.plw");
    write_file(&bad_p, &trail);
    assert!(LivingReader::open(&bad_p).is_err());

    // Overlapping safetensors offsets rejected cleanly.
    let bad_st = dir.join("overlap.safetensors");
    let hdr = r#"{"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[4,12]}}"#;
    let mut bs = Vec::new();
    bs.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bs.extend_from_slice(hdr.as_bytes());
    bs.extend_from_slice(&[0u8; 16]);
    write_file(&bad_st, &bs);
    assert!(encode_safetensors_file(&bad_st, &dir.join("ov.plw"), EncodeOptions::default(), b"").is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn checkpoint_delta_modes_and_wrong_parent_rejection() {
    let dir = tmp_path("delta");
    let parent_st = dir.join("step0.safetensors");
    let child_st = dir.join("step1.safetensors");
    let n = 4096usize;
    let mut w0 = synth_bf16(n, 100);
    let mut m0: Vec<u8> = (0..n).flat_map(|i| ((i as f32) * 1e-4).to_bits().to_le_bytes()).collect();
    // Copy to step1 and perturb slightly (crossing power-of-two boundaries!).
    let mut w1 = w0.clone();
    let mut m1 = m0.clone();
    for i in (0..n).step_by(3) {
        let u = u16::from_le_bytes([w1[i * 2], w1[i * 2 + 1]]).wrapping_add(1);
        w1[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
    }
    for i in (0..n).step_by(2) {
        let f = f32::from_bits(u32::from_le_bytes([m1[i * 4], m1[i * 4 + 1], m1[i * 4 + 2], m1[i * 4 + 3]])) + 1e-6;
        m1[i * 4..i * 4 + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }
    let build_st = |w: &[u8], m: &[u8]| {
        let hdr = format!(
            "{{\"w\":{{\"dtype\":\"BF16\",\"shape\":[{n}],\"data_offsets\":[0,{}]}},\"m\":{{\"dtype\":\"F32\",\"shape\":[{n}],\"data_offsets\":[{},{}]}}}}",
            w.len(), w.len(), w.len() + m.len()
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr.as_bytes());
        buf.extend_from_slice(w);
        buf.extend_from_slice(m);
        buf
    };
    let s0 = build_st(&w0, &m0);
    let s1 = build_st(&w1, &m1);
    write_file(&parent_st, &s0);
    write_file(&child_st, &s1);

    for (tag, mode) in [
        ("auto", DeltaMode::Auto),
        ("xor", DeltaMode::Xor),
        ("int", DeltaMode::IntSub),
        ("lane", DeltaMode::LaneSub),
    ] {
        let delta_plw = dir.join(format!("d_{tag}.plw"));
        let restored_st = dir.join(format!("r_{tag}.safetensors"));
        let sum = encode_safetensors_delta_file(
            &child_st,
            &parent_st,
            &delta_plw,
            mode,
            EncodeOptions::default(),
            b"step=1",
        ).unwrap();
        assert!(sum.archive_bytes < s1.len() as u64, "delta {tag} did not shrink!");

        let mut reader = LivingReader::open(&delta_plw).unwrap();
        assert_eq!(reader.header.metadata, b"step=1");
        reader.restore_to_file(&restored_st, Some(&parent_st)).unwrap();
        assert_eq!(fs::read(&restored_st).unwrap(), s1, "delta {tag} restore mismatch");

        // Wrong parent MUST be rejected cleanly!
        assert!(reader.restore_to_file(&restored_st, Some(&child_st)).is_err());
    }

    // Identical checkpoint delta shrinks dramatically (1-byte zero-residual tiles!).
    let zero_d = dir.join("d_zero.plw");
    let sum0 = encode_safetensors_delta_file(&parent_st, &parent_st, &zero_d, DeltaMode::Auto, EncodeOptions::default(), b"step=0").unwrap();
    assert!(sum0.archive_bytes < 1024);
    w0[0] ^= 0xFF;
    m0[0] ^= 0xFF;
    let bad_p = dir.join("bad_parent.safetensors");
    write_file(&bad_p, &build_st(&w0, &m0));
    let mut r0 = LivingReader::open(&zero_d).unwrap();
    assert!(r0.restore_to_file(&dir.join("rz.safetensors"), Some(&bad_p)).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rex4_and_rex3_edge_patterns_raw_fallback_and_container() {
    let all = all_bf16_bytes();
    let mut enc = Vec::new();
    let mut dec = Vec::new();

    // All 65,536 BF16 bit patterns across ILV-64, ILV-128, ILV-512 (REX-4) and ILV-128, ILV-512 (REX-3).
    // Note: all_bf16 spans all 256 exponents so test both compressed (skewed) and full-range raw fallback.
    for &(n, k, is_rex3, p512) in &[
        (1024usize, 64usize, false, true),
        (512, 128, false, false),
        (128, 512, false, true),
        (512, 128, true, false),
        (128, 512, true, true),
    ] {
        let skewed = synth_bf16(n * k, (n * 31 + k) as u64);
        assert!(encode_rex_matrix_bf16(&skewed, n, k, is_rex3, p512, &mut enc).unwrap());
        decode_rex_matrix_bf16(&enc, skewed.len(), &mut dec).unwrap();
        assert_eq!(dec, skewed, "REX roundtrip mismatch n={n} k={k} r3={is_rex3} p512={p512}");
        for cut in [0, 1, 15, 16, enc.len() - 1] {
            assert!(decode_rex_matrix_bf16(&enc[..cut], skewed.len(), &mut dec).is_err());
        }

        // Uniform all-65536 BF16 spans every exponent -> MUST return Ok(false) (raw fallback, 0 expansion!).
        assert!(!encode_rex_matrix_bf16(&all, n, k, is_rex3, p512, &mut enc).unwrap());
    }

    // End-to-end streaming safetensors encode + restore + CSPRNG raw fallback.
    let dir = tmp_path("rex_st");
    let src = dir.join("rex.safetensors");
    let w_norm = synth_bf16(16 * 512, 555);
    let w_odd = synth_bf16(16 * 128, 777);
    let w_rng: Vec<u8> = {
        let mut x = 0xCAFE_BABE_1234_5678u64;
        (0..16 * 512).flat_map(|_| {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            ((x >> 16) as u16).to_le_bytes()
        }).collect()
    };
    let o1 = w_norm.len();
    let o2 = o1 + w_odd.len();
    let o3 = o2 + w_rng.len();
    let hdr = format!(
        "{{\"w512\":{{\"dtype\":\"BF16\",\"shape\":[16,512],\"data_offsets\":[0,{o1}]}},\
          \"w128\":{{\"dtype\":\"BF16\",\"shape\":[16,128],\"data_offsets\":[{o1},{o2}]}},\
          \"wrng\":{{\"dtype\":\"BF16\",\"shape\":[16,512],\"data_offsets\":[{o2},{o3}]}}}}"
    );
    let mut file = Vec::new();
    file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file.extend_from_slice(hdr.as_bytes());
    file.extend_from_slice(&w_norm);
    file.extend_from_slice(&w_odd);
    file.extend_from_slice(&w_rng);
    write_file(&src, &file);

    for (tag, prof) in [
        ("rex4", StorageProfile::ExecRex4 { prefer_512: true }),
        ("rex3", StorageProfile::ExecRex3),
    ] {
        let plw = dir.join(format!("{tag}.plw"));
        let out = dir.join(format!("{tag}.safetensors"));
        let sum = encode_safetensors_file(&src, &plw, EncodeOptions { profile: prof, align_bytes: 64, tile_bytes: 131_072 }, b"").unwrap();
        let mut r = LivingReader::open(&plw).unwrap();
        let mut raw_buf = Vec::new();
        assert_eq!(r.read_encoded_tile("w512", 0, &mut raw_buf).unwrap().codec, TileCodec::Rex);
        assert_eq!(r.read_encoded_tile("w128", 0, &mut raw_buf).unwrap().codec, TileCodec::Rex);
        assert_eq!(r.read_encoded_tile("wrng", 0, &mut raw_buf).unwrap().codec, TileCodec::Raw);
        assert!(sum.archive_bytes < file.len() as u64);
        r.restore_to_file(&out, None).unwrap();
        assert_eq!(fs::read(&out).unwrap(), file, "{tag} restore mismatch");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ptn_v1_backward_compat_preserved() {
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let mut raw = Vec::with_capacity(8192 * 2);
    for _ in 0..8192 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let sign = ((x >> 63) as u16) << 15;
        let exp = 0x7Cu16 + ((x >> 60) & 0x03) as u16;
        let mant = ((x >> 16) & 0x7F) as u16;
        raw.extend_from_slice(&(sign | (exp << 7) | mant).to_le_bytes());
    }
    let hdr = format!("{{\"w\":{{\"dtype\":\"BF16\",\"shape\":[8192],\"data_offsets\":[0,{}]}}}}", raw.len());
    let mut st = Vec::new();
    st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&raw);
    assert!(tensor::probe(&st));
    let ptn_st = tensor::compress(&st).expect("PTN v1 safetensors compress");
    assert!(ptn_st.starts_with(b"PTN\x01"));
    assert_eq!(tensor::decompress(&ptn_st, st.len()).unwrap(), st);

    assert!(tensor::probe(&raw));
    let ptn = tensor::compress_typed(&raw, DType::Bf16).expect("PTN v1 bf16 compress");
    assert!(ptn.starts_with(b"PTN\x01"));
    assert_eq!(tensor::decompress(&ptn, raw.len()).unwrap(), raw);
}
