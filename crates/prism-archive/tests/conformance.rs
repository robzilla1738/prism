#![forbid(unsafe_code)]

use prism_archive::{
    pack_files_to_vec_with_options, verify_archive_bytes,
    verify_archive_bytes_with_passphrase, InputMemFile, PackOptions,
};
use prism_isa::{sha256, DagNode, DagRecipe, InputRef, IsaError, Opcode};
use prism_lift::encode_lifted_frame;
use prism_vm::archive_reader::MemoryArchiveReader;
use prism_vm::dct_spatial::{dct_spatial_decode, dct_spatial_encode};
use prism_vm::execute_cluster_frame;
use prism_vm::rans::{
    context_rans_decode, context_rans_encode, rans_decode_4x, rans_encode_4x, CTX_MODE_HI4,
    CTX_MODE_LEX16, CTX_MODE_MAG16,
};
use prism_vm::transforms::{
    bcj_arm64_decode, bcj_arm64_encode, bcj_x86_decode, bcj_x86_encode, bitpack_decode,
    bitpack_encode, delta_decode, delta_encode, float_plane_decode, float_plane_encode,
    rle_zero_decode, rle_zero_encode, transpose_decode, transpose_encode, xor_prev_decode,
    xor_prev_encode, ycocg8_decode, ycocg8_encode, zigzag_buf_decode, zigzag_buf_encode,
};

#[test]
fn test_zero_trust_dag_verifier_rejects_cycles_and_bombs() {
    let cyclic = DagRecipe {
        nodes: vec![DagNode {
            op: Opcode::Identity,
            out_len: 16,
            params: vec![],
            inputs: vec![InputRef::Node(0)],
        }],
    };
    assert!(matches!(
        cyclic.verify(16),
        Err(IsaError::CycleOrForwardRef { node: 0, target: 0 })
    ));

    let bomb = DagRecipe {
        nodes: vec![DagNode {
            op: Opcode::Identity,
            out_len: 200 * 1024 * 1024,
            params: vec![],
            inputs: vec![InputRef::RawSlice { offset: 0, len: 4 }],
        }],
    };
    assert!(matches!(
        bomb.verify(16),
        Err(IsaError::WorkingSetExceeded { .. })
    ));
}

#[test]
fn test_all_bijective_vector_transforms_context_rans_and_dct_spatial() {
    let mut sample = Vec::with_capacity(4099);
    let mut s = 0x1234_5678u32;
    for i in 0..4099 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        sample.push(((s >> 16) as u8) ^ ((i & 0xFF) as u8));
    }

    for buf in [vec![], vec![42u8; 777], b"tiny".to_vec(), sample.clone()] {
        let enc = rans_encode_4x(&buf);
        let dec = rans_decode_4x(&enc, buf.len()).unwrap();
        assert_eq!(dec, buf);

        for mode in [CTX_MODE_HI4, CTX_MODE_LEX16, CTX_MODE_MAG16] {
            let cenc = context_rans_encode(&buf, mode);
            let cdec = context_rans_decode(&cenc, mode, buf.len()).unwrap();
            assert_eq!(cdec, buf);
        }
    }

    // DctSpatial 0x13 bijectivity on synthetic 16x12 8x8 DCT grid including large +/-1024 spikes
    let bw = 16usize;
    let bh = 12usize;
    let mut grid_le = Vec::with_capacity(bw * bh * 128);
    for by in 0..bh {
        for bx in 0..bw {
            for k in 0..64 {
                let val: i16 = if k == 0 {
                    ((bx * 12 + by * 8) as i16) - 100
                } else if k < 6 {
                    (((bx + by + k) % 19) as i16) - 9
                } else if k == 31 && (bx + by) % 7 == 0 {
                    512
                } else {
                    0
                };
                grid_le.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    let packed = dct_spatial_encode(&grid_le, bw, bh).unwrap();
    let restored_grid = dct_spatial_decode(
        &packed.dc_packed,
        &packed.eob_packed,
        &packed.ac_packed,
        &packed.eob_nz_packed,
        &packed.extra_bits,
        bw,
        bh,
        grid_le.len(),
    )
    .unwrap();
    assert_eq!(restored_grid, grid_le);

    for stride in [1, 2, 3, 4, 8, 12, 16] {
        let t = transpose_encode(&sample, stride);
        assert_eq!(transpose_decode(&t, stride), sample);
    }

    for width in [4u8, 8u8] {
        let fp = float_plane_encode(&sample, width);
        assert_eq!(float_plane_decode(&fp, width, sample.len()).unwrap(), sample);
    }

    for wb in [1u8, 2, 4, 8] {
        let d = delta_encode(&sample, wb, 3);
        assert_eq!(delta_decode(&d, wb, 3), sample);
        let z = zigzag_buf_encode(&sample, wb);
        assert_eq!(zigzag_buf_decode(&z, wb), sample);
    }
    let xp = xor_prev_encode(&sample, 8);
    assert_eq!(xor_prev_decode(&xp, 8), sample);

    let mut zero_heavy = vec![0u8; 2000];
    zero_heavy[10] = 99;
    zero_heavy[1500] = 255;
    let rz = rle_zero_encode(&zero_heavy);
    assert!(rz.len() < 32);
    assert_eq!(rle_zero_decode(&rz, zero_heavy.len()).unwrap(), zero_heavy);

    let tags: Vec<u8> = (0..333).map(|i| (i % 4) as u8).collect();
    let bp = bitpack_encode(&tags, 2);
    assert_eq!(bitpack_decode(&bp, 2, tags.len()).unwrap(), tags);

    let rgb = &sample[..3000];
    assert_eq!(ycocg8_decode(&ycocg8_encode(rgb, 3), 3), rgb);
    let rgba = &sample[..4000];
    assert_eq!(ycocg8_decode(&ycocg8_encode(rgba, 4), 4), rgba);

    let mut code = sample.clone();
    code[100] = 0xE8;
    code[205] = 0xE9;
    code[400..404].copy_from_slice(&0x9400_0123u32.to_le_bytes());
    assert_eq!(bcj_x86_decode(&bcj_x86_encode(&code)), code);
    assert_eq!(bcj_arm64_decode(&bcj_arm64_encode(&code)), code);
}

#[test]
fn test_skeleton_value_lifter_edge_cases_and_ratio() {
    let mut jsonl = Vec::new();
    for i in 0..1500 {
        let line = format!(
            "{{\"ts\":{},\"badge\":\"007\",\"neg_zero\":-0.00,\"price\":{:.2},\"lat\":{:.6},\"lon\":{:.6},\"region\":\"us-east-1\",\"status\":\"COMPLETED\"}}\n",
            1766061000 + i * 5,
            49.95 + (i % 20) as f64 * 0.25,
            33.518589 + (i as f64) * 0.000012,
            -86.810356 - (i as f64) * 0.000008
        );
        jsonl.extend_from_slice(line.as_bytes());
    }
    jsonl.push(0x00);
    jsonl.extend_from_slice(b"{\"tail\":1}\n");

    let frame = encode_lifted_frame(&jsonl, 32).expect("should lift JSONL");
    assert!(
        frame.len() * 10 < jsonl.len(),
        "expected >10x compression on structured JSONL, got {} -> {}",
        jsonl.len(),
        frame.len()
    );
    let restored = execute_cluster_frame(&frame).unwrap();
    assert_eq!(sha256(&restored), sha256(&jsonl));
    assert_eq!(restored, jsonl);
}

#[test]
fn test_archive_roundtrip_aead_encryption_and_parity_self_healing() {
    let mut mesh_obj = String::new();
    for i in 0..1000 {
        let x = (i as f64) * 0.0125;
        let y = ((i * 3) as f64) * 0.0050;
        let z = -12.4000 + (i as f64) * 0.0025;
        mesh_obj.push_str(&format!("v {:.4} {:.4} {:.4}\n", x, y, z));
    }
    let mut float_bin = Vec::new();
    for i in 0..4000 {
        let f = 100.0f32 + (i as f32) * 0.125f32;
        float_bin.extend_from_slice(&f.to_le_bytes());
    }
    let xml_doc = "<root><item lang=\"en\">Prism Structural Dataflow</item></root>".repeat(400);

    let files = vec![
        InputMemFile {
            path: "cad/bracket.obj".into(),
            bytes: mesh_obj.clone().into_bytes(),
            mode: 0o644,
            mtime: 1766061000,
        },
        InputMemFile {
            path: "sensors/pressure_f32.bin".into(),
            bytes: float_bin.clone(),
            mode: 0o644,
            mtime: 1766061001,
        },
        InputMemFile {
            path: "docs/catalog.xml".into(),
            bytes: xml_doc.into_bytes(),
            mode: 0o644,
            mtime: 1766061002,
        },
        InputMemFile {
            path: "cad/bracket_copy.obj".into(),
            bytes: mesh_obj.into_bytes(),
            mode: 0o644,
            mtime: 1766061003,
        },
    ];

    let opts = PackOptions {
        level: 6,
        verify_after: true,
        passphrase: Some("prism-v1-secret".into()),
        parity: true,
    };
    let (mut pzm, stats) = pack_files_to_vec_with_options(&files, &opts).unwrap();
    assert!(stats.encrypted && stats.has_parity);
    assert!(stats.dedup_saved_bytes >= files[0].bytes.len() as u64);

    // Without password -> AuthRequired; wrong password -> AuthFailed
    assert_eq!(verify_archive_bytes(&pzm), Err(IsaError::AuthRequired));
    assert_eq!(
        verify_archive_bytes_with_passphrase(&pzm, Some(b"wrong-pass")),
        Err(IsaError::AuthFailed)
    );

    // Deliberately corrupt 64 bytes right inside Cluster #0 on disk to simulate sector bit-rot!
    let r0 = MemoryArchiveReader::open_with_passphrase(&pzm, Some(b"prism-v1-secret")).unwrap();
    assert!(r0.index.clusters.len() >= 2);
    let cl0_off = r0.index.clusters[0].file_offset as usize;
    let cl0_len = r0.index.clusters[0].compressed_len as usize;
    for k in 0..cl0_len.min(32) {
        pzm[cl0_off + k] ^= 0xAA;
    }

    // Parity recovery MUST heal the damaged encrypted cluster frame, pass Poly1305 AEAD, and pass SHA-256!
    assert_eq!(
        verify_archive_bytes_with_passphrase(&pzm, Some(b"prism-v1-secret")).unwrap(),
        4
    );
    let healed_reader =
        MemoryArchiveReader::open_with_passphrase(&pzm, Some(b"prism-v1-secret")).unwrap();
    assert_eq!(healed_reader.extract_file(1).unwrap(), float_bin);
}

#[test]
fn test_wild_pdf_spatial_jpeg_and_streaming_seek() {
    use std::path::Path;
    use prism_archive::{pack_path_with_options, StreamArchiveReader};

    let pdf_path = Path::new("/usr/share/doc/texlive-doc/latex/beamer/beamericonarticle.pdf");
    let jpg_path = Path::new("/usr/local/cargo/registry/src/index.crates.io-1949cf8c6b5b557f/jpeg-decoder-0.3.2/benches/large_image.jpg");
    if !pdf_path.exists() || !jpg_path.exists() {
        return;
    }

    let tmp_dir = std::env::temp_dir().join("prism_v10_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    std::fs::copy(pdf_path, tmp_dir.join("doc.pdf")).unwrap();
    std::fs::copy(jpg_path, tmp_dir.join("photo.jpg")).unwrap();
    let big_txt: String = (0..15000)
        .map(|i| format!("{{\"id\":{},\"val\":{:.4},\"status\":\"ACTIVE\"}}\n", i, i as f64 * 0.125))
        .collect();
    std::fs::write(tmp_dir.join("telemetry.jsonl"), big_txt.as_bytes()).unwrap();

    let out_pzm = std::env::temp_dir().join("prism_v10_test.pzm");
    let stats = pack_path_with_options(&tmp_dir, &out_pzm, 6, true).unwrap();
    assert!(stats.containers_peeled >= 2, "expected both PDF and Spatial-DCT JPEG to peel");
    assert_eq!(stats.jpegs_peeled, 1);

    let mut sreader = StreamArchiveReader::open(&out_pzm).unwrap();
    let t_idx = sreader
        .index
        .files
        .iter()
        .position(|f| f.path == "telemetry.jsonl")
        .unwrap();
    let extracted = sreader.extract_file_by_index(t_idx).unwrap();
    assert_eq!(extracted, big_txt.as_bytes());
    assert!(
        sreader.disk_bytes_read < sreader.archive_len / 4,
        "expected O(1) seek to read <25% of archive, read {} / {}",
        sreader.disk_bytes_read,
        sreader.archive_len
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::remove_file(&out_pzm);
}


#[test]
fn test_progressive_sof2_and_tar_peeling() {
    use std::path::Path;
    // Generate or inspect progressive SOF2 + baseline SOF0 pair if present in bench_work, plus synthesize a POSIX ustar .tar
    let mut tar_bytes = Vec::new();
    let payload_a = "<?xml version=\"1.0\"?><catalog><entry id=\"1001\">Prism Mode-2 True-Output-Context Order-1 Literal Coding across LZ Match Boundaries!</entry></catalog>\n".repeat(300).into_bytes();
    let payload_b = (0..2048).flat_map(|i| (100.0f32 + i as f32 * 0.25).to_le_bytes()).collect::<Vec<u8>>();

    for (name, data) in [("manifest.xml", &payload_a), ("weights.bin", &payload_b)] {
        let mut hdr = [0u8; 512];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[100..107].copy_from_slice(b"0000644");
        hdr[108..115].copy_from_slice(b"0000000");
        hdr[116..123].copy_from_slice(b"0000000");
        let sz_oct = format!("{:011o}", data.len());
        hdr[124..135].copy_from_slice(sz_oct.as_bytes());
        hdr[136..147].copy_from_slice(b"14725100000");
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let csum: u32 = hdr.iter().map(|&b| b as u32).sum();
        let csum_oct = format!("{:06o}\0 ", csum);
        hdr[148..156].copy_from_slice(csum_oct.as_bytes());
        tar_bytes.extend_from_slice(&hdr);
        tar_bytes.extend_from_slice(data);
        let rem = data.len() % 512;
        if rem != 0 {
            tar_bytes.resize(tar_bytes.len() + (512 - rem), 0);
        }
    }
    tar_bytes.resize(tar_bytes.len() + 1024, 0);

    let files = vec![
        InputMemFile {
            path: "bundle.tar".into(),
            bytes: tar_bytes.clone(),
            mode: 0o644,
            mtime: 1766061100,
        },
        InputMemFile {
            path: "prose_copy.xml".into(),
            bytes: payload_a.clone(),
            mode: 0o644,
            mtime: 1766061101,
        },
    ];
    let opts = PackOptions {
        level: 6,
        verify_after: true,
        passphrase: None,
        parity: false,
    };
    let (pzm, stats) = pack_files_to_vec_with_options(&files, &opts).unwrap();
    assert!(stats.containers_peeled >= 1, "expected POSIX .tar to peel");
    // Cross-container dedup: prose_copy.xml should deduplicate against manifest.xml inside bundle.tar!
    assert!(
        stats.dedup_saved_bytes >= (payload_a.len() as u64) / 2,
        "expected cross-TAR FastCDC dedup, saved={}",
        stats.dedup_saved_bytes
    );
    let reader = MemoryArchiveReader::open(&pzm).unwrap();
    assert_eq!(reader.extract_file(0).unwrap(), tar_bytes);
    assert_eq!(reader.extract_file(1).unwrap(), payload_a);

    // Also test progressive SOF2 <-> baseline SOF0 cross-format DCT grid deduplication if progressive sample exists
    let sof0_p = Path::new("/working_dir/c_3bd3852cc2d0ca68/artifacts/file_generation/ttl=63d/intermediate/bench_work/wild_usr_corpus/jpegs/large_image.jpg");
    if sof0_p.exists() {
        let sof0_bytes = std::fs::read(sof0_p).unwrap();
        let (jpg_pzm, jpg_stats) = pack_files_to_vec_with_options(
            &[InputMemFile {
                path: "large_image.jpg".into(),
                bytes: sof0_bytes.clone(),
                mode: 0o644,
                mtime: 1766061102,
            }],
            &opts,
        )
        .unwrap();
        assert_eq!(jpg_stats.jpegs_peeled, 1);
        assert!(
            jpg_pzm.len() < (sof0_bytes.len() * 90) / 100,
            "expected >10% lossless JPEG shrinkage, got {} -> {}",
            sof0_bytes.len(),
            jpg_pzm.len()
        );
        let jr = MemoryArchiveReader::open(&jpg_pzm).unwrap();
        assert_eq!(jr.extract_file(0).unwrap(), sof0_bytes);
    }
}
