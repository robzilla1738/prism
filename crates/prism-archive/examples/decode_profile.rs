#![forbid(unsafe_code)]

//! Exact millisecond & per-cluster decode-time profiler for `.pzm` archives.
//! Prints JSON covering header/index parse, per-cluster read+CRC32+decode,
//! sequential vs parallel cluster decode, formula reconstruction, SHA-256,
//! and filesystem write/commit costs.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::thread;
use std::time::Instant;

use prism_archive::{decode_cluster_frame_any, StreamArchiveReader};
use prism_isa::{crc32_ieee, parse_header_v1, sha256, PZM_MAGIC_TAIL};
use prism_vm::archive_reader::{eval_formula_with_scratch, ArchiveIndex, ClusterSource};
use prism_vm::deflate_replay::ReferenceLzPredictor;

struct SliceSource<'a> {
    clusters: &'a [Vec<u8>],
}

impl<'a> ClusterSource for SliceSource<'a> {
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], prism_isa::IsaError> {
        self.clusters
            .get(cluster_id)
            .map(|v| v.as_slice())
            .ok_or(prism_isa::IsaError::CorruptStream("cluster_id out of bounds"))
    }
}

fn json_esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: decode_profile <archive.pzm> [write_out_dir]");
        std::process::exit(2);
    }
    let pzm_path = Path::new(&args[1]);
    let write_dir = args.get(2).map(Path::new);
    let archive_bytes = fs::metadata(pzm_path).unwrap().len();
    let workers = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

    let t_total = Instant::now();
    let t_open = Instant::now();
    let mut f = File::open(pzm_path).unwrap();
    let mut hdr_buf = [0u8; 64];
    f.read_exact(&mut hdr_buf).unwrap();
    let _hdr = parse_header_v1(&hdr_buf).unwrap();
    f.seek(SeekFrom::End(-28)).unwrap();
    let mut tail = [0u8; 28];
    f.read_exact(&mut tail).unwrap();
    assert_eq!(&tail[24..28], &PZM_MAGIC_TAIL);
    let idx_off = u64::from_le_bytes(tail[0..8].try_into().unwrap());
    let idx_comp_len = u64::from_le_bytes(tail[8..16].try_into().unwrap());
    let idx_raw_len = u32::from_le_bytes(tail[16..20].try_into().unwrap()) as usize;
    let _idx_crc = u32::from_le_bytes(tail[20..24].try_into().unwrap());
    f.seek(SeekFrom::Start(idx_off)).unwrap();
    let mut idx_frame = vec![0u8; idx_comp_len as usize];
    f.read_exact(&mut idx_frame).unwrap();
    let idx_raw = prism_vm::execute_cluster_frame(&idx_frame).unwrap();
    assert_eq!(idx_raw.len(), idx_raw_len);
    let index = ArchiveIndex::decode(&idx_raw).unwrap();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    // Fetch pipeline names via StreamArchiveReader.
    let mut sar = StreamArchiveReader::open_with_passphrase(pzm_path, None).unwrap();
    let pipelines: Vec<String> = (0..index.clusters.len())
        .map(|cid| sar.inspect_cluster_pipeline(cid).map(|(_, p)| p).unwrap_or_default())
        .collect();

    // Read all raw cluster frames + verify CRC32.
    let t_read = Instant::now();
    let mut disk_frames = Vec::with_capacity(index.clusters.len());
    let mut crc_ms = 0.0f64;
    for cd in &index.clusters {
        f.seek(SeekFrom::Start(cd.file_offset)).unwrap();
        let mut buf = vec![0u8; cd.compressed_len as usize];
        f.read_exact(&mut buf).unwrap();
        let tc = Instant::now();
        assert_eq!(crc32_ieee(&buf), cd.crc32);
        crc_ms += tc.elapsed().as_secs_f64() * 1000.0;
        disk_frames.push(buf);
    }
    let read_total_ms = t_read.elapsed().as_secs_f64() * 1000.0;
    let read_only_ms = (read_total_ms - crc_ms).max(0.0);

    // Per-cluster sequential decode timing.
    let mut decoded_clusters: Vec<Vec<u8>> = Vec::with_capacity(disk_frames.len());
    let mut cl_rows = Vec::with_capacity(disk_frames.len());
    let mut seq_decode_ms = 0.0f64;
    for (cid, frame) in disk_frames.iter().enumerate() {
        let t = Instant::now();
        let raw = decode_cluster_frame_any(frame).unwrap();
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        seq_decode_ms += dt;
        let cd = &index.clusters[cid];
        cl_rows.push(format!(
            "{{\"id\":{cid},\"raw_bytes\":{},\"comp_bytes\":{},\"decode_ms\":{dt:.3},\"pipeline\":\"{}\"}}",
            cd.uncompressed_len,
            cd.compressed_len,
            json_esc(&pipelines[cid])
        ));
        decoded_clusters.push(raw);
    }

    // Parallel cluster decode timing (all logical cores).
    let t_par = Instant::now();
    let n_cl = disk_frames.len();
    let mut par_out: Vec<Option<Vec<u8>>> = (0..n_cl).map(|_| None).collect();
    let batch = n_cl.div_ceil(workers.max(1));
    thread::scope(|s| {
        let mut f_rem = disk_frames.as_slice();
        let mut o_rem = par_out.as_mut_slice();
        while !f_rem.is_empty() {
            let take = batch.min(f_rem.len());
            let (fh, ft) = f_rem.split_at(take);
            let (oh, ot) = o_rem.split_at_mut(take);
            f_rem = ft;
            o_rem = ot;
            s.spawn(move || {
                for (fr, slot) in fh.iter().zip(oh.iter_mut()) {
                    *slot = Some(decode_cluster_frame_any(fr).unwrap());
                }
            });
        }
    });
    let par_decode_ms = t_par.elapsed().as_secs_f64() * 1000.0;
    drop(par_out);

    // Formula reconstruction + SHA-256 + optional write.
    let mut src = SliceSource { clusters: &decoded_clusters };
    let mut pred = Box::new(ReferenceLzPredictor::new(3));
    let mut formula_ms = 0.0f64;
    let mut sha_ms = 0.0f64;
    let mut write_ms = 0.0f64;
    let mut orig_total: u64 = 0;
    if let Some(wd) = write_dir {
        let _ = fs::remove_dir_all(wd);
        fs::create_dir_all(wd).unwrap();
    }
    for entry in &index.files {
        let tf = Instant::now();
        let bytes = eval_formula_with_scratch(&index, &entry.formula, &mut src, &mut pred).unwrap();
        formula_ms += tf.elapsed().as_secs_f64() * 1000.0;
        orig_total += bytes.len() as u64;
        let ts = Instant::now();
        let dig = sha256(&bytes);
        sha_ms += ts.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(dig, entry.sha256);
        if let Some(wd) = write_dir {
            let tw = Instant::now();
            let dst = wd.join(&entry.path);
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p).unwrap();
            }
            fs::write(dst, &bytes).unwrap();
            write_ms += tw.elapsed().as_secs_f64() * 1000.0;
        }
    }
    let wall_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{{\"archive_bytes\":{archive_bytes},\"orig_bytes\":{orig_total},\"files\":{},\"clusters\":{},\"workers\":{workers},\"open_index_ms\":{open_ms:.3},\"disk_read_ms\":{read_only_ms:.3},\"crc32_ms\":{crc_ms:.3},\"seq_cluster_decode_ms\":{seq_decode_ms:.3},\"par_cluster_decode_ms\":{par_decode_ms:.3},\"formula_eval_ms\":{formula_ms:.3},\"sha256_ms\":{sha_ms:.3},\"write_ms\":{write_ms:.3},\"total_profiler_ms\":{wall_ms:.3},\"clusters_detail\":[{}]}}",
        index.files.len(),
        index.clusters.len(),
        cl_rows.join(",")
    );
}
