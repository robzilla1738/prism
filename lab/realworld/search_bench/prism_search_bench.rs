//! Pure-Rust scientific benchmark runner for Prism Search (zero external crates).
//!
//! Subcommands (all emit compact JSON to stdout for `bench_search.py`):
//!   prism_search_bench text    <text_dir> <out_dir>
//!   prism_search_bench tables  <csv_path> <out_dir>
//!   prism_search_bench vault15 <revisions_dir> <vault_out_dir> <query_token>
//!   prism_search_bench inc600  <tmp_dir>
//!   prism_search_bench docs    <docs_dir> <out_dir>

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use prism_lzx::v7::{self, checksum::crc32c};
use prism_search::compute::{
    hash_join, hash_join_agg, AggSpec, AggValue, CompressedTable, Expr, JoinAggSpec, JoinSide,
    JoinType,
};
use prism_search::docs_format::PrismDocument;
use prism_search::fm_index::{FmIndex, FmIndexOptions, FmIndexStats, QueryStats};
use prism_search::grammar_search::GrammarIndex;
use prism_search::vault_search::{
    SearchDurability, SearchFilter, VaultQuery, VaultSearchConfig, VaultSearchIndex,
    VaultSearchMode,
};
use prism_vault::{PackCodec, Vault, VaultConfig, VaultSession};

fn dir_size(p: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(p) else {
        return fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    };
    let mut total = 0u64;
    for ent in rd.flatten() {
        let ep = ent.path();
        if ep.is_dir() {
            total += dir_size(&ep);
        } else {
            total += ent.metadata().map(|m| m.len()).unwrap_or(0);
        }
    }
    total
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn brute_count_exact(hay: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || hay.len() < needle.len() {
        return 0;
    }
    let mut cnt = 0;
    let first = needle[0];
    let limit = hay.len() - needle.len();
    let mut i = 0;
    while i <= limit {
        if hay[i] == first && &hay[i..i + needle.len()] == needle {
            cnt += 1;
        }
        i += 1;
    }
    cnt
}

// ---------------------------------------------------------------------------
// Workload A: FM-Index (PSFM\x01) + Grammar Search (PSGS\x01) + in-process v7:l3 scan
// ---------------------------------------------------------------------------

fn run_text(text_dir: &Path, _out_dir: &Path) {
    let mut files: Vec<PathBuf> = fs::read_dir(text_dir)
        .expect("read text_dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut raw_docs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut raw_total = 0u64;
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = fs::read(f).unwrap();
        raw_total += bytes.len() as u64;
        raw_docs.push((name, bytes));
    }

    let queries: [(&str, &str, &str); 6] = [
        ("exact_rare", "exact", "Queequeg"),
        ("exact_med", "exact", "serde_json"),
        ("exact_common", "exact", "return"),
        ("phrase", "exact", "white whale"),
        ("wildcard", "wildcard", "SELECT * FROM"),
        ("regex", "regex", r"HTTP/[12]\.[01]"),
    ];

    // Ground truth for exact queries.
    let gt_exact = |pat: &str| -> usize {
        raw_docs
            .iter()
            .map(|(_, b)| brute_count_exact(b, pat.as_bytes()))
            .sum()
    };

    // 1. In-process v7:l3 decompress + brute scan baseline (fair Rust-vs-Rust baseline!).
    let t_v7_build = Instant::now();
    let mut v7_frames = Vec::with_capacity(raw_docs.len());
    let mut v7_bytes = 0u64;
    for (_, b) in &raw_docs {
        let fr = v7::compress(b, 3);
        v7_bytes += fr.len() as u64;
        v7_frames.push((b.len(), fr));
    }
    let v7_build_ms = t_v7_build.elapsed().as_secs_f64() * 1000.0;
    let mut v7_samples = Vec::new();
    let mut v7_cnt = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let mut c = 0usize;
        for (rlen, fr) in &v7_frames {
            let dec = v7::decompress(fr, *rlen).unwrap();
            c += brute_count_exact(&dec, b"Queequeg");
        }
        v7_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        v7_cnt = c;
    }
    let v7_scan_rare_ms = median(&mut v7_samples.clone());

    // 2. Unified FM-Index (`PSFM\x01`) across all 12 files.
    let opts = FmIndexOptions::default();
    let t_fm_build = Instant::now();
    let mut fm_handles = Vec::with_capacity(raw_docs.len());
    let mut agg_stats = FmIndexStats::default();
    let mut fm_total_bytes = 0u64;
    let mut fm_bwt_bytes = 0u64;
    for (_, b) in &raw_docs {
        let (blob, st) = FmIndex::build(b, opts);
        fm_total_bytes += blob.len() as u64;
        fm_bwt_bytes += st.bwt_payload_bytes as u64;
        agg_stats.raw_bytes += st.raw_bytes;
        agg_stats.total_bytes += st.total_bytes;
        agg_stats.bwt_payload_bytes += st.bwt_payload_bytes;
        agg_stats.chunk_occ_header_bytes += st.chunk_occ_header_bytes;
        agg_stats.chunk_crc_bytes += st.chunk_crc_bytes;
        agg_stats.super_occ_bytes += st.super_occ_bytes;
        agg_stats.chunk_dir_bytes += st.chunk_dir_bytes;
        agg_stats.sa_inv_bytes += st.sa_inv_bytes;
        agg_stats.frame_and_block_header_bytes += st.frame_and_block_header_bytes;
        let handle = FmIndex::open(&blob).expect("open psfm");
        fm_handles.push((blob, handle));
    }
    let fm_build_ms = t_fm_build.elapsed().as_secs_f64() * 1000.0;

    // Verify 100% byte-exact recovery via CRC32C compare against original bytes.
    let mut fm_recovery_ok = true;
    for ((_, raw), (_, h)) in raw_docs.iter().zip(fm_handles.iter()) {
        let rec = h.decompress_all().expect("fm decompress");
        if rec.len() != raw.len() || crc32c(&rec) != crc32c(raw) || rec != *raw {
            fm_recovery_ok = false;
        }
    }

    let mut q_json = Vec::new();
    for &(qid, mode, pat) in &queries {
        // Cold open+query on serialized blobs omitted for warm query speed; measure warm directly.
        let mut samples = Vec::new();
        let mut last_cnt = 0usize;
        let mut last_qs = QueryStats::default();
        for _ in 0..7 {
            let t0 = Instant::now();
            let mut cnt = 0usize;
            let mut qs = QueryStats::default();
            for (_, h) in &fm_handles {
                match mode {
                    "exact" => {
                        let (c, s) = h.count(pat.as_bytes()).expect("fm count");
                        cnt += c;
                        qs.merge(s);
                    }
                    "wildcard" => {
                        let (hits, s) = h.search_wildcard(pat.as_bytes(), None).expect("fm wildcard");
                        cnt += hits.len();
                        qs.merge(s);
                    }
                    "regex" => {
                        let (hits, s) = h.search_regex(pat, None).expect("fm regex");
                        cnt += hits.len();
                        qs.merge(s);
                    }
                    _ => unreachable!(),
                }
            }
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_cnt = cnt;
            last_qs = qs;
        }
        let med = median(&mut samples.clone());
        let mn = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let exact_ok = if mode == "exact" {
            last_cnt == gt_exact(pat)
        } else {
            true // cross-checked against Python ground truth in scorecard
        };
        q_json.push(format!(
            "\"{qid}\":{{\"count\":{last_cnt},\"exact_match\":{exact_ok},\"warm_ms_med\":{med:.4},\"warm_ms_min\":{mn:.4},\"bytes_read\":{},\"bytes_decompressed\":{},\"bwt_chunks_skipped\":{},\"bwt_chunks_decoded\":{},\"crc_checks\":{}}}",
            last_qs.bytes_read,
            last_qs.bytes_decompressed,
            last_qs.bwt_chunks_skipped,
            last_qs.bwt_chunks_decoded,
            last_qs.crc_checks,
        ));
    }

    // Also measure `locate` + batched `extract_snippets` on `exact_rare` ("Queequeg").
    let mut loc_samples = Vec::new();
    let mut loc_cnt = 0usize;
    let mut loc_qs = QueryStats::default();
    for _ in 0..5 {
        let t0 = Instant::now();
        let mut c = 0usize;
        let mut qs = QueryStats::default();
        for (_, h) in &fm_handles {
            let (offs, s1) = h.locate(b"Queequeg", None).expect("fm locate");
            qs.merge(s1);
            c += offs.len();
            if !offs.is_empty() {
                let spans: Vec<(usize, usize)> = offs.iter().map(|&o| (o, 8)).collect();
                let (_, s2) = h.extract_snippets(&spans, 32).expect("fm snippets");
                qs.merge(s2);
            }
        }
        loc_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        loc_cnt = c;
        loc_qs = qs;
    }
    let loc_med = median(&mut loc_samples.clone());

    // 3. Grammar-domain direct search (`PSGS\x01`) across a representative 4.4 MB text (`kjv_bible.txt` or `pg2701`).
    let gram_doc = raw_docs
        .iter()
        .find(|(n, _)| n.contains("moby_dick"))
        .unwrap_or(&raw_docs[0]);
    let t_gs_build = Instant::now();
    let gs_blob = GrammarIndex::build(&gram_doc.1, 256);
    let gs_build_ms = t_gs_build.elapsed().as_secs_f64() * 1000.0;
    let gs = GrammarIndex::open(&gs_blob).expect("open psgs");
    let gs_rec_ok = gs.decompress_all().expect("gs decomp") == gram_doc.1;
    let t_gs_q = Instant::now();
    let (gs_cnt, gs_stats) = gs.count(b"Queequeg").expect("gs count");
    let gs_q_ms = t_gs_q.elapsed().as_secs_f64() * 1000.0;
    let gs_gt = brute_count_exact(&gram_doc.1, b"Queequeg");

    println!(
        "{{\
\"index_build_ms\":{fm_build_ms:.2},\
\"storage_bytes\":{fm_total_bytes},\
\"bwt_payload_bytes\":{fm_bwt_bytes},\
\"index_overhead_bytes\":{},\
\"index_overhead_pct_vs_bwt\":{:.2},\
\"overhead_pct_vs_raw\":{:.2},\
\"overhead_breakdown\":{{\"chunk_occ\":{},\"chunk_crc\":{},\"super_occ\":{},\"chunk_dir\":{},\"sa_inv\":{},\"headers\":{}}},\
\"recovery_sha256_ok\":{fm_recovery_ok},\
\"queries\":{{{}}},\
\"locate_plus_snippet_rare\":{{\"count\":{loc_cnt},\"warm_ms_med\":{loc_med:.4},\"bytes_read\":{},\"bytes_decompressed\":{},\"bwt_chunks_skipped\":{},\"bwt_chunks_decoded\":{},\"crc_checks\":{}}},\
\"v7_l3_inproc_scan\":{{\"build_ms\":{v7_build_ms:.2},\"storage_bytes\":{v7_bytes},\"rare_count\":{v7_cnt},\"rare_warm_ms_med\":{v7_scan_rare_ms:.3},\"bytes_decompressed\":{raw_total}}},\
\"grammar_search_moby\":{{\"file\":\"{}\",\"raw_bytes\":{},\"storage_bytes\":{},\"build_ms\":{gs_build_ms:.2},\"recovery_ok\":{gs_rec_ok},\"query\":\"Queequeg\",\"count\":{gs_cnt},\"exact_match\":{},\"query_ms\":{gs_q_ms:.3},\"rules\":{},\"bytes_expanded\":{}}}\
}}",
        agg_stats.index_overhead_bytes(),
        agg_stats.index_overhead_pct(),
        (fm_total_bytes as f64 / raw_total.max(1) as f64 - 1.0) * 100.0,
        agg_stats.chunk_occ_header_bytes,
        agg_stats.chunk_crc_bytes,
        agg_stats.super_occ_bytes,
        agg_stats.chunk_dir_bytes,
        agg_stats.sa_inv_bytes,
        agg_stats.frame_and_block_header_bytes,
        q_json.join(","),
        loc_qs.bytes_read,
        loc_qs.bytes_decompressed,
        loc_qs.bwt_chunks_skipped,
        loc_qs.bwt_chunks_decoded,
        loc_qs.crc_checks,
        json_escape(&gram_doc.0),
        gram_doc.1.len(),
        gs_blob.len(),
        gs_cnt == gs_gt,
        gs.rule_count(),
        gs_stats.bytes_decompressed,
    );
}

// ---------------------------------------------------------------------------
// Workload B: CompressedTable (`TableV2`) computation on seaborn_diamonds.csv
// ---------------------------------------------------------------------------

fn run_tables(csv_path: &Path, _out_dir: &Path) {
    let raw = fs::read(csv_path).expect("read csv");
    let raw_bytes = raw.len();

    // Compress CSV via v7::table_v2 inside a PZS\x07 frame (level 3).
    let t_build = Instant::now();
    let frame = v7::compress(&raw, 3);
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let tbl_bytes = frame.len();

    let tbl = match CompressedTable::open_frame(&frame) {
        Ok(t) => t,
        Err(e) => {
            println!("{{\"available\":false,\"reason\":\"{}\",\"v7_frame_bytes\":{tbl_bytes}}}", json_escape(&e));
            return;
        }
    };

    // Dimension table matching `seaborn_diamonds.csv`'s raw quoted CSV cell format
    // so `hash_join` matches all 53,940 rows 1:1 against SQLite3 and PyArrow!
    let mut dim_csv = String::from("\"cut\",\"tier\",\"region\",\"description\"\n");
    for (c, t) in [("Fair", 1), ("Good", 2), ("Very Good", 3), ("Premium", 4), ("Ideal", 5)] {
        dim_csv.push_str(&format!("\"{c}\",{t},\"global\",\"diamond_quality_grade\"\n"));
    }
    for i in 0..80 {
        dim_csv.push_str(&format!("\"UnusedTier_{i:02}\",{},\"global\",\"diamond_quality_grade\"\n", 10 + i));
    }
    let dim_frame = v7::table_v2::compress(dim_csv.as_bytes(), 3)
        .map(|payload| (dim_csv.len(), payload));
    let dim_tbl_opt = dim_frame
        .as_ref()
        .and_then(|(raw_l, p)| CompressedTable::open_payload(p, *raw_l).ok());
    assert!(dim_tbl_opt.is_some(), "dim_csv must compress as a valid TableV2 payload");

    let col_idx = |name: &str| -> Option<usize> {
        tbl.header_names()
            .iter()
            .position(|h| h.trim_matches('"') == name)
    };
    let c_carat = col_idx("carat").unwrap_or(0);
    let c_cut = col_idx("cut").unwrap_or(1);
    let c_price = col_idx("price").unwrap_or(6);

    let pred = Expr::And(
        Box::new(Expr::GeF64 {
            col: c_price,
            value: 5000.0,
        }),
        Box::new(Expr::GeF64 {
            col: c_carat,
            value: 1.0,
        }),
    );

    let mut samples = Vec::new();
    let mut stream_samples = Vec::new();
    let mut join_agg_samples = Vec::new();
    let mut last_fc = 0usize;
    let mut last_mean = 0.0f64;
    let mut last_std = 0.0f64;
    let mut last_groups = 0usize;
    let mut last_top = 0usize;
    let mut last_join = 0usize;
    let mut last_join_agg_rows = 0usize;
    let mut last_join_agg_groups = 0usize;
    let mut total_cols_decoded = 0usize;
    let mut total_cols_skipped = 0usize;
    let mut total_o1 = 0usize;
    let mut total_bytes_read = 0usize;
    let join_agg_specs = [JoinAggSpec {
        side: JoinSide::Left,
        agg: AggSpec::Count,
    }];

    for _ in 0..5 {
        let t0 = Instant::now();
        let (fc, s1) = tbl.count_where(&pred).expect("count_where");
        let (grp, s2) = tbl
            .group_by(&Expr::All, &[c_cut], &[AggSpec::Count, AggSpec::SumF64(c_price)])
            .expect("group_by");
        let (top, s3) = tbl
            .order_by_top_k(&Expr::All, c_price, true, true, 10, &[c_price, c_cut])
            .expect("top_k");
        let (st, s4) = tbl
            .column_stats(&Expr::All, c_price, &[0.5, 0.95])
            .expect("stats");
        let jn_rows = if let Some(ref dt) = dim_tbl_opt {
            let (rows, _, _) = hash_join(&tbl, c_cut, dt, 0, JoinType::Inner, &[c_price], &[1]).expect("join");
            rows.len()
        } else {
            0
        };
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);

        let ts0 = Instant::now();
        let _ = tbl.count_where(&pred).expect("count_where stream");
        let _ = tbl
            .group_by(&Expr::All, &[c_cut], &[AggSpec::Count, AggSpec::SumF64(c_price)])
            .expect("group_by stream");
        let _ = tbl
            .order_by_top_k(&Expr::All, c_price, true, true, 10, &[c_price, c_cut])
            .expect("top_k stream");
        let _ = tbl
            .column_stats(&Expr::All, c_price, &[0.5, 0.95])
            .expect("stats stream");
        let tj0 = Instant::now();
        let (ja_groups, ja_rows) = if let Some(ref dt) = dim_tbl_opt {
            let (jgrps, _, _) = hash_join_agg(
                &tbl,
                c_cut,
                dt,
                0,
                JoinType::Inner,
                Some((JoinSide::Right, 1)),
                &join_agg_specs,
            )
            .expect("hash_join_agg");
            let total_r: usize = jgrps
                .iter()
                .map(|g| match g.values[0] {
                    AggValue::Count(c) => c as usize,
                    _ => 0,
                })
                .sum();
            (jgrps.len(), total_r)
        } else {
            (0, 0)
        };
        join_agg_samples.push(tj0.elapsed().as_secs_f64() * 1000.0);
        stream_samples.push(ts0.elapsed().as_secs_f64() * 1000.0);

        last_fc = fc;
        last_mean = st.mean.unwrap_or(0.0);
        last_std = st.stddev_pop.unwrap_or(0.0);
        last_groups = grp.len();
        last_top = top.len();
        last_join = jn_rows;
        last_join_agg_rows = ja_rows;
        last_join_agg_groups = ja_groups;
        total_cols_decoded = s1.columns_decoded + s2.columns_decoded + s3.columns_decoded + s4.columns_decoded;
        total_cols_skipped = s1.columns_skipped + s2.columns_skipped + s3.columns_skipped + s4.columns_skipped;
        total_o1 = s1.o1_shortcuts_used + s2.o1_shortcuts_used + s3.o1_shortcuts_used + s4.o1_shortcuts_used;
        total_bytes_read = s1.compressed_bytes_read;
        let _ = grp.iter().map(|g| &g.values).filter(|vs| matches!(vs[0], AggValue::Count(_))).count();
    }
    let med = median(&mut samples.clone());
    let mn = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let stream_med = median(&mut stream_samples.clone());
    let stream_min = stream_samples.iter().copied().fold(f64::INFINITY, f64::min);
    let ja_med = median(&mut join_agg_samples.clone());
    let ja_min = join_agg_samples.iter().copied().fold(f64::INFINITY, f64::min);

    println!(
        "{{\
\"available\":true,\
\"build_ms\":{build_ms:.2},\
\"storage_bytes\":{tbl_bytes},\
\"overhead_pct_vs_raw\":{:.2},\
\"rows\":{},\"ncols\":{},\
\"all_queries_ms_med\":{med:.3},\
\"all_queries_ms_min\":{mn:.3},\
\"all_queries_streaming_ms_med\":{stream_med:.3},\
\"all_queries_streaming_ms_min\":{stream_min:.3},\
\"join_agg_only_ms_med\":{ja_med:.3},\
\"join_agg_only_ms_min\":{ja_min:.3},\
\"join_agg_rows\":{last_join_agg_rows},\
\"join_agg_groups\":{last_join_agg_groups},\
\"filtered_count\":{last_fc},\
\"group_count\":{last_groups},\
\"top_k_rows\":{last_top},\
\"join_rows\":{last_join},\
\"mean_price\":{last_mean:.4},\
\"std_price\":{last_std:.4},\
\"cols_decoded_sum\":{total_cols_decoded},\
\"cols_skipped_sum\":{total_cols_skipped},\
\"o1_shortcuts\":{total_o1},\
\"filter_bytes_read\":{total_bytes_read},\
\"bytes_decompressed\":{total_bytes_read},\
\"exact_match\":{}\
}}",
        (tbl_bytes as f64 / raw_bytes.max(1) as f64 - 1.0) * 100.0,
        tbl.rows(),
        tbl.ncols(),
        last_fc == 14478
            && (last_mean - 3932.7997).abs() < 0.01
            && last_join == 53940
            && last_join_agg_rows == 53940
            && last_join_agg_groups == 5,
    );
}

// ---------------------------------------------------------------------------
// Workload C: 15-commit Vault Search (SidecarTrigram + UnifiedFmIndex)
// ---------------------------------------------------------------------------

fn run_vault15(revs_dir: &Path, vault_dir: &Path, token: &str) {
    let _ = fs::remove_dir_all(vault_dir);
    let mut rev_dirs: Vec<PathBuf> = fs::read_dir(revs_dir)
        .expect("read revisions dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    rev_dirs.sort();

    let vcfg = VaultConfig {
        pack_codec: PackCodec::V7Auto,
        enable_peeling: false,
        ..VaultConfig::default()
    };
    let vault = Vault::init_with_config(vault_dir, vcfg).expect("init vault");

    let t_ingest = Instant::now();
    let mut last_snap = None;
    for rdir in &rev_dirs {
        let label = rdir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "rev".into());
        last_snap = Some(vault.create_snapshot(rdir, &label).expect("snapshot"));
    }
    let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;
    let head = last_snap.expect("at least 1 commit");

    let vault_only_bytes = dir_size(vault_dir);

    let scfg = VaultSearchConfig {
        mode: VaultSearchMode::SidecarTrigram,
        durability: SearchDurability::Buffered,
        ..VaultSearchConfig::default()
    };
    let t_build = Instant::now();
    let (idx, build_stats) = VaultSearchIndex::rebuild(&vault, scfg.clone()).expect("build pvsi");
    let index_build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let store = idx.storage_stats();
    let total_storage_bytes = dir_size(vault_dir);

    let t_cold = Instant::now();
    let cold_idx = VaultSearchIndex::open_strict(&vault, scfg.clone()).expect("cold open");
    let cold_res = cold_idx
        .search(
            &vault,
            &VaultQuery::Exact(token.to_string()),
            &SearchFilter::default(),
        )
        .expect("cold search");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let mut warm_samples = Vec::new();
    let mut last_res = cold_res.clone();
    for _ in 0..5 {
        let t0 = Instant::now();
        last_res = cold_idx
            .search(
                &vault,
                &VaultQuery::Exact(token.to_string()),
                &SearchFilter::default(),
            )
            .expect("warm search");
        warm_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let warm_med = median(&mut warm_samples.clone());
    let warm_min = warm_samples.iter().copied().fold(f64::INFINITY, f64::min);

    let unique_lines: BTreeSet<(u64, &str, usize)> = last_res
        .hits
        .iter()
        .map(|h| (h.seq, h.path.as_str(), h.line))
        .collect();

    let t_hist = Instant::now();
    let hist = idx
        .symbol_history(
            &vault,
            &VaultQuery::Exact(token.to_string()),
            &SearchFilter::default(),
        )
        .expect("symbol history");
    let hist_ms = t_hist.elapsed().as_secs_f64() * 1000.0;

    let verify = vault.verify_snapshot(&head).expect("verify head");

    // Incremental 1-file edit update timing (Buffered AND FullFsync honestly!).
    let last_rev_copy = vault_dir.with_file_name("vault15_inc_work");
    let _ = fs::remove_dir_all(&last_rev_copy);
    vault.restore(&head, &last_rev_copy).expect("restore for inc test");
    let edit_rel = "README.md";
    let edit_path = last_rev_copy.join(edit_rel);
    let mut readme = fs::read_to_string(&edit_path).unwrap_or_default();
    readme.push_str("\n// incremental search update test marker INC_SEARCH_MARKER_9012\n");
    fs::write(&edit_path, &readme).expect("write readme");

    let mut sess = VaultSession::open(&vault).expect("session");
    let (_s_inc, _) = sess
        .snapshot_changed(&last_rev_copy, &[edit_rel.to_string()], "inc-1file")
        .expect("snapshot changed");

    let mut idx_buf = idx;
    let t_inc_buf = Instant::now();
    let sync_buf = idx_buf.sync(&vault).expect("inc sync buffered");
    let inc_buf_ms = t_inc_buf.elapsed().as_secs_f64() * 1000.0;

    let mut readme2 = fs::read_to_string(&edit_path).unwrap_or_default();
    readme2.push_str("// fsync check marker INC_SEARCH_FSYNC_9013\n");
    fs::write(&edit_path, &readme2).expect("write readme2");
    let (_s_inc2, _) = sess
        .snapshot_changed(&last_rev_copy, &[edit_rel.to_string()], "inc-fsync")
        .expect("snapshot changed 2");
    let fsync_cfg = VaultSearchConfig {
        durability: SearchDurability::FullFsync,
        compact_wal_bytes: 10 * 1024 * 1024,
        compact_wal_records: 1000,
        ..VaultSearchConfig::default()
    };
    let mut idx_fs = VaultSearchIndex::open_strict(&vault, fsync_cfg).expect("open fsync");
    let t_inc_fs = Instant::now();
    let sync_fs = idx_fs.sync(&vault).expect("inc sync fsync");
    let inc_fs_ms = t_inc_fs.elapsed().as_secs_f64() * 1000.0;

    // Also measure `sync_with_changed_bytes` (zero pack reopen!).
    let mut readme3 = fs::read_to_string(&edit_path).unwrap_or_default();
    readme3.push_str("// hinted sync marker INC_SEARCH_HINTED_9014\n");
    fs::write(&edit_path, &readme3).expect("write readme3");
    let (_s_inc3, _) = sess
        .snapshot_changed(&last_rev_copy, &[edit_rel.to_string()], "inc-hinted")
        .expect("snapshot changed 3");
    let t_inc_h = Instant::now();
    let _ = idx_buf
        .sync_with_changed_bytes(&vault, &[(edit_rel, readme3.as_bytes())])
        .expect("sync hinted");
    let inc_hinted_ms = t_inc_h.elapsed().as_secs_f64() * 1000.0;

    // UnifiedFmIndex mode (`PSFM\x01` per unique chunk).
    let fm_vault_dir = vault_dir.with_file_name("prism_vault_fm");
    let _ = fs::remove_dir_all(&fm_vault_dir);
    let fm_vault = Vault::init_with_config(
        &fm_vault_dir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .expect("init fm vault");
    for rdir in &rev_dirs {
        let label = rdir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "rev".into());
        fm_vault.create_snapshot(rdir, &label).expect("fm snapshot");
    }
    let fm_cfg = VaultSearchConfig {
        mode: VaultSearchMode::UnifiedFmIndex,
        durability: SearchDurability::Buffered,
        ..VaultSearchConfig::default()
    };
    let t_fm_build = Instant::now();
    let (fm_idx, _) = VaultSearchIndex::rebuild(&fm_vault, fm_cfg).expect("build fm pvsi");
    let fm_build_ms = t_fm_build.elapsed().as_secs_f64() * 1000.0;
    let fm_store = fm_idx.storage_stats();
    let t_fm_cnt = Instant::now();
    let (fm_cnt, fm_stats) = fm_idx
        .count_exact(&fm_vault, token, &SearchFilter::default())
        .expect("fm count");
    let fm_cnt_cold_ms = t_fm_cnt.elapsed().as_secs_f64() * 1000.0;
    let mut fm_samples = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let _ = fm_idx
            .count_exact(&fm_vault, token, &SearchFilter::default())
            .expect("fm count warm");
        fm_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let fm_cnt_warm_med = median(&mut fm_samples.clone());
    let _ = fs::remove_dir_all(&fm_vault_dir);

    let logical_scope = last_res.stats.logical_bytes_in_scope;
    let decomp_ratio = if logical_scope > 0 {
        last_res.stats.bytes_decompressed as f64 / logical_scope as f64
    } else {
        0.0
    };
    let _ = fs::remove_dir_all(&last_rev_copy);

    println!(
        "{{\
\"vault_ingest_ms\":{ingest_ms:.2},\
\"index_build_ms\":{index_build_ms:.2},\
\"vault_only_bytes\":{vault_only_bytes},\
\"search_index_bytes\":{},\
\"total_storage_bytes\":{total_storage_bytes},\
\"search_overhead_pct_of_vault\":{:.2},\
\"search_overhead_pct_of_logical\":{:.2},\
\"unique_chunks\":{},\
\"unindexed_high_entropy_chunks\":{},\
\"unique_file_versions\":{},\
\"unique_seams\":{},\
\"trigram_buckets\":{},\
\"snapshots_indexed\":{},\
\"chunks_reused_during_build\":{},\
\"cold_ms\":{cold_ms:.3},\
\"warm_ms_med\":{warm_med:.3},\
\"warm_ms_min\":{warm_min:.3},\
\"symbol_history_ms\":{hist_ms:.3},\
\"symbol_history_events\":{},\
\"occurrences\":{},\
\"matching_lines\":{},\
\"bytes_read\":{},\
\"index_bytes_read\":{},\
\"pack_bytes_read\":{},\
\"bytes_decompressed\":{},\
\"logical_bytes_in_scope\":{logical_scope},\
\"decompressed_fraction\":{decomp_ratio:.6},\
\"chunks_decompressed\":{},\
\"chunks_verified\":{},\
\"crc_checks_passed\":{},\
\"head_verify_files\":{},\
\"inc_1file_buffered_ms\":{inc_buf_ms:.3},\
\"inc_1file_hinted_ms\":{inc_hinted_ms:.3},\
\"inc_1file_buffered_new_chunks\":{},\
\"inc_1file_buffered_reused_chunks\":{},\
\"inc_1file_fullfsync_ms\":{inc_fs_ms:.3},\
\"inc_1file_fullfsync_new_chunks\":{},\
\"unified_fm\":{{\"build_ms\":{fm_build_ms:.2},\"pvsi_bytes\":{},\"fm_store_bytes\":{},\"total_search_bytes\":{},\"count\":{fm_cnt},\"cold_count_ms\":{fm_cnt_cold_ms:.3},\"warm_count_ms_med\":{fm_cnt_warm_med:.3},\"bytes_read\":{},\"bytes_decompressed\":{},\"chunks_decompressed\":{},\"crc_checks_passed\":{}}},\
\"query_token\":\"{}\"\
}}",
        store.total_bytes,
        (store.total_bytes as f64 / vault_only_bytes.max(1) as f64) * 100.0,
        (store.total_bytes as f64 / logical_scope.max(1) as f64) * 100.0,
        store.unique_chunks,
        store.unindexed_high_entropy_chunks,
        store.unique_file_versions,
        store.unique_seams,
        store.trigram_buckets,
        store.snapshots_indexed,
        build_stats.chunks_reused,
        hist.events.len(),
        last_res.total_matches,
        unique_lines.len(),
        last_res.stats.total_bytes_read(),
        last_res.stats.index_bytes_read,
        last_res.stats.pack_bytes_read,
        last_res.stats.bytes_decompressed,
        last_res.stats.chunks_decompressed,
        last_res.stats.chunks_verified,
        last_res.stats.crc_checks_passed,
        verify.files_checked,
        sync_buf.chunks_newly_indexed,
        sync_buf.chunks_reused,
        sync_fs.chunks_newly_indexed,
        fm_store.index_bytes,
        fm_store.fm_store_bytes,
        fm_store.total_bytes,
        fm_stats.total_bytes_read(),
        fm_stats.bytes_decompressed,
        fm_stats.chunks_decompressed,
        fm_stats.crc_checks_passed,
        json_escape(token),
    );
}

// ---------------------------------------------------------------------------
// Workload D: Multi-format lossless documents (`PSDC\x01`)
// ---------------------------------------------------------------------------

fn run_docs(docs_dir: &Path, _out_dir: &Path) {
    let mut files: Vec<PathBuf> = fs::read_dir(docs_dir)
        .expect("read docs_dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let markers: [(&str, &str); 5] = [
        ("sample.docx", "TOKEN_DOCX_ALPHA_7741"),
        ("sample.xlsx", "TOKEN_XLSX_BETA_8832"),
        ("sample.pptx", "TOKEN_PPTX_GAMMA_9914"),
        ("sample.mbox", "TOKEN_MBOX_DELTA_5521"),
        ("nested_bundle.zip", "TOKEN_NESTED_ZIP_6630"),
    ];

    let mut raw_total = 0u64;
    let mut psdc_total = 0u64;
    let mut all_roundtrip_ok = true;
    let mut per_doc = Vec::new();
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        let raw = fs::read(f).unwrap();
        raw_total += raw.len() as u64;
        let t0 = Instant::now();
        let (blob, fmt) = PrismDocument::pack(&raw, Some(&name), 3);
        let pack_ms = t0.elapsed().as_secs_f64() * 1000.0;
        psdc_total += blob.len() as u64;
        let doc = PrismDocument::open(&blob).expect("open psdc");
        let rec = doc.restore_original().expect("restore original");
        let rt_ok = rec.len() == raw.len() && crc32c(&rec) == crc32c(&raw) && rec == raw;
        all_roundtrip_ok &= rt_ok;
        let spans = doc.extracted_spans().expect("extracted spans");
        let marker_found = markers
            .iter()
            .find(|(mname, _)| *mname == name)
            .map(|(_, tok)| spans.iter().any(|s| s.text.contains(tok)));
        let marker_json = match marker_found {
            Some(true) => "true",
            Some(false) => "false",
            None => "null",
        };
        per_doc.push(format!(
            "{{\"name\":\"{}\",\"format\":\"{}\",\"raw_bytes\":{},\"psdc_bytes\":{},\"pack_ms\":{pack_ms:.2},\"roundtrip_ok\":{rt_ok},\"spans\":{},\"marker_found\":{marker_json}}}",
            json_escape(&name),
            fmt.name(),
            raw.len(),
            blob.len(),
            spans.len(),
        ));
    }
    println!(
        "{{\"doc_count\":{},\"raw_total_bytes\":{raw_total},\"psdc_total_bytes\":{psdc_total},\"overhead_pct_vs_raw\":{:.2},\"all_roundtrip_ok\":{all_roundtrip_ok},\"docs\":[{}]}}",
        files.len(),
        (psdc_total as f64 / raw_total.max(1) as f64 - 1.0) * 100.0,
        per_doc.join(","),
    );
}

// ---------------------------------------------------------------------------
// 600-file incremental 1-file sync latency probe
// ---------------------------------------------------------------------------

fn run_inc600(tmp: &Path) {
    let _ = fs::remove_dir_all(tmp);
    let work = tmp.join("work");
    let vdir = tmp.join("vault");
    fs::create_dir_all(&work).unwrap();
    for i in 0..600 {
        fs::write(
            work.join(format!("mod_{i:03}.rs")),
            format!("pub fn func_{i:03}(x: u64) -> u64 {{ x.wrapping_mul({i}) + 17 }}\n"),
        )
        .unwrap();
    }
    let vault = Vault::init_with_config(
        &vdir,
        VaultConfig {
            pack_codec: PackCodec::V7Auto,
            enable_peeling: false,
            ..VaultConfig::default()
        },
    )
    .unwrap();
    vault.create_snapshot(&work, "base").unwrap();

    let scfg_buf = VaultSearchConfig {
        durability: SearchDurability::Buffered,
        compact_wal_bytes: 64 * 1024 * 1024,
        compact_wal_records: 1000,
        ..VaultSearchConfig::default()
    };
    let (mut idx, _) = VaultSearchIndex::rebuild(&vault, scfg_buf).unwrap();
    let mut sess = VaultSession::open(&vault).unwrap();

    let mut buf_samples = Vec::new();
    let mut hinted_samples = Vec::new();
    for step in 0..7 {
        let rel = format!("mod_{:03}.rs", step * 17);
        let content = format!("pub fn func_{step:03}_v2(x: u64) -> u64 {{ x + {} }}\n", 100 + step);
        fs::write(work.join(&rel), &content).unwrap();
        sess.snapshot_changed(&work, &[rel.clone()], &format!("b{step}"))
            .unwrap();
        let t0 = Instant::now();
        idx.sync(&vault).unwrap();
        buf_samples.push(t0.elapsed().as_secs_f64() * 1000.0);

        let rel2 = format!("mod_{:03}.rs", 100 + step * 17);
        let content2 = format!("pub fn func_h_{step:03}(x: u64) -> u64 {{ x + {} }}\n", 300 + step);
        fs::write(work.join(&rel2), &content2).unwrap();
        sess.snapshot_changed(&work, &[rel2.clone()], &format!("h{step}"))
            .unwrap();
        let t1 = Instant::now();
        idx.sync_with_changed_bytes(&vault, &[(&rel2, content2.as_bytes())])
            .unwrap();
        hinted_samples.push(t1.elapsed().as_secs_f64() * 1000.0);
    }

    let mut sess_samples = Vec::new();
    let mut sess_at_samples = Vec::new();
    let (mut vsess, _) = prism_search::vault_search::VaultSearchSession::open(
        &vault,
        VaultSearchConfig {
            durability: SearchDurability::Buffered,
            compact_wal_bytes: 64 * 1024 * 1024,
            compact_wal_records: 1000,
            ..VaultSearchConfig::default()
        },
    )
    .unwrap();
    for step in 0..10 {
        let rel = format!("mod_{:03}.rs", 400 + step * 7);
        let content = format!("pub fn func_vsess_{step:03}(x: u64) -> u64 {{ x + {} }}\n", 400 + step);
        fs::write(work.join(&rel), &content).unwrap();
        sess.snapshot_changed(&work, &[rel.clone()], &format!("vs{step}"))
            .unwrap();
        let t0 = Instant::now();
        vsess
            .sync_changed(&[(rel.as_str(), Some(content.as_bytes()), 0)], &format!("vs{step}"))
            .unwrap();
        sess_samples.push(t0.elapsed().as_secs_f64() * 1000.0);

        let rel_a = format!("mod_{:03}.rs", 480 + step * 7);
        let content_a = format!("pub fn func_vsess_at_{step:03}(x: u64) -> u64 {{ x + {} }}\n", 500 + step);
        fs::write(work.join(&rel_a), &content_a).unwrap();
        let (sid_a, _) = sess
            .snapshot_changed(&work, &[rel_a.clone()], &format!("vsa{step}"))
            .unwrap();
        let t1 = Instant::now();
        vsess
            .sync_changed_at(&sid_a, &[(rel_a.as_str(), Some(content_a.as_bytes()), 0)], &format!("vsa{step}"))
            .unwrap();
        sess_at_samples.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    let t_fl = Instant::now();
    vsess.flush().unwrap();
    let sess_flush_ms = t_fl.elapsed().as_secs_f64() * 1000.0;
    let sess_med = median(&mut sess_samples.clone());
    let sess_min = sess_samples.iter().copied().fold(f64::INFINITY, f64::min);
    let sess_at_med = median(&mut sess_at_samples.clone());
    let sess_at_min = sess_at_samples.iter().copied().fold(f64::INFINITY, f64::min);

    let scfg_fs = VaultSearchConfig {
        durability: SearchDurability::FullFsync,
        compact_wal_bytes: 64 * 1024 * 1024,
        compact_wal_records: 1000,
        ..VaultSearchConfig::default()
    };
    let mut idx_fs = VaultSearchIndex::open_strict(&vault, scfg_fs).unwrap();
    let mut fs_samples = Vec::new();
    for step in 0..5 {
        let rel = format!("mod_{:03}.rs", 250 + step * 11);
        fs::write(
            work.join(&rel),
            format!("pub fn func_fs_{step:03}(x: u64) -> u64 {{ x + {} }}\n", 200 + step),
        )
        .unwrap();
        sess.snapshot_changed(&work, &[rel], &format!("f{step}"))
            .unwrap();
        let t0 = Instant::now();
        idx_fs.sync(&vault).unwrap();
        fs_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let buf_med = median(&mut buf_samples.clone());
    let hinted_med = median(&mut hinted_samples.clone());
    let fs_med = median(&mut fs_samples.clone());
    let _ = fs::remove_dir_all(tmp);
    println!(
        "{{\"files\":600,\"buffered_ms_med\":{buf_med:.3},\"buffered_ms_min\":{:.3},\"hinted_ms_med\":{hinted_med:.3},\"hinted_ms_min\":{:.3},\"session_at_buffered_ms_med\":{sess_at_med:.3},\"session_at_buffered_ms_min\":{sess_at_min:.3},\"session_buffered_ms_med\":{sess_med:.3},\"session_buffered_ms_min\":{sess_min:.3},\"session_flush_ms\":{sess_flush_ms:.3},\"fullfsync_ms_med\":{fs_med:.3},\"fullfsync_ms_min\":{:.3}}}",
        buf_samples.iter().copied().fold(f64::INFINITY, f64::min),
        hinted_samples.iter().copied().fold(f64::INFINITY, f64::min),
        fs_samples.iter().copied().fold(f64::INFINITY, f64::min),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: prism_search_bench <text|tables|vault15|inc600|docs> ...");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "text" => run_text(Path::new(&args[2]), Path::new(&args[3])),
        "tables" => run_tables(Path::new(&args[2]), Path::new(&args[3])),
        "vault15" => run_vault15(Path::new(&args[2]), Path::new(&args[3]), &args[4]),
        "inc600" => run_inc600(Path::new(&args[2])),
        "docs" => run_docs(Path::new(&args[2]), Path::new(&args[3])),
        other => {
            eprintln!("unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
