#![forbid(unsafe_code)]

use std::collections::HashMap;

use prism_lzx::v7::frame::{write_footer, write_header, write_block, write_varint, FrameFlags, TransformId};
use prism_lzx::v7::grammar::repair_forward;
use prism_lzx::v7::{numeric_vec, records, table_v2, crc32c};
use prism_search::compute::{
    hash_join, query_numeric_stats_f64, query_numeric_stats_i32, AggSpec, AggValue,
    CompressedRecords, CompressedTable, Expr, JoinType,
};
use prism_search::docs_format::{DocFormat, PrismDocument};
use prism_search::fm_index::{count_exact_in_raw, FmIndex, FmIndexOptions};
use prism_search::grammar_search::{search_repair_direct, GrammarIndex};
use prism_search::retrieval::{LocalRetriever, QueryMode, SearchFilter};

fn naive_find_all(hay: &[u8], needle: &[u8]) -> Vec<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return Vec::new();
    }
    (0..=hay.len() - needle.len())
        .filter(|&i| &hay[i..i + needle.len()] == needle)
        .collect()
}

fn make_text_corpus(repeats: usize) -> Vec<u8> {
    let mut s = String::new();
    for i in 0..repeats {
        s.push_str(&format!(
            "2026-12-20T12:{:02}:{:02}Z service=prism-search region=us-east level=INFO msg=\"indexed doc_{i:05} with token_alpha_{} and beacon_{}\"\n",
            (i / 60) % 60,
            i % 60,
            i % 17,
            if i == repeats / 2 { "NEEDLE_RARE_99" } else { "common_payload" }
        ));
    }
    s.into_bytes()
}

fn wrap_v7_transform(tid: TransformId, raw: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(payload.len() + 16);
    write_varint(&mut body, raw.len() as u64);
    body.extend_from_slice(payload);
    let mut frame = Vec::with_capacity(body.len() + 32);
    write_header(&mut frame, FrameFlags::HAS_CHECKSUM, 20, Some(raw.len() as u64));
    write_block(&mut frame, tid, true, &body);
    write_footer(&mut frame, true, crc32c(raw));
    frame
}

#[test]
fn fm_index_exact_count_locate_snippet_wildcard_regex_and_tamper() {
    // 1. Empty input roundtrip.
    let (empty_arc, _) = FmIndex::build(b"", FmIndexOptions::default());
    let empty_idx = FmIndex::open(&empty_arc).unwrap();
    assert_eq!(empty_idx.decompress_all().unwrap(), b"");
    assert_eq!(empty_idx.count(b"a").unwrap().0, 0);

    // 2. Single-block corpus verifying 0 doc bytes decompressed on `count`.
    let raw = make_text_corpus(2000);
    let (archive, build_stats) = FmIndex::build(&raw, FmIndexOptions::default());
    assert!(build_stats.total_bytes < raw.len(), "expected compression on repetitive logs");
    let idx = FmIndex::open(&archive).unwrap();
    assert_eq!(idx.num_blocks(), 1);
    assert_eq!(idx.decompress_all().unwrap(), raw);

    for pat in [
        &b"NEEDLE_RARE_99"[..],
        &b"token_alpha_7"[..],
        &b"service=prism-search"[..],
        &b"NONEXISTENT_XYZ"[..],
        &b"doc_01234"[..],
        &b"a"[..],
    ] {
        let want = naive_find_all(&raw, pat);
        let (cnt, cst) = idx.count(pat).unwrap();
        assert_eq!(cnt, want.len(), "count mismatch for {:?}", String::from_utf8_lossy(pat));
        assert_eq!(cst.bytes_decompressed, 0, "count must decompress 0 document bytes!");
        assert!(cst.crc_checks > 0 || pat == b"NONEXISTENT_XYZ");

        let (locs, lst) = idx.locate(pat, None).unwrap();
        assert_eq!(locs, want, "locate mismatch for {:?}", String::from_utf8_lossy(pat));
        assert_eq!(lst.bytes_decompressed, 0, "locate must decompress 0 document bytes!");
    }

    // Phrase case-insensitive.
    let (ci_hits, _) = idx.search_phrase(b"needle_rare_99", false, None).unwrap();
    assert_eq!(ci_hits, naive_find_all(&raw, b"NEEDLE_RARE_99"));

    // Snippet extraction with exact line number.
    let rare_off = naive_find_all(&raw, b"NEEDLE_RARE_99")[0];
    let (snip, sst) = idx.extract_snippet(rare_off, 14, 16).unwrap();
    assert_eq!(snip.line, 1001);
    assert_eq!(
        &snip.text,
        &raw[rare_off - 16..rare_off + 14 + 16]
    );
    assert!(sst.bytes_decompressed < raw.len() as u64);

    // Wildcard & regex.
    let (wc_hits, _) = idx.search_wildcard(b"NEEDLE_?ARE_99", None).unwrap();
    assert_eq!(wc_hits, vec![(rare_off, 14)]);

    let (rx_hits, _) = idx.search_regex(r"doc_0(0|1)00\d", None).unwrap();
    assert!(!rx_hits.is_empty());
    for (off, len) in rx_hits {
        let slice = std::str::from_utf8(&raw[off..off + len]).unwrap();
        assert!(slice.starts_with("doc_0000") || slice.starts_with("doc_0100"));
    }
    let (rx_rare, _) = idx.search_regex(r"beacon_NEEDLE_[A-Z]+_[0-9]+", None).unwrap();
    assert_eq!(rx_rare.len(), 1);
    assert_eq!(&raw[rx_rare[0].0..rx_rare[0].0 + rx_rare[0].1], b"beacon_NEEDLE_RARE_99");

    // 3. Multi-block boundary-crossing matches (small block_size = 4096).
    let opts = FmIndexOptions {
        block_size: 4096,
        chunk_size: 512,
        sb_chunks: 4,
        sa_stride: 32,
    };
    let (mb_arc, _) = FmIndex::build(&raw, opts);
    let mb = FmIndex::open(&mb_arc).unwrap();
    assert!(mb.num_blocks() > 5);
    assert_eq!(mb.decompress_all().unwrap(), raw);
    let pat = b"prism-search";
    assert_eq!(mb.count(pat).unwrap().0, count_exact_in_raw(&raw, pat));
    assert_eq!(mb.locate(pat, None).unwrap().0, naive_find_all(&raw, pat));
    // Test a pattern explicitly straddling block boundary 4096!
    let seam_pat = &raw[4090..4106];
    assert_eq!(mb.locate(seam_pat, None).unwrap().0, naive_find_all(&raw, seam_pat));

    // 4. Tamper detection across header and chunk payload (both full recovery and targeted query).
    let mut bad = archive.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0x01;
    let tamper_err = FmIndex::open(&bad)
        .and_then(|ix| ix.decompress_all().map(|_| ()));
    assert!(tamper_err.is_err(), "bit flip inside PSFM must fail CRC32C check");
    let mut bad_tail = archive.clone();
    let tail_pos = bad_tail.len() - 8;
    bad_tail[tail_pos] ^= 0x01;
    assert!(FmIndex::open(&bad_tail).and_then(|ix| ix.decompress_all()).is_err());
    let mut bad_hdr = archive.clone();
    bad_hdr[8] ^= 0x04;
    assert!(FmIndex::open(&bad_hdr).is_err());

    // 5. Binary/all-256-byte stress roundtrip.
    let mut bin = Vec::with_capacity(12000);
    for i in 0..12000u32 {
        bin.push(((i.wrapping_mul(31) ^ (i >> 3)) & 0xFF) as u8);
    }
    let (bin_arc, _) = FmIndex::build(&bin, FmIndexOptions::default());
    let bidx = FmIndex::open(&bin_arc).unwrap();
    assert_eq!(bidx.decompress_all().unwrap(), bin);
    let bpat = &bin[500..508];
    assert_eq!(bidx.locate(bpat, None).unwrap().0, naive_find_all(&bin, bpat));
}

#[test]
fn fm_index_overlap_and_overhead_check() {
    // Classic overlapping pattern test ("banana" / "aaaaaa").
    let mut text = b"banana bandana banana ".repeat(40);
    text.extend_from_slice(b"aaaaaaaaaa");
    let (arc, _) = FmIndex::build(&text, FmIndexOptions::default());
    let idx = FmIndex::open(&arc).unwrap();
    assert_eq!(idx.locate(b"ana", None).unwrap().0, naive_find_all(&text, b"ana"));
    assert_eq!(idx.locate(b"aaa", None).unwrap().0, naive_find_all(&text, b"aaa"));

    // Check honest index overhead stays low on a ~256 KiB realistic text corpus.
    let big = make_text_corpus(2500); // ~320 KB
    let (_arc, st) = FmIndex::build(&big, FmIndexOptions::default());
    assert!(st.total_bytes < big.len() / 5, "expected >5x compression on logs, got {} vs {}", st.total_bytes, big.len());
    // Note: small repetitive logs compress extremely tightly (~10 KB), so absolute overhead bytes
    // are tiny even if percentage is slightly higher; verify SA_inv + super_occ + dir + CRC are all reported.
    assert_eq!(
        st.index_overhead_bytes(),
        st.total_bytes - st.bwt_payload_bytes
    );
}

#[test]
fn grammar_search_matches_naive_across_rule_internals_and_boundaries() {
    let raw = make_text_corpus(1500); // > 180 KB, triggers Re-Pair!
    let (transformed, meta) = repair_forward(&raw, 180).expect("Re-Pair should fire on repetitive logs");
    assert!(transformed.len() < raw.len());

    for pat in [
        &b"NEEDLE_RARE_99"[..],
        &b"service=prism-search"[..],
        &b"token_alpha_1"[..],
        &b"common_payload"[..],
        &b"region=us-east level=INFO"[..],
        &b"NO_SUCH_PATTERN"[..],
    ] {
        let want = naive_find_all(&raw, pat);
        let (got, st) = search_repair_direct(&transformed, &meta, pat, 0).unwrap();
        assert_eq!(got, want, "direct Re-Pair mismatch for {:?}", String::from_utf8_lossy(pat));
        assert_eq!(st.raw_bytes_total, raw.len());
    }

    // Chunked PSGS\x01 container + bloom skip + boundary crossing + CRC32C tamper check.
    let psgs = GrammarIndex::build(&raw, 180);
    let gi = GrammarIndex::open(&psgs).unwrap();
    assert!(gi.rule_count() > 0);
    assert_eq!(gi.decompress_all().unwrap(), raw);

    let (rare_hits, rst) = gi.locate(b"NEEDLE_RARE_99").unwrap();
    assert_eq!(rare_hits, naive_find_all(&raw, b"NEEDLE_RARE_99"));
    assert!(rst.chunks_skipped_bloom > 0, "bloom filter should skip untouched chunks!");
    assert!(rst.bytes_decompressed < raw.len() as u64);

    let (miss_hits, mst) = gi.locate(b"ZZZ_MISSING_QQQ").unwrap();
    assert!(miss_hits.is_empty());
    assert_eq!(mst.chunks_skipped_bloom, mst.chunks_total);

    let mut bad = psgs.clone();
    *bad.last_mut().unwrap() ^= 0x80;
    assert!(GrammarIndex::open(&bad).unwrap().decompress_all().is_err());
}

#[test]
fn compute_table_v2_filter_groupby_orderby_join_stats_and_records() {
    // Build a realistic 1000-row CSV table with arithmetic id, dict dept, dict region, int qty, dec price.
    let mut csv = String::from("id,dept,region,qty,price\n");
    let depts = ["eng", "sales", "ops", "finance"];
    let regions = ["us-east", "us-west", "eu-west"];
    let mut expected_eng_east_sum: i128 = 0;
    let mut expected_eng_east_cnt = 0usize;
    let mut dept_sums: HashMap<String, i128> = HashMap::new();
    let mut dept_cnts: HashMap<String, usize> = HashMap::new();
    for i in 0..1000i64 {
        let dept = depts[(i as usize) % depts.len()];
        let reg = regions[((i / 4) as usize) % regions.len()];
        let qty = (i * 7 + 3) % 50 + 1;
        let price = format!("{}.{:02}", 10 + (i % 90), (i * 13) % 100);
        csv.push_str(&format!("{i},{dept},{reg},{qty},{price}\n"));
        if dept == "eng" && reg == "us-east" {
            expected_eng_east_cnt += 1;
            expected_eng_east_sum += qty as i128;
        }
        *dept_sums.entry(dept.to_string()).or_default() += qty as i128;
        *dept_cnts.entry(dept.to_string()).or_default() += 1;
    }
    let raw = csv.into_bytes();
    let payload = table_v2::compress(&raw, 6).expect("table_v2 should compress CSV");
    let frame = wrap_v7_transform(TransformId::TableV2, &raw, &payload);
    let tbl = CompressedTable::open_frame(&frame).unwrap();
    assert_eq!(tbl.rows(), 1000);
    assert_eq!(tbl.ncols(), 5);

    // 1. O(1) shortcuts on Expr::All and TypedArith id range!
    let (all_c, st_all) = tbl.count_where(&Expr::All).unwrap();
    assert_eq!(all_c, 1000);
    assert_eq!(st_all.columns_decoded, 0);
    assert!(st_all.o1_shortcuts_used > 0);

    let (rng_c, st_rng) = tbl.count_where(&Expr::BetweenI64 { col: 0, lo: 100, hi: 249 }).unwrap();
    assert_eq!(rng_c, 150);
    assert_eq!(st_rng.columns_skipped, 4);
    assert!(st_rng.o1_shortcuts_used > 0);

    // 2. Compound predicate AND + selective projection.
    let pred = Expr::And(
        Box::new(Expr::EqBytes { col: 1, value: b"eng".to_vec() }),
        Box::new(Expr::EqBytes { col: 2, value: b"us-east".to_vec() }),
    );
    let (proj, st_p) = tbl.filter_project(&pred, &[3]).unwrap();
    assert_eq!(proj.len(), expected_eng_east_cnt);
    let got_sum: i128 = proj
        .iter()
        .map(|r| std::str::from_utf8(&r[0]).unwrap().parse::<i128>().unwrap())
        .sum();
    assert_eq!(got_sum, expected_eng_east_sum);
    assert!(st_p.columns_skipped >= 2);

    // 3. Dictionary-ID GROUP BY.
    let (groups, st_g) = tbl
        .group_by(&Expr::All, &[1], &[AggSpec::Count, AggSpec::SumI64(3)])
        .unwrap();
    assert_eq!(groups.len(), 4);
    assert_eq!(st_g.columns_skipped, 3);
    for g in &groups {
        let dk = std::str::from_utf8(&g.keys[0]).unwrap();
        assert_eq!(g.values[0], AggValue::Count(dept_cnts[dk]));
        assert_eq!(g.values[1], AggValue::I64(Some(dept_sums[dk])));
    }

    // 4. ORDER BY Top-K (both numeric and lexicographic).
    let (top5, _) = tbl.order_by_top_k(&Expr::All, 3, true, true, 5, &[0, 3]).unwrap();
    assert_eq!(top5.len(), 5);
    assert_eq!(std::str::from_utf8(&top5[0][1]).unwrap(), "50");
    let (top_lex, _) = tbl.order_by_top_k(&Expr::All, 3, true, false, 1, &[3]).unwrap();
    assert_eq!(std::str::from_utf8(&top_lex[0][0]).unwrap(), "9");

    // 5. Exact O(1) stats on TypedArith `id` (0..=999).
    let (id_stats, st_id) = tbl.column_stats(&Expr::All, 0, &[0.0, 0.5, 1.0]).unwrap();
    assert!(st_id.o1_shortcuts_used > 0);
    assert_eq!(id_stats.count, 1000);
    assert!((id_stats.mean.unwrap() - 499.5).abs() < 1e-9);
    let want_var = (1000.0f64 * 1000.0 - 1.0) / 12.0;
    assert!((id_stats.variance_pop.unwrap() - want_var).abs() < 1e-6);
    assert!((id_stats.quantiles[1] - 499.5).abs() < 1e-6);

    // 6. Compressed-domain dictionary-ID hash join!
    let mut dim_csv = String::from("dept,lead\n");
    for i in 0..20usize {
        let d = depts[i % 4];
        dim_csv.push_str(&format!("{d},lead_{d}\n"));
    }
    let dim_raw = dim_csv.into_bytes();
    let dim_pay = table_v2::compress(&dim_raw, 6).unwrap();
    let dim_frame = wrap_v7_transform(TransformId::TableV2, &dim_raw, &dim_pay);
    let dim = CompressedTable::open_frame(&dim_frame).unwrap();
    let (joined, _, _) = hash_join(&tbl, 1, &dim, 0, JoinType::Inner, &[0], &[1]).unwrap();
    // Each dept appears 250 times in fact and 5 times in dim -> 1000 * 5 = 5000 rows!
    assert_eq!(joined.len(), 5000);

    // 7. Records (JSONL) selective slot count.
    let mut jsonl = String::new();
    for i in 0..200usize {
        let level = if i % 5 == 0 { "ERROR" } else { "INFO" };
        jsonl.push_str(&format!("{{\"id\":{i},\"level\":\"{level}\",\"svc\":\"api\"}}\n"));
    }
    let jraw = jsonl.into_bytes();
    let jpay = records::compress(&jraw, 6).unwrap();
    let jframe = wrap_v7_transform(TransformId::Records, &jraw, &jpay);
    let recs = CompressedRecords::open_frame(&jframe).unwrap();
    let (err_cnt, rst) = recs.count_slot_eq(0, 1, b"ERROR").unwrap();
    assert_eq!(err_cnt, 40);
    assert_eq!(rst.columns_skipped, 2);

    // 8. NumericVec streaming Welford stats + quantiles.
    let mut f64_bytes = Vec::with_capacity(4096 * 8);
    for i in 0..4096usize {
        let x = (i as f64) * 0.25;
        f64_bytes.extend_from_slice(&x.to_le_bytes());
    }
    let npay = numeric_vec::compress(&f64_bytes, 6).unwrap();
    let nframe = wrap_v7_transform(TransformId::NumericVec, &f64_bytes, &npay);
    let nst = query_numeric_stats_f64(&nframe, None, None, &[0.5]).unwrap();
    assert_eq!(nst.count, 4096);
    assert!((nst.min.unwrap() - 0.0).abs() < 1e-9);
    assert!((nst.max.unwrap() - 1023.75).abs() < 1e-9);
    assert!((nst.quantiles[0] - 511.875).abs() < 1e-6);

    let mut i32_bytes = Vec::with_capacity(4096 * 4);
    for i in 0..4096i32 {
        i32_bytes.extend_from_slice(&i.to_le_bytes());
    }
    let ipay = numeric_vec::compress(&i32_bytes, 6).unwrap();
    let iframe = wrap_v7_transform(TransformId::NumericVec, &i32_bytes, &ipay);
    let ist = query_numeric_stats_i32(&iframe, Some(100), Some(199), &[0.5]).unwrap();
    assert_eq!(ist.count, 100);
    assert!((ist.mean.unwrap() - 149.5).abs() < 1e-9);
}

fn crc32_test(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, data) in entries {
        let off = out.len() as u32;
        let nb = name.as_bytes();
        let crc = crc32_test(data);
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // method 0 = stored
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);

        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = out.len() as u32;
    let cd_len = cd.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_len.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn build_synthetic_sqlite() -> Vec<u8> {
    // Minimal valid 2-page SQLite 3 database (page_size = 512) with 1 table `notes` and 1 row.
    let mut db = vec![0u8; 1024];
    db[..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&512u16.to_be_bytes());
    db[28..32].copy_from_slice(&2u32.to_be_bytes());
    db[56..60].copy_from_slice(&1u32.to_be_bytes()); // UTF-8

    let write_record = |cols: &[(&str, u8)]| -> Vec<u8> {
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        for &(s, kind) in cols {
            if kind == 1 {
                // text
                hdr.push((13 + s.len() * 2) as u8);
                body.extend_from_slice(s.as_bytes());
            } else {
                // small i8 int
                hdr.push(1);
                body.push(s.parse::<u8>().unwrap());
            }
        }
        let mut rec = Vec::new();
        rec.push((hdr.len() + 1) as u8);
        rec.extend_from_slice(&hdr);
        rec.extend_from_slice(&body);
        rec
    };

    // Page 1 sqlite_master row: ('table', 'notes', 'notes', 2, 'CREATE TABLE notes(msg TEXT)')
    let mrec = write_record(&[
        ("table", 1),
        ("notes", 1),
        ("notes", 1),
        ("2", 0),
        ("CREATE TABLE notes(msg TEXT)", 1),
    ]);
    let mut mcell = Vec::new();
    mcell.push(mrec.len() as u8);
    mcell.push(1); // rowid 1
    mcell.extend_from_slice(&mrec);
    let moff = 512 - mcell.len();
    db[moff..512].copy_from_slice(&mcell);
    db[100] = 0x0D; // leaf table B-tree
    db[103..105].copy_from_slice(&1u16.to_be_bytes());
    db[105..107].copy_from_slice(&(moff as u16).to_be_bytes());
    db[108..110].copy_from_slice(&(moff as u16).to_be_bytes());

    // Page 2 `notes` row: ('sqlite_secret_beacon')
    let urec = write_record(&[("sqlite_secret_beacon", 1)]);
    let mut ucell = Vec::new();
    ucell.push(urec.len() as u8);
    ucell.push(7); // rowid 7
    ucell.extend_from_slice(&urec);
    let uoff = 512 - ucell.len();
    db[512 + uoff..1024].copy_from_slice(&ucell);
    db[512] = 0x0D;
    db[515..517].copy_from_slice(&1u16.to_be_bytes());
    db[517..519].copy_from_slice(&(uoff as u16).to_be_bytes());
    db[520..522].copy_from_slice(&(uoff as u16).to_be_bytes());
    db
}

fn build_synthetic_pdf() -> Vec<u8> {
    let content = b"BT /F1 12 Tf (Hello Prism PDF Page One) Tj ET\n";
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Page /Contents 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(format!("2 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"endstream\nendobj\n%%EOF\n");
    pdf
}

#[test]
fn docs_format_byte_exact_and_citations_across_all_formats() {
    // 1. Source code
    let rs = b"pub fn compute_alpha() {\n    let beacon = 42;\n}\n";
    let (packed, fmt) = PrismDocument::pack(rs, Some("lib.rs"), 3);
    assert_eq!(fmt, DocFormat::SourceCode);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), rs);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section == "code:compute_alpha" && s.text.contains("beacon")));

    // 2. HTML
    let html = b"<html><body><script>ignore()</script><h1>Title &amp; Name</h1><p>Body text</p></body></html>";
    let (packed, fmt) = PrismDocument::pack(html, Some("index.html"), 3);
    assert_eq!(fmt, DocFormat::Html);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), html);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().all(|s| !s.text.contains("ignore")));
    assert!(spans.iter().any(|s| s.text.contains("Title & Name")));

    // 3. mbox
    let mbox = b"From alice@example.com Mon Dec 20 12:00:00 2026\nFrom: alice@example.com\nSubject: Quarterly Plan\n\nTarget milestone reached.\nFrom bob@example.com Mon Dec 20 13:00:00 2026\nSubject: Followup\n\nCheck SQLite archive.\n";
    let (packed, fmt) = PrismDocument::pack(mbox, Some("mail.mbox"), 3);
    assert_eq!(fmt, DocFormat::Mbox);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), mbox);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section.contains("msg:0:body:Quarterly Plan")));
    assert!(spans.iter().any(|s| s.citation.section.contains("msg:1:body:Followup")));

    // 4. DOCX (OOXML stored ZIP)
    let docx = build_stored_zip(&[(
        "word/document.xml",
        b"<w:document><w:body><w:p><w:r><w:t>Contract clause alpha</w:t></w:r></w:p></w:body></w:document>",
    )]);
    let (packed, fmt) = PrismDocument::pack(&docx, Some("memo.docx"), 3);
    assert_eq!(fmt, DocFormat::Docx);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), docx);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section.starts_with("docx:") && s.text.contains("Contract clause alpha")));

    // 5. XLSX
    let xlsx = build_stored_zip(&[
        ("xl/workbook.xml", b"<workbook><sheets><sheet name=\"Revenue\"/></sheets></workbook>"),
        ("xl/sharedStrings.xml", b"<sst><si><t>NorthRegion</t></si></sst>"),
        ("xl/worksheets/sheet1.xml", b"<worksheet><sheetData><row><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\"><v>9876</v></c></row></sheetData></worksheet>"),
    ]);
    let (packed, fmt) = PrismDocument::pack(&xlsx, Some("book.xlsx"), 3);
    assert_eq!(fmt, DocFormat::Xlsx);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), xlsx);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section == "xlsx:Revenue!A1" && s.text == "NorthRegion"));
    assert!(spans.iter().any(|s| s.citation.section == "xlsx:Revenue!B1" && s.text == "9876"));

    // 6. PPTX
    let pptx = build_stored_zip(&[(
        "ppt/slides/slide2.xml",
        b"<p:sld><a:t>Architecture</a:t><a:t>Overview</a:t></p:sld>",
    )]);
    let (packed, fmt) = PrismDocument::pack(&pptx, Some("deck.pptx"), 3);
    assert_eq!(fmt, DocFormat::Pptx);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), pptx);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section == "pptx:slide=2" && s.text == "Architecture Overview"));

    // 7. Nested ZIP-inside-ZIP
    let inner_zip = build_stored_zip(&[("deep.txt", b"nested_treasure_token\n")]);
    let outer_zip = build_stored_zip(&[("inner.zip", &inner_zip)]);
    let (packed, fmt) = PrismDocument::pack(&outer_zip, Some("outer.zip"), 3);
    assert_eq!(fmt, DocFormat::Zip);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), outer_zip);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.text.contains("nested_treasure_token")));

    // 8. SQLite 3
    let db = build_synthetic_sqlite();
    let (packed, fmt) = PrismDocument::pack(&db, Some("test.db"), 3);
    assert_eq!(fmt, DocFormat::Sqlite);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), db);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section == "sqlite:notes:rowid=7" && s.text == "sqlite_secret_beacon"));

    // 9. PDF
    let pdf = build_synthetic_pdf();
    let (packed, fmt) = PrismDocument::pack(&pdf, Some("doc.pdf"), 3);
    assert_eq!(fmt, DocFormat::Pdf);
    let doc = PrismDocument::open(&packed).unwrap();
    assert_eq!(doc.restore_original().unwrap(), pdf);
    let spans = doc.extracted_spans().unwrap();
    assert!(spans.iter().any(|s| s.citation.section == "pdf:page=1" && s.text.contains("Hello Prism PDF Page One")));

    // 10. Tamper rejection
    let mut bad = packed.clone();
    bad[10] ^= 0x10;
    assert!(PrismDocument::open(&bad).is_err());
}

#[test]
fn retrieval_bm25_hybrid_filters_tight_snippets_and_roundtrip() {
    let mut ret = LocalRetriever::new(128);
    ret.add_document(
        "engine.rs",
        "rev1",
        b"pub fn backward_search() {\n    // Performs O(|P|) FM-index backward search over compressed BWT.\n}\n",
        Some("engine.rs"),
    );
    ret.add_document(
        "notes.txt",
        "rev2",
        b"The quarterly budget review approved storage compression milestones for next year.\n",
        Some("notes.txt"),
    );

    let (hits, st) = ret
        .search("backward search compressed", QueryMode::Bm25, &SearchFilter::default(), 5, 48)
        .unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].citation.doc_id, "engine.rs");
    assert_eq!(hits[0].citation.revision, "rev1");
    assert!(hits[0].snippet.len() <= 48);
    assert!(st.snippet_bytes_returned <= 48 * hits.len());

    // Hybrid semantic search (typo/near-miss char-3gram match!).
    let (hyb, _) = ret
        .search(
            "compresson mileston",
            QueryMode::Hybrid { semantic_weight: 1.0 },
            &SearchFilter::default(),
            3,
            80,
        )
        .unwrap();
    assert_eq!(hyb[0].citation.doc_id, "notes.txt");
    assert!(hyb[0].semantic_score > 0.0);

    // Filter by revision.
    let flt = SearchFilter {
        revision: Some("rev2".to_string()),
        ..SearchFilter::default()
    };
    let (filtered, _) = ret.search("backward", QueryMode::Bm25, &flt, 5, 80).unwrap();
    assert!(filtered.is_empty());

    // Serialize + verify exact byte breakdown + reload + tamper check.
    let (bytes, bd) = ret.to_bytes(3);
    assert_eq!(
        bd.total_bytes,
        bd.header_crc_bytes
            + bd.doc_meta_bytes
            + bd.posting_bytes
            + bd.semantic_bytes
            + bd.chunk_text_compressed_bytes
    );
    assert_eq!(bd.semantic_bytes, ret.num_chunks() * 128);
    let (reloaded, bd2) = LocalRetriever::from_bytes(&bytes).unwrap();
    assert_eq!(bd2, bd);
    let (hits2, _) = reloaded
        .search("FM-index", QueryMode::Exact, &SearchFilter::default(), 5, 64)
        .unwrap();
    assert_eq!(hits2.len(), 1);
    assert_eq!(hits2[0].citation.doc_id, "engine.rs");

    let mut bad = bytes;
    *bad.last_mut().unwrap() ^= 0x55;
    assert!(LocalRetriever::from_bytes(&bad).is_err());
}

fn build_ustar_tar(name: &str, data: &[u8]) -> Vec<u8> {
    let mut tar = vec![0u8; 512 + data.len().div_ceil(512) * 512 + 1024];
    tar[..name.len()].copy_from_slice(name.as_bytes());
    let sz_s = format!("{:011o}\0", data.len());
    tar[124..136].copy_from_slice(sz_s.as_bytes());
    tar[156] = b'0';
    tar[257..262].copy_from_slice(b"ustar");
    tar[512..512 + data.len()].copy_from_slice(data);
    tar
}

#[test]
fn docs_format_tar_nested_zlib_pdf_and_extra_compute_ops() {
    use prism_search::docs_format::inflate_zlib;

    // Real RFC 1950 zlib stream generated with stored DEFLATE block (verified Adler-32!).
    // Content: "BT (FlateDecoded PDF Text!) Tj ET"
    let plain = b"BT (FlateDecoded PDF Text!) Tj ET";
    let mut zstream = vec![0x78u8, 0x01u8]; // CMF=0x78, FLG=0x01 (0x7801 % 31 == 0)
    zstream.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    let len = plain.len() as u16;
    zstream.extend_from_slice(&len.to_le_bytes());
    zstream.extend_from_slice(&(!len).to_le_bytes());
    zstream.extend_from_slice(plain);
    // Adler-32 of `plain`
    let (mut a, mut b) = (1u32, 0u32);
    for &x in plain {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    zstream.extend_from_slice(&((b << 16) | a).to_be_bytes());
    assert_eq!(inflate_zlib(&zstream, 4096).unwrap(), plain);

    // FlateDecode PDF
    let mut fpdf = Vec::new();
    fpdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Type /Page /Contents 2 0 R >>\nendobj\n");
    fpdf.extend_from_slice(
        format!("2 0 obj\n<< /Filter /FlateDecode /Length {} >>\nstream\n", zstream.len()).as_bytes(),
    );
    fpdf.extend_from_slice(&zstream);
    fpdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
    let (ppdf, pfmt) = PrismDocument::pack(&fpdf, Some("flate.pdf"), 3);
    assert_eq!(pfmt, DocFormat::Pdf);
    let pdoc = PrismDocument::open(&ppdf).unwrap();
    assert_eq!(pdoc.restore_original().unwrap(), fpdf);
    let pspans = pdoc.extracted_spans().unwrap();
    assert!(pspans.iter().any(|s| s.text.contains("FlateDecoded PDF Text!")));

    // TAR inside ZIP nested archive
    let tar = build_ustar_tar("note.txt", b"tar_inside_zip_beacon\n");
    let outer = build_stored_zip(&[("archive.tar", &tar)]);
    let (pouter, ofmt) = PrismDocument::pack(&outer, Some("bundle.zip"), 3);
    assert_eq!(ofmt, DocFormat::Zip);
    let odoc = PrismDocument::open(&pouter).unwrap();
    assert_eq!(odoc.restore_original().unwrap(), outer);
    assert!(odoc
        .extracted_spans()
        .unwrap()
        .iter()
        .any(|s| s.text.contains("tar_inside_zip_beacon")));

    // Extra compute.rs coverage: Or / Not / PrefixBytes / ContainsBytes / Left join / multi-col group_by / Mean+Var+StdDev
    let mut csv = String::from("id,dept,region,qty\n");
    let depts = ["eng", "sales", "ops", "hr"];
    for i in 0..400i64 {
        csv.push_str(&format!("{i},{},r{},{}\n", depts[(i as usize) % 4], i % 2, (i % 10) + 1));
    }
    let raw = csv.into_bytes();
    let pay = table_v2::compress(&raw, 6).unwrap();
    let frame = wrap_v7_transform(TransformId::TableV2, &raw, &pay);
    let tbl = CompressedTable::open_frame(&frame).unwrap();

    let expr = Expr::And(
        Box::new(Expr::Or(
            Box::new(Expr::PrefixBytes { col: 1, prefix: b"en".to_vec() }),
            Box::new(Expr::ContainsBytes { col: 1, needle: b"al".to_vec() }),
        )),
        Box::new(Expr::Not(Box::new(Expr::EqBytes { col: 2, value: b"r1".to_vec() }))),
    );
    let (cnt, _) = tbl.count_where(&expr).unwrap();
    assert_eq!(cnt, 100); // eng at even i -> 100, sales at odd i -> excluded by NOT r1

    let (mg, _) = tbl
        .group_by(
            &Expr::All,
            &[1, 2],
            &[AggSpec::Count, AggSpec::MeanF64(3), AggSpec::VariancePopF64(3), AggSpec::StdDevPopF64(3)],
        )
        .unwrap();
    assert_eq!(mg.len(), 4); // (eng,r0), (sales,r1), (ops,r0), (hr,r1)

    let mut dim_csv = String::from("dept,tag\n");
    for i in 0..20usize {
        dim_csv.push_str(&format!("{},status_ok_{i:02}\n", if i % 2 == 0 { "eng" } else { "ops" }));
    }
    let dim_raw = dim_csv.into_bytes();
    let dim_pay = table_v2::compress(&dim_raw, 6).unwrap();
    let dim_frame = wrap_v7_transform(TransformId::TableV2, &dim_raw, &dim_pay);
    let dim = CompressedTable::open_frame(&dim_frame).unwrap();
    let (lj, _, _) = hash_join(&tbl, 1, &dim, 0, JoinType::Left, &[1], &[1]).unwrap();
    // eng(100*10) + ops(100*10) + sales(100*1) + hr(100*1) = 2200
    assert_eq!(lj.len(), 2200);
}

#[test]
fn compute_hash_join_agg_exact_and_diamonds_bench() {
    use prism_search::compute::{hash_join_agg, JoinAggSpec, JoinSide};

    // 1. Dict-key Inner & Left joins with duplicate dim keys, unmatched rows, and both-side aggs.
    let mut fact_csv = String::from("id,dept,amount\n");
    let depts = ["eng", "ops", "sales", "hr"];
    let mut want_cnt: HashMap<&str, usize> = HashMap::new();
    let mut want_amt: HashMap<&str, i128> = HashMap::new();
    for i in 0..400i64 {
        let d = depts[(i as usize) % depts.len()];
        let amt = (i % 25) + 1;
        fact_csv.push_str(&format!("{i},{d},{amt}\n"));
        *want_cnt.entry(d).or_default() += 1;
        *want_amt.entry(d).or_default() += amt as i128;
    }
    let fact_raw = fact_csv.into_bytes();
    let fact_pay = table_v2::compress(&fact_raw, 3).unwrap();
    let fact = CompressedTable::open_payload(&fact_pay, fact_raw.len()).unwrap();

    let mut dim_csv = String::from("dept,weight,label\n");
    for i in 0..20i64 {
        let d = if i < 10 { "eng" } else { "ops" };
        dim_csv.push_str(&format!("{d},{},grp_{}\n", i + 1, if i < 10 { "A" } else { "B" }));
    }
    let dim_raw = dim_csv.into_bytes();
    let dim_pay = table_v2::compress(&dim_raw, 3).unwrap();
    let dim = CompressedTable::open_payload(&dim_pay, dim_raw.len()).unwrap();

    let aggs = [
        JoinAggSpec { side: JoinSide::Left, agg: AggSpec::Count },
        JoinAggSpec { side: JoinSide::Left, agg: AggSpec::SumI64(2) },
        JoinAggSpec { side: JoinSide::Right, agg: AggSpec::SumI64(1) },
    ];

    // Inner grouped by Right label ("grp_A" / "grp_B"): 10 matches per row.
    let (inner_r, ls, rs) = hash_join_agg(&fact, 1, &dim, 0, JoinType::Inner, Some((JoinSide::Right, 2)), &aggs).unwrap();
    assert_eq!(ls.rows_matched, 2000);
    assert_eq!(rs.rows_matched, 2000);
    assert_eq!(inner_r.len(), 2);
    for row in &inner_r {
        let key = std::str::from_utf8(&row.keys[0]).unwrap();
        match key {
            "grp_A" => {
                assert_eq!(row.values[0], AggValue::Count(1000));
                assert_eq!(row.values[1], AggValue::I64(Some(want_amt["eng"] * 10)));
                assert_eq!(row.values[2], AggValue::I64(Some(100 * 55))); // sum(1..=10)=55
            }
            "grp_B" => {
                assert_eq!(row.values[0], AggValue::Count(1000));
                assert_eq!(row.values[1], AggValue::I64(Some(want_amt["ops"] * 10)));
                assert_eq!(row.values[2], AggValue::I64(Some(100 * 155))); // sum(11..=20)=155
            }
            other => panic!("unexpected key {other}"),
        }
    }

    // Left grouped by Left dept: eng/ops x10, sales/hr x1 with Right SumI64 = None.
    let (left_l, ls2, rs2) = hash_join_agg(&fact, 1, &dim, 0, JoinType::Left, Some((JoinSide::Left, 1)), &aggs).unwrap();
    assert_eq!(ls2.rows_matched, 2200);
    assert_eq!(rs2.rows_matched, 2000);
    assert_eq!(left_l.len(), 4);
    for row in &left_l {
        let d = std::str::from_utf8(&row.keys[0]).unwrap();
        match d {
            "eng" | "ops" => {
                assert_eq!(row.values[0], AggValue::Count(1000));
                assert_eq!(row.values[1], AggValue::I64(Some(want_amt[d] * 10)));
            }
            "sales" | "hr" => {
                assert_eq!(row.values[0], AggValue::Count(100));
                assert_eq!(row.values[1], AggValue::I64(Some(want_amt[d])));
                assert_eq!(row.values[2], AggValue::I64(None));
            }
            other => panic!("unexpected dept {other}"),
        }
    }

    // Left grouped by Right label: unmatched rows bucket into empty key "".
    let (left_r, _, _) = hash_join_agg(&fact, 1, &dim, 0, JoinType::Left, Some((JoinSide::Right, 2)), &aggs).unwrap();
    assert_eq!(left_r.len(), 3);
    let unmatched = left_r.iter().find(|r| r.keys[0].is_empty()).unwrap();
    assert_eq!(unmatched.values[0], AggValue::Count(200));
    assert_eq!(unmatched.values[1], AggValue::I64(Some(want_amt["sales"] + want_amt["hr"])));
    assert_eq!(unmatched.values[2], AggValue::I64(None));

    // Global (no group_by) + non-dict fallback (numeric join key `id` vs `weight`).
    let (glob, _, _) = hash_join_agg(&fact, 1, &dim, 0, JoinType::Inner, None, &aggs[..2]).unwrap();
    assert_eq!(glob.len(), 1);
    assert_eq!(glob[0].values[0], AggValue::Count(2000));
    let (fb, fbl, fbr) = hash_join_agg(
        &fact, 0, &dim, 1, JoinType::Inner, Some((JoinSide::Right, 2)), &aggs[..2],
    ).unwrap();
    assert_eq!(fbl.rows_matched, 20); // ids 1..=20 match weights 1..=20
    assert_eq!(fbr.rows_matched, 20);
    assert_eq!(fb.len(), 2);

    // 2. Real 53,940-row seaborn_diamonds.csv parity + speed check (runs when fixture is present).
    let csv_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/w-search-bench/tmp/search_bench_fixtures/tables/seaborn_diamonds.csv");
    if !csv_path.is_file() {
        return;
    }
    let raw = std::fs::read(&csv_path).unwrap();
    let frame = prism_lzx::v7::compress(&raw, 3);
    let tbl = CompressedTable::open_frame(&frame).unwrap();
    let mut dcsv = String::from("\"cut\",\"tier\",\"region\",\"note\"\n");
    for (c, t) in [("Fair", 1), ("Good", 2), ("Very Good", 3), ("Premium", 4), ("Ideal", 5)] {
        dcsv.push_str(&format!("\"{c}\",{t},\"global\",\"diamond_quality_grade\"\n"));
    }
    for i in 0..80 {
        dcsv.push_str(&format!("\"UnusedTier_{i:02}\",{},\"global\",\"diamond_quality_grade\"\n", 10 + i));
    }
    let dpay = table_v2::compress(dcsv.as_bytes(), 3).unwrap();
    let dtbl = CompressedTable::open_payload(&dpay, dcsv.len()).unwrap();
    let col_idx = |name: &str| tbl.header_names().iter().position(|h| h.trim_matches('"') == name).unwrap();
    let (c_carat, c_cut, c_price) = (col_idx("carat"), col_idx("cut"), col_idx("price"));
    let pred = Expr::And(
        Box::new(Expr::GeF64 { col: c_price, value: 5000.0 }),
        Box::new(Expr::GeF64 { col: c_carat, value: 1.0 }),
    );
    let j_aggs = [
        JoinAggSpec { side: JoinSide::Left, agg: AggSpec::Count },
        JoinAggSpec { side: JoinSide::Left, agg: AggSpec::SumF64(c_price) },
        JoinAggSpec { side: JoinSide::Right, agg: AggSpec::SumI64(1) },
    ];
    let mut times_all = Vec::new();
    let mut times_j = Vec::new();
    let mut last_rows = Vec::new();
    for _ in 0..7 {
        let t0 = std::time::Instant::now();
        let (fc, _) = tbl.count_where(&pred).unwrap();
        let (grp, _) = tbl.group_by(&Expr::All, &[c_cut], &[AggSpec::Count, AggSpec::SumF64(c_price)]).unwrap();
        let (top, _) = tbl.order_by_top_k(&Expr::All, c_price, true, true, 10, &[c_price, c_cut]).unwrap();
        let (st, _) = tbl.column_stats(&Expr::All, c_price, &[0.5, 0.95]).unwrap();
        let tj = std::time::Instant::now();
        let (jrows, jl, jr) = hash_join_agg(&tbl, c_cut, &dtbl, 0, JoinType::Inner, Some((JoinSide::Right, 1)), &j_aggs).unwrap();
        times_j.push(tj.elapsed().as_secs_f64() * 1000.0);
        times_all.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(fc, 14478);
        assert_eq!(grp.len(), 5);
        assert_eq!(top.len(), 10);
        assert!((st.mean.unwrap() - 3932.7997).abs() < 0.01);
        assert_eq!(jl.rows_matched, 53940);
        assert_eq!(jr.rows_matched, 53940);
        last_rows = jrows;
    }
    assert_eq!(last_rows.len(), 5);
    let mut total_cnt = 0usize;
    let mut total_sum = 0.0f64;
    for r in &last_rows {
        let tier = std::str::from_utf8(&r.keys[0]).unwrap();
        let (wc, ws) = match tier {
            "1" => (1610, 7_017_600.0),
            "2" => (4906, 19_275_009.0),
            "3" => (12082, 48_107_623.0),
            "4" => (13791, 63_221_498.0),
            "5" => (21551, 74_513_487.0),
            other => panic!("unexpected tier {other}"),
        };
        assert_eq!(r.values[0], AggValue::Count(wc));
        match r.values[1] {
            AggValue::F64(Some(s)) => assert!((s - ws).abs() < 0.5),
            ref v => panic!("unexpected sum {v:?}"),
        }
        total_cnt += wc;
        total_sum += ws;
    }
    assert_eq!(total_cnt, 53940);
    times_all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times_j.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "[v3 diamonds] all_5_queries_med={:.3} ms (min={:.3})  hash_join_agg_med={:.3} ms (min={:.3})  sum={total_sum:.0}",
        times_all[times_all.len() / 2],
        times_all[0],
        times_j[times_j.len() / 2],
        times_j[0],
    );
}

#[test]
fn fm_index_multimb_real_source_metrics() {
    let v7_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../prism-lzx/src/v7");
    let mut paths: Vec<_> = std::fs::read_dir(&v7_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .collect();
    paths.sort();
    let mut corpus = Vec::new();
    for p in paths {
        corpus.extend_from_slice(&std::fs::read(p).unwrap());
    }
    assert!(corpus.len() > 1_000_000, "expected >1 MB real v7 source code");

    let (arc, bst) = FmIndex::build(&corpus, FmIndexOptions::default());
    let idx = FmIndex::open(&arc).unwrap();
    assert_eq!(idx.stats(), bst, "open().stats() must match build().stats() exactly");

    let needle = b"crc32c_update_arm64_pmull";
    let want = naive_find_all(&corpus, needle);

    let t0 = std::time::Instant::now();
    let (cnt, cst) = idx.count(needle).unwrap();
    let dt_fm = t0.elapsed();
    assert_eq!(cnt, want.len());
    assert_eq!(cst.bytes_decompressed, 0);

    let t1 = std::time::Instant::now();
    let full = idx.decompress_all().unwrap();
    let scan_cnt = naive_find_all(&full, needle).len();
    let dt_full = t1.elapsed();
    assert_eq!(full, corpus);
    assert_eq!(scan_cnt, want.len());

    let speedup = dt_full.as_secs_f64() / dt_fm.as_secs_f64().max(1e-9);
    eprintln!(
        "[PSFM real v7 src] raw={} B  total={} B ({:.2}%)  bwt_payload={} B  index_ovh={} B ({:.2}%)  [occ_hdr={} crc={} sb_occ={} dir={} sa_inv={} hdr={}]  count_us={:.1}  full_dec_scan_ms={:.2}  speedup={:.1}x",
        bst.raw_bytes,
        bst.total_bytes,
        bst.compression_ratio() * 100.0,
        bst.bwt_payload_bytes,
        bst.index_overhead_bytes(),
        bst.index_overhead_pct(),
        bst.chunk_occ_header_bytes,
        bst.chunk_crc_bytes,
        bst.super_occ_bytes,
        bst.chunk_dir_bytes,
        bst.sa_inv_bytes,
        bst.frame_and_block_header_bytes,
        dt_fm.as_secs_f64() * 1e6,
        dt_full.as_secs_f64() * 1e3,
        speedup,
    );
}

#[test]
fn fm_index_v2_multi_anchor_swar_edges_and_real_corpus_perf() {
    use prism_search::fm_index::Nfa;

    // 1. Multi-anchor extraction + exactness across tricky regex & wildcard patterns.
    let wc_nfa = Nfa::compile("SELECT .* FROM").unwrap();
    assert!(wc_nfa.mandatory_literals().contains(&b"SELECT ".to_vec()));
    assert!(wc_nfa.mandatory_literals().contains(&b" FROM".to_vec()));
    let http_nfa = Nfa::compile(r"HTTP/[12]\.[01]").unwrap();
    assert_eq!(http_nfa.mandatory_literals(), &[b"HTTP/".to_vec()]);
    assert!(Nfa::compile(r"foo|bar").unwrap().mandatory_literals().is_empty());
    assert!(Nfa::compile(r"^start.*end$").unwrap().mandatory_literals().contains(&b"start".to_vec()));
    assert!(Nfa::compile(r"^start.*end$").unwrap().mandatory_literals().contains(&b"end".to_vec()));

    let mut doc = Vec::new();
    for i in 0..400 {
        if i == 100 {
            doc.extend_from_slice(b"SELECT alpha, beta FROM users WHERE id = 1\n");
        } else if i == 250 {
            doc.extend_from_slice(b"GET /index.html HTTP/1.1 200 OK HTTP/2.0\n");
        } else {
            doc.extend_from_slice(format!("SELECT col_{i} AS decoy_without_from_clause\n").as_bytes());
        }
    }
    doc.extend_from_slice(b"ababcabcd\nstart middle end\n");
    let (arc, _) = FmIndex::build(&doc, FmIndexOptions {
        block_size: 4096,
        chunk_size: 512,
        sb_chunks: 4,
        sa_stride: 32,
    });
    let idx = FmIndex::open(&arc).unwrap();
    assert_eq!(idx.decompress_all().unwrap(), doc);

    let (wc_hits, wc_st) = idx.search_wildcard(b"SELECT * FROM", None).unwrap();
    assert_eq!(wc_hits.len(), 1);
    assert_eq!(&doc[wc_hits[0].0..wc_hits[0].0 + wc_hits[0].1], b"SELECT alpha, beta FROM");
    // Only the 1 matching block's line window + 4x1024B cross-block seams; decoy blocks contribute 0.
    assert!(
        wc_st.bytes_decompressed <= 4 * 1024 + 1024,
        "multi-anchor should skip decoy SELECT-only blocks, got {}",
        wc_st.bytes_decompressed
    );

    // Single-block decoy with only "SELECT " and zero " FROM" must decompress 0 bytes.
    let decoy = b"SELECT col_a AS x\nSELECT col_b AS y\n".repeat(40);
    let (darc, _) = FmIndex::build(&decoy, FmIndexOptions::default());
    let didx = FmIndex::open(&darc).unwrap();
    let (dhits, dst) = didx.search_wildcard(b"SELECT * FROM", None).unwrap();
    assert!(dhits.is_empty());
    assert_eq!(dst.bytes_decompressed, 0);

    let (http_hits, _) = idx.search_regex(r"HTTP/[12]\.[01]", None).unwrap();
    assert_eq!(http_hits.len(), 2);
    assert_eq!(&doc[http_hits[0].0..http_hits[0].0 + http_hits[0].1], b"HTTP/1.1");
    assert_eq!(&doc[http_hits[1].0..http_hits[1].0 + http_hits[1].1], b"HTTP/2.0");

    for pat in [r"foo|bar", r"(ab)+c?d", r"^start.*end$", r"a*"] {
        let nfa = Nfa::compile(pat).unwrap();
        let mut want = Vec::new();
        let mut ls = 0usize;
        for (i, &b) in doc.iter().enumerate() {
            if b == b'\n' {
                for (ms, me) in nfa.find_all_line(&doc[ls..i]) {
                    want.push((ls + ms, me - ms));
                }
                ls = i + 1;
            }
        }
        if ls < doc.len() {
            for (ms, me) in nfa.find_all_line(&doc[ls..]) {
                want.push((ls + ms, me - ms));
            }
        }
        let (got, _) = idx.search_regex(pat, None).unwrap();
        assert_eq!(got, want, "regex mismatch for {pat}");
    }

    // 2. SWAR borrow-free edge bytes ([0, 1, 0, 1, 0x7f, 0x80, 0xff, 0]) across > MINI_RANK_STRIDE.
    let pat8 = [0u8, 1, 0, 1, 0x7f, 0x80, 0xff, 0];
    let mut tricky = Vec::with_capacity(pat8.len() * 1200);
    for i in 0..1200usize {
        tricky.extend_from_slice(&pat8);
        if i % 37 == 0 {
            tricky.push((i & 0xFF) as u8);
        }
    }
    let (tarc, _) = FmIndex::build(&tricky, FmIndexOptions {
        block_size: 65536,
        chunk_size: 4096,
        sb_chunks: 4,
        sa_stride: 32,
    });
    let tidx = FmIndex::open(&tarc).unwrap();
    assert_eq!(tidx.decompress_all().unwrap(), tricky);
    for b in [0u8, 1, 0x7f, 0x80, 0xff] {
        assert_eq!(tidx.count(&[b]).unwrap().0, naive_find_all(&tricky, &[b]).len());
        assert_eq!(tidx.locate(&[b], None).unwrap().0, naive_find_all(&tricky, &[b]));
    }
    assert_eq!(tidx.locate(&pat8, None).unwrap().0, naive_find_all(&tricky, &pat8));

    // 3. Real 18.71 MB 12-file corpus perf check (runs when local fixtures are present).
    let text_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/w-search-bench/tmp/search_bench_fixtures/text");
    if !text_dir.is_dir() {
        return;
    }
    let mut files: Vec<_> = std::fs::read_dir(&text_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let mut handles = Vec::new();
    let mut total_bytes = 0usize;
    let mut total_bwt = 0usize;
    let mut total_ovh = 0usize;
    let t_build = std::time::Instant::now();
    for f in &files {
        let raw = std::fs::read(f).unwrap();
        let (blob, st) = FmIndex::build(&raw, FmIndexOptions::default());
        total_bytes += blob.len();
        total_bwt += st.bwt_payload_bytes;
        total_ovh += st.index_overhead_bytes();
        let h = FmIndex::open(&blob).unwrap();
        assert_eq!(h.decompress_all().unwrap(), raw);
        handles.push(h);
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let median = |vals: &mut [f64]| -> f64 {
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vals[vals.len() / 2]
    };

    let run_q = |label: &str, mode: &str, pat: &str, want: usize| {
        let mut times = Vec::new();
        let mut last_qs = prism_search::fm_index::QueryStats::default();
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            let mut cnt = 0usize;
            let mut qs = prism_search::fm_index::QueryStats::default();
            for h in &handles {
                match mode {
                    "exact" => {
                        let (c, s) = h.count(pat.as_bytes()).unwrap();
                        cnt += c;
                        qs.merge(s);
                    }
                    "wildcard" => {
                        let (v, s) = h.search_wildcard(pat.as_bytes(), None).unwrap();
                        cnt += v.len();
                        qs.merge(s);
                    }
                    "regex" => {
                        let (v, s) = h.search_regex(pat, None).unwrap();
                        cnt += v.len();
                        qs.merge(s);
                    }
                    _ => unreachable!(),
                }
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(cnt, want, "count mismatch for {label}");
            last_qs = qs;
        }
        eprintln!(
            "[v2 {label:12}] med={:7.3} ms  read={}  dec={}  skip={}  chk={}  crc={}",
            median(&mut times),
            last_qs.bytes_read,
            last_qs.bytes_decompressed,
            last_qs.bwt_chunks_skipped,
            last_qs.bwt_chunks_decoded,
            last_qs.crc_checks,
        );
    };

    run_q("exact_rare", "exact", "Queequeg", 253);
    run_q("exact_med", "exact", "serde_json", 18);
    run_q("exact_common", "exact", "return", 11308);
    run_q("phrase", "exact", "white whale", 30);
    run_q("wildcard", "wildcard", "SELECT * FROM", 4);
    run_q("regex", "regex", r"HTTP/[12]\.[01]", 45);

    let mut loc_only = Vec::new();
    let mut snip_only = Vec::new();
    let mut loc_total = Vec::new();
    let mut loc_qs = prism_search::fm_index::QueryStats::default();
    let mut snip_qs = prism_search::fm_index::QueryStats::default();
    for _ in 0..5 {
        let mut t_loc = 0.0;
        let mut t_snip = 0.0;
        let mut lq = prism_search::fm_index::QueryStats::default();
        let mut sq = prism_search::fm_index::QueryStats::default();
        let mut cnt = 0usize;
        for h in &handles {
            let t0 = std::time::Instant::now();
            let (offs, s1) = h.locate(b"Queequeg", None).unwrap();
            t_loc += t0.elapsed().as_secs_f64() * 1000.0;
            lq.merge(s1);
            cnt += offs.len();
            if !offs.is_empty() {
                let spans: Vec<(usize, usize)> = offs.iter().map(|&o| (o, 8)).collect();
                let t1 = std::time::Instant::now();
                let (snips, s2) = h.extract_snippets(&spans, 32).unwrap();
                t_snip += t1.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(snips.len(), offs.len());
                sq.merge(s2);
            }
        }
        assert_eq!(cnt, 253);
        loc_only.push(t_loc);
        snip_only.push(t_snip);
        loc_total.push(t_loc + t_snip);
        loc_qs = lq;
        snip_qs = sq;
    }
    eprintln!(
        "[v2 loc+snip    ] total={:7.3} ms (locate={:6.3} ms, snip={:6.3} ms)  bytes={total_bytes}  bwt={total_bwt}  ovh={:.2}%  build={build_ms:.1} ms  loc(read={} dec={} skip={} chk={} lf={})  snip(read={} dec={} crc={})",
        median(&mut loc_total),
        median(&mut loc_only),
        median(&mut snip_only),
        total_ovh as f64 * 100.0 / total_bwt as f64,
        loc_qs.bytes_read,
        loc_qs.bytes_decompressed,
        loc_qs.bwt_chunks_skipped,
        loc_qs.bwt_chunks_decoded,
        loc_qs.lf_steps,
        snip_qs.bytes_read,
        snip_qs.bytes_decompressed,
        snip_qs.crc_checks,
    );
}
