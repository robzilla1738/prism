#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use prism_search::compute::{AggSpec, AggValue, CompressedTable, ComputeStats, Expr};
use prism_search::docs_format::PrismDocument;
use prism_search::fm_index::{FmIndex, FmIndexOptions, QueryStats};
use prism_search::vault_search::{
    HistoryChangeKind, SearchFilter, VaultQuery, VaultSearchConfig, VaultSearchIndex,
    VaultSearchMode, VaultSearchStats,
};

use crate::compare::json_escape;
use crate::vault_cmd::{load_key_file, open_existing_vault_keyed, resolve_snapshot_id};
use crate::{data_error, flag_value, split_flag_value, usage_error};

pub fn run_search(args: &[String]) {
    let Some(sub) = args.first() else {
        usage_error("search requires a subcommand: index, count, locate, vault, compute, or doc");
    };
    let rest = &args[1..];
    match sub.as_str() {
        "index" => cmd_index(rest),
        "count" => cmd_count(rest),
        "locate" => cmd_locate(rest),
        "vault" => cmd_vault(rest),
        "compute" => cmd_compute(rest),
        "doc" => cmd_doc(rest),
        other => usage_error(&format!("unknown search subcommand: {other}")),
    }
}

fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| data_error(&format!("failed to read {}: {e}", path.display())))
}

fn write_bytes(path: &Path, data: &[u8]) {
    fs::write(path, data)
        .unwrap_or_else(|e| data_error(&format!("failed to write {}: {e}", path.display())));
}

fn open_psfm(path: &Path) -> FmIndex {
    let raw = read_bytes(path);
    FmIndex::open(&raw)
        .unwrap_or_else(|e| data_error(&format!("failed to open {}: {e}", path.display())))
}

fn parse_usize_flag(name: &str, raw: &str) -> usize {
    raw.parse()
        .unwrap_or_else(|_| usage_error(&format!("{name} must be a non-negative integer")))
}

fn no_inline_flag(name: &str, inline: Option<&str>) {
    if inline.is_some() {
        usage_error(&format!("{name} does not take a value"));
    }
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", json_escape(s))
}

fn json_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x}"),
        _ => "null".to_string(),
    }
}

fn json_query_stats(s: &QueryStats) -> String {
    format!(
        "{{\"bytes_read\":{},\"bytes_decompressed\":{},\"bwt_chunks_skipped\":{},\"bwt_chunks_decoded\":{},\"lf_steps\":{},\"boundary_bytes_checked\":{},\"crc_checks\":{}}}",
        s.bytes_read,
        s.bytes_decompressed,
        s.bwt_chunks_skipped,
        s.bwt_chunks_decoded,
        s.lf_steps,
        s.boundary_bytes_checked,
        s.crc_checks,
    )
}

fn json_compute_stats(s: &ComputeStats) -> String {
    format!(
        "{{\"columns_total\":{},\"columns_decoded\":{},\"columns_skipped\":{},\"compressed_bytes_total\":{},\"compressed_bytes_read\":{},\"o1_shortcuts_used\":{},\"rows_scanned\":{},\"rows_matched\":{}}}",
        s.columns_total,
        s.columns_decoded,
        s.columns_skipped,
        s.compressed_bytes_total,
        s.compressed_bytes_read,
        s.o1_shortcuts_used,
        s.rows_scanned,
        s.rows_matched,
    )
}

fn json_vault_stats(s: &VaultSearchStats) -> String {
    format!(
        "{{\"index_bytes_read\":{},\"pack_bytes_read\":{},\"bytes_decompressed\":{},\"logical_bytes_in_scope\":{},\"candidate_chunks\":{},\"candidate_seams\":{},\"chunks_decompressed\":{},\"chunks_verified\":{},\"peeled_files_scanned\":{},\"crc_checks_passed\":{},\"used_full_chunk_fallback\":{}}}",
        s.index_bytes_read,
        s.pack_bytes_read,
        s.bytes_decompressed,
        s.logical_bytes_in_scope,
        s.candidate_chunks,
        s.candidate_seams,
        s.chunks_decompressed,
        s.chunks_verified,
        s.peeled_files_scanned,
        s.crc_checks_passed,
        s.used_full_chunk_fallback,
    )
}

fn lossy_single_line(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn cmd_index(args: &[String]) {
    let mut pos = Vec::new();
    let mut block_kb: Option<usize> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--block-kb" => {
                let v = flag_value(args, i, name, inline);
                let kb = parse_usize_flag(name, &v);
                if !(1..=4096).contains(&kb) {
                    usage_error("--block-kb must be between 1 and 4096");
                }
                block_kb = Some(kb);
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search index: {f}")),
            _ => pos.push(args[i].as_str()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        usage_error("search index expects <input> <output.psfm>");
    }
    let input = read_bytes(Path::new(pos[0]));
    let mut opts = FmIndexOptions::default();
    if let Some(kb) = block_kb {
        opts.block_size = kb * 1024;
    }
    let (blob, stats) = FmIndex::build(&input, opts);
    write_bytes(Path::new(pos[1]), &blob);
    if json {
        println!(
            "{{\"raw_bytes\":{},\"total_bytes\":{},\"bwt_payload_bytes\":{},\"index_overhead_bytes\":{},\"index_overhead_pct\":{:.4},\"compression_ratio\":{:.6},\"num_blocks\":{}}}",
            stats.raw_bytes,
            stats.total_bytes,
            stats.bwt_payload_bytes,
            stats.index_overhead_bytes(),
            stats.index_overhead_pct(),
            stats.compression_ratio(),
            stats.num_blocks,
        );
    } else {
        println!(
            "indexed {} -> {} ({} B -> {} B, {:.2}% overhead, {} blocks)",
            pos[0],
            pos[1],
            stats.raw_bytes,
            stats.total_bytes,
            stats.index_overhead_pct(),
            stats.num_blocks,
        );
    }
}

enum CountMode {
    Exact,
    Phrase,
    Wildcard,
    Regex,
}

fn cmd_count(args: &[String]) {
    let mut pos = Vec::new();
    let mut mode = CountMode::Exact;
    let mut json = false;
    for arg in args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--phrase" => {
                no_inline_flag(name, inline);
                mode = CountMode::Phrase;
            }
            "--wildcard" => {
                no_inline_flag(name, inline);
                mode = CountMode::Wildcard;
            }
            "--regex" => {
                no_inline_flag(name, inline);
                mode = CountMode::Regex;
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search count: {f}")),
            _ => pos.push(arg.as_str()),
        }
    }
    if pos.len() != 2 {
        usage_error("search count expects <file.psfm> <pattern>");
    }
    let idx = open_psfm(Path::new(pos[0]));
    let pat = pos[1];
    let (count, stats, mode_name) = match mode {
        CountMode::Exact => {
            let (c, st) = idx.count(pat.as_bytes()).unwrap_or_else(|e| data_error(&e));
            (c, st, "exact")
        }
        CountMode::Phrase => {
            let (hits, st) = idx
                .search_phrase(pat.as_bytes(), true, None)
                .unwrap_or_else(|e| data_error(&e));
            (hits.len(), st, "phrase")
        }
        CountMode::Wildcard => {
            let (hits, st) = idx
                .search_wildcard(pat.as_bytes(), None)
                .unwrap_or_else(|e| data_error(&e));
            (hits.len(), st, "wildcard")
        }
        CountMode::Regex => {
            let (hits, st) = idx
                .search_regex(pat, None)
                .unwrap_or_else(|e| data_error(&e));
            (hits.len(), st, "regex")
        }
    };
    if json {
        println!(
            "{{\"mode\":{},\"pattern\":{},\"count\":{},\"stats\":{}}}",
            json_str(mode_name),
            json_str(pat),
            count,
            json_query_stats(&stats),
        );
    } else {
        println!("{count}");
    }
}

fn cmd_locate(args: &[String]) {
    let mut pos = Vec::new();
    let mut context = 32usize;
    let mut limit: Option<usize> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--context" => {
                let v = flag_value(args, i, name, inline);
                context = parse_usize_flag(name, &v);
                if inline.is_none() {
                    i += 1;
                }
            }
            "--limit" => {
                let v = flag_value(args, i, name, inline);
                limit = Some(parse_usize_flag(name, &v));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search locate: {f}")),
            _ => pos.push(args[i].as_str()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        usage_error("search locate expects <file.psfm> <pattern>");
    }
    let idx = open_psfm(Path::new(pos[0]));
    let pat = pos[1];
    let (offsets, mut stats) = idx
        .locate(pat.as_bytes(), limit)
        .unwrap_or_else(|e| data_error(&e));
    let matches: Vec<(usize, usize)> = offsets.iter().map(|&o| (o, pat.len())).collect();
    let (snippets, s_stats) = idx
        .extract_snippets(&matches, context)
        .unwrap_or_else(|e| data_error(&e));
    stats.merge(s_stats);
    if json {
        let items: Vec<String> = snippets
            .iter()
            .map(|sn| {
                format!(
                    "{{\"offset\":{},\"match_len\":{},\"line\":{},\"snippet_start\":{},\"text\":{}}}",
                    sn.match_offset,
                    sn.match_len,
                    sn.line,
                    sn.snippet_start,
                    json_str(&String::from_utf8_lossy(&sn.text)),
                )
            })
            .collect();
        println!(
            "{{\"pattern\":{},\"count\":{},\"matches\":[{}],\"stats\":{}}}",
            json_str(pat),
            snippets.len(),
            items.join(","),
            json_query_stats(&stats),
        );
    } else {
        for sn in &snippets {
            println!(
                "{}:{}: {}",
                sn.line,
                sn.match_offset,
                lossy_single_line(&sn.text)
            );
        }
    }
}

fn cmd_vault(args: &[String]) {
    let mut pos = Vec::new();
    let mut mode = VaultSearchMode::SidecarTrigram;
    let mut rev = "all".to_string();
    let mut history = false;
    let mut key_file: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--mode" => {
                let v = flag_value(args, i, name, inline);
                mode = match v.as_str() {
                    "trigram" => VaultSearchMode::SidecarTrigram,
                    "fm" => VaultSearchMode::UnifiedFmIndex,
                    other => usage_error(&format!("--mode must be trigram or fm (got {other})")),
                };
                if inline.is_none() {
                    i += 1;
                }
            }
            "--rev" => {
                rev = flag_value(args, i, name, inline);
                if inline.is_none() {
                    i += 1;
                }
            }
            "--history" => {
                no_inline_flag(name, inline);
                history = true;
            }
            "--key-file" => {
                key_file = Some(PathBuf::from(flag_value(args, i, name, inline)));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search vault: {f}")),
            _ => pos.push(args[i].as_str()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        usage_error("search vault expects <vault_dir> <query>");
    }
    let key = load_key_file(key_file.as_deref());
    let vault = open_existing_vault_keyed(Path::new(pos[0]), key);
    let mut cfg = VaultSearchConfig::default();
    cfg.mode = mode;
    let (index, _) = VaultSearchIndex::open_or_sync(&vault, cfg)
        .unwrap_or_else(|e| data_error(&format!("failed to open vault search index: {e}")));
    let mut filter = SearchFilter::default();
    if !rev.eq_ignore_ascii_case("all") {
        filter.snapshot_id = Some(resolve_snapshot_id(&vault, &rev));
    }
    let query = VaultQuery::Exact(pos[1].to_string());
    if history {
        let res = index
            .symbol_history(&vault, &query, &filter)
            .unwrap_or_else(|e| data_error(&format!("symbol_history failed: {e}")));
        if json {
            let items: Vec<String> = res
                .events
                .iter()
                .map(|ev| {
                    let change = match ev.change {
                        HistoryChangeKind::Added => "added",
                        HistoryChangeKind::Modified => "modified",
                        HistoryChangeKind::Removed => "removed",
                    };
                    format!(
                        "{{\"snapshot_id\":{},\"seq\":{},\"label\":{},\"path\":{},\"change\":{},\"prev_count\":{},\"new_count\":{}}}",
                        json_str(ev.snapshot_id.as_str()),
                        ev.seq,
                        json_str(&ev.label),
                        json_str(&ev.path),
                        json_str(change),
                        ev.prev_count,
                        ev.new_count,
                    )
                })
                .collect();
            println!(
                "{{\"query\":{},\"events\":[{}],\"stats\":{}}}",
                json_str(pos[1]),
                items.join(","),
                json_vault_stats(&res.stats),
            );
        } else {
            for ev in &res.events {
                let change = match ev.change {
                    HistoryChangeKind::Added => "added",
                    HistoryChangeKind::Modified => "modified",
                    HistoryChangeKind::Removed => "removed",
                };
                println!(
                    "seq={} {} {} {} ({}->{})",
                    ev.seq, change, ev.path, ev.label, ev.prev_count, ev.new_count
                );
            }
        }
        return;
    }

    let res = index
        .search(&vault, &query, &filter)
        .unwrap_or_else(|e| data_error(&format!("vault search failed: {e}")));
    if json {
        let items: Vec<String> = res
            .hits
            .iter()
            .map(|h| {
                format!(
                    "{{\"snapshot_id\":{},\"seq\":{},\"label\":{},\"path\":{},\"line\":{},\"column\":{},\"byte_offset\":{},\"match_len\":{},\"snippet\":{}}}",
                    json_str(h.snapshot_id.as_str()),
                    h.seq,
                    json_str(&h.label),
                    json_str(&h.path),
                    h.line,
                    h.column,
                    h.byte_offset,
                    h.match_len,
                    json_str(&h.snippet),
                )
            })
            .collect();
        println!(
            "{{\"query\":{},\"total_matches\":{},\"hits\":[{}],\"stats\":{}}}",
            json_str(pos[1]),
            res.total_matches,
            items.join(","),
            json_vault_stats(&res.stats),
        );
    } else {
        for h in &res.hits {
            println!(
                "seq={} {}:{}: {}",
                h.seq,
                h.path,
                h.line,
                lossy_single_line(h.snippet.as_bytes())
            );
        }
    }
}

fn resolve_col(table: &CompressedTable<'_>, spec: &str) -> usize {
    if let Some(idx) = table.header_names().iter().position(|n| n == spec) {
        return idx;
    }
    match spec.parse::<usize>() {
        Ok(i) if i < table.ncols() => i,
        _ => data_error(&format!("unknown column: {spec}")),
    }
}

fn parse_agg(table: &CompressedTable<'_>, spec: &str) -> AggSpec {
    if spec == "count" {
        return AggSpec::Count;
    }
    let Some((op, col_spec)) = spec.split_once(':') else {
        usage_error(&format!("--agg must be count or op:col (got {spec})"));
    };
    let col = resolve_col(table, col_spec);
    match op {
        "sum_i64" => AggSpec::SumI64(col),
        "min_i64" => AggSpec::MinI64(col),
        "max_i64" => AggSpec::MaxI64(col),
        "sum_f64" => AggSpec::SumF64(col),
        "mean_f64" => AggSpec::MeanF64(col),
        "min_f64" => AggSpec::MinF64(col),
        "max_f64" => AggSpec::MaxF64(col),
        "var_pop_f64" => AggSpec::VariancePopF64(col),
        "stddev_pop_f64" => AggSpec::StdDevPopF64(col),
        other => usage_error(&format!("unknown aggregate op: {other}")),
    }
}

fn json_agg_value(v: &AggValue) -> String {
    match v {
        AggValue::Count(n) => format!("{n}"),
        AggValue::I64(Some(x)) => format!("{x}"),
        AggValue::I64(None) => "null".to_string(),
        AggValue::F64(x) => json_f64(*x),
    }
}

fn text_agg_value(v: &AggValue) -> String {
    match v {
        AggValue::Count(n) => format!("{n}"),
        AggValue::I64(Some(x)) => format!("{x}"),
        AggValue::I64(None) => "null".to_string(),
        AggValue::F64(Some(x)) if x.is_finite() => format!("{x}"),
        AggValue::F64(_) => "null".to_string(),
    }
}

fn cmd_compute(args: &[String]) {
    let mut pos = Vec::new();
    let mut do_count = false;
    let mut group_by: Option<String> = None;
    let mut aggs: Vec<String> = Vec::new();
    let mut top_k: Option<String> = None;
    let mut numeric = false;
    let mut stats_col: Option<String> = None;
    let mut where_spec: Option<String> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--count" => {
                no_inline_flag(name, inline);
                do_count = true;
            }
            "--group-by" => {
                group_by = Some(flag_value(args, i, name, inline));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--agg" => {
                aggs.push(flag_value(args, i, name, inline));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--top-k" => {
                top_k = Some(flag_value(args, i, name, inline));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--num" => {
                no_inline_flag(name, inline);
                numeric = true;
            }
            "--stats" => {
                stats_col = Some(flag_value(args, i, name, inline));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--where" => {
                where_spec = Some(flag_value(args, i, name, inline));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search compute: {f}")),
            _ => pos.push(args[i].as_str()),
        }
        i += 1;
    }
    if pos.len() != 1 {
        usage_error("search compute expects <file.pzs>");
    }
    let ops_selected =
        (do_count as usize) + (group_by.is_some() as usize) + (top_k.is_some() as usize) + (stats_col.is_some() as usize);
    if ops_selected != 1 {
        usage_error("search compute requires exactly one of --count, --group-by, --top-k, or --stats");
    }
    let raw = read_bytes(Path::new(pos[0]));
    let table = CompressedTable::open_frame(&raw)
        .unwrap_or_else(|e| data_error(&format!("failed to open table frame: {e}")));
    let expr = match where_spec.as_deref() {
        None => Expr::All,
        Some(spec) => {
            let Some((col_spec, val)) = spec.split_once('=') else {
                usage_error("--where must be col=val");
            };
            Expr::EqBytes {
                col: resolve_col(&table, col_spec),
                value: val.as_bytes().to_vec(),
            }
        }
    };

    if do_count {
        let (count, stats) = table.count_where(&expr).unwrap_or_else(|e| data_error(&e));
        if json {
            println!("{{\"count\":{count},\"stats\":{}}}", json_compute_stats(&stats));
        } else {
            println!("{count}");
        }
        return;
    }
    if let Some(gb) = group_by.as_deref() {
        let key_cols: Vec<usize> = gb.split(',').map(|s| resolve_col(&table, s.trim())).collect();
        let agg_specs: Vec<AggSpec> = if aggs.is_empty() {
            vec![AggSpec::Count]
        } else {
            aggs.iter().map(|s| parse_agg(&table, s)).collect()
        };
        let (rows, stats) = table
            .group_by(&expr, &key_cols, &agg_specs)
            .unwrap_or_else(|e| data_error(&e));
        if json {
            let items: Vec<String> = rows
                .iter()
                .map(|r| {
                    let keys: Vec<String> = r
                        .keys
                        .iter()
                        .map(|k| json_str(&String::from_utf8_lossy(k)))
                        .collect();
                    let vals: Vec<String> = r.values.iter().map(json_agg_value).collect();
                    format!("{{\"keys\":[{}],\"values\":[{}]}}", keys.join(","), vals.join(","))
                })
                .collect();
            println!("{{\"rows\":[{}],\"stats\":{}}}", items.join(","), json_compute_stats(&stats));
        } else {
            for r in &rows {
                let keys: Vec<String> = r.keys.iter().map(|k| lossy_single_line(k)).collect();
                let vals: Vec<String> = r.values.iter().map(text_agg_value).collect();
                println!("{}\t{}", keys.join(","), vals.join("\t"));
            }
        }
        return;
    }
    if let Some(spec) = top_k.as_deref() {
        let Some((n_str, col_spec)) = spec.split_once(':') else {
            usage_error("--top-k must be N:col");
        };
        let limit = parse_usize_flag("--top-k", n_str);
        let sort_col = resolve_col(&table, col_spec);
        let proj: Vec<usize> = (0..table.ncols()).collect();
        let (rows, stats) = table
            .order_by_top_k(&expr, sort_col, true, numeric, limit, &proj)
            .unwrap_or_else(|e| data_error(&e));
        if json {
            let items: Vec<String> = rows
                .iter()
                .map(|r| {
                    let cols: Vec<String> = r
                        .iter()
                        .map(|c| json_str(&String::from_utf8_lossy(c)))
                        .collect();
                    format!("[{}]", cols.join(","))
                })
                .collect();
            println!("{{\"rows\":[{}],\"stats\":{}}}", items.join(","), json_compute_stats(&stats));
        } else {
            for r in &rows {
                let cols: Vec<String> = r.iter().map(|c| lossy_single_line(c)).collect();
                println!("{}", cols.join("\t"));
            }
        }
        return;
    }
    let col = resolve_col(&table, stats_col.as_deref().unwrap());
    let (cs, stats) = table
        .column_stats(&expr, col, &[0.5, 0.95])
        .unwrap_or_else(|e| data_error(&e));
    if json {
        println!(
            "{{\"count\":{},\"null_count\":{},\"sum\":{:.6},\"mean\":{},\"stddev_pop\":{},\"min\":{},\"max\":{},\"p50\":{},\"p95\":{},\"stats\":{}}}",
            cs.count,
            cs.null_count,
            cs.sum,
            json_f64(cs.mean),
            json_f64(cs.stddev_pop),
            json_f64(cs.min),
            json_f64(cs.max),
            json_f64(cs.quantiles.first().copied()),
            json_f64(cs.quantiles.get(1).copied()),
            json_compute_stats(&stats),
        );
    } else {
        println!(
            "count={} null={} sum={} mean={} min={} max={}",
            cs.count,
            cs.null_count,
            cs.sum,
            json_f64(cs.mean),
            json_f64(cs.min),
            json_f64(cs.max),
        );
    }
}

fn cmd_doc(args: &[String]) {
    let Some(sub) = args.first() else {
        usage_error("search doc requires pack, info, spans, or restore");
    };
    let rest = &args[1..];
    match sub.as_str() {
        "pack" => cmd_doc_pack(rest),
        "info" | "spans" | "restore" => cmd_doc_read(sub, rest),
        other => usage_error(&format!("unknown search doc subcommand: {other}")),
    }
}

fn cmd_doc_pack(args: &[String]) {
    let mut pos = Vec::new();
    let mut level: u8 = 3;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--level" => {
                let v = flag_value(args, i, name, inline);
                level = v
                    .parse()
                    .unwrap_or_else(|_| usage_error("--level must be 1..=22"));
                if !(1..=22).contains(&level) {
                    usage_error("--level must be 1..=22");
                }
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search doc pack: {f}")),
            _ => pos.push(args[i].as_str()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        usage_error("search doc pack expects <input> <output.psdc>");
    }
    let input = read_bytes(Path::new(pos[0]));
    let (blob, fmt) = PrismDocument::pack(&input, Some(pos[0]), level);
    write_bytes(Path::new(pos[1]), &blob);
    if json {
        println!(
            "{{\"format\":{},\"raw_bytes\":{},\"total_bytes\":{},\"level\":{}}}",
            json_str(fmt.name()),
            input.len(),
            blob.len(),
            level,
        );
    } else {
        println!(
            "packed {} -> {} (format={}, {} B -> {} B)",
            pos[0],
            pos[1],
            fmt.name(),
            input.len(),
            blob.len(),
        );
    }
}

fn cmd_doc_read(sub: &str, args: &[String]) {
    let mut pos = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "-o" | "--output" => {
                out_path = Some(PathBuf::from(flag_value(args, i, name, inline)));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                no_inline_flag(name, inline);
                json = true;
            }
            f if f.starts_with('-') => usage_error(&format!("unknown flag for search doc {sub}: {f}")),
            _ => pos.push(args[i].as_str()),
        }
        i += 1;
    }
    if pos.len() != 1 {
        usage_error(&format!("search doc {sub} expects <file.psdc>"));
    }
    let raw = read_bytes(Path::new(pos[0]));
    let doc = PrismDocument::open(&raw)
        .unwrap_or_else(|e| data_error(&format!("failed to open {}: {e}", pos[0])));
    match sub {
        "info" => {
            if json {
                println!(
                    "{{\"format\":{},\"raw_len\":{},\"total_bytes\":{},\"citations\":{},\"raw_crc32c\":\"{:08x}\"}}",
                    json_str(doc.format.name()),
                    doc.raw_len,
                    doc.total_bytes,
                    doc.citations.len(),
                    doc.raw_crc32c,
                );
            } else {
                println!(
                    "format={} raw_len={} total_bytes={} citations={} crc32c={:08x}",
                    doc.format.name(),
                    doc.raw_len,
                    doc.total_bytes,
                    doc.citations.len(),
                    doc.raw_crc32c,
                );
            }
        }
        "spans" => {
            let spans = doc.extracted_spans().unwrap_or_else(|e| data_error(&e));
            if json {
                let items: Vec<String> = spans
                    .iter()
                    .map(|sp| {
                        format!(
                            "{{\"section\":{},\"line\":{},\"byte_offset\":{},\"byte_len\":{},\"text\":{}}}",
                            json_str(&sp.citation.section),
                            sp.citation.line,
                            sp.citation.byte_offset,
                            sp.citation.byte_len,
                            json_str(&sp.text),
                        )
                    })
                    .collect();
                println!("{{\"format\":{},\"spans\":[{}]}}", json_str(doc.format.name()), items.join(","));
            } else {
                for sp in &spans {
                    println!(
                        "{}:{}:{}: {}",
                        sp.citation.section,
                        sp.citation.line,
                        sp.citation.byte_offset,
                        lossy_single_line(sp.text.as_bytes()),
                    );
                }
            }
        }
        "restore" => {
            let Some(dest) = out_path else {
                usage_error("search doc restore requires -o <output>");
            };
            let out = doc.restore_original().unwrap_or_else(|e| data_error(&e));
            write_bytes(&dest, &out);
            if json {
                println!("{{\"output\":{},\"bytes\":{}}}", json_str(&dest.display().to_string()), out.len());
            } else {
                println!("restored {} ({} B)", dest.display(), out.len());
            }
        }
        _ => unreachable!(),
    }
}
