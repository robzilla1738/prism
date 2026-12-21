#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use prism_vault::{
    inspect_path, inspector, CdcConfig, DriveConfig, DurabilityMode, MetadataFormat, PackCodec,
    PrismDrive, SnapshotId, Vault, VaultConfig, VaultKey,
};

use crate::compare::json_escape;
use crate::{data_error, flag_value, split_flag_value, usage_error};

const CLI_CDC_CONFIG_FILE: &str = "cdc.conf";
const CLI_CDC_CONFIG_HEADER: &str = "PRISM_VAULT_CDC_V1";

pub fn run_vault(args: &[String]) {
    let Some(sub) = args.first() else {
        usage_error("vault requires a subcommand");
    };
    let rest = &args[1..];
    match sub.as_str() {
        "init" => cmd_init(rest),
        "snapshot" => cmd_snapshot(rest),
        "list" => cmd_list(rest),
        "stats" => cmd_stats(rest),
        "restore" => cmd_restore(rest),
        "verify" => cmd_verify(rest),
        "export" => cmd_export(rest),
        "pin" => cmd_pin(rest),
        "unpin" => cmd_unpin(rest),
        "pins" => cmd_pins(rest),
        "gc" => cmd_gc(rest),
        "compact" => cmd_compact(rest),
        "restore-file" => cmd_restore_file(rest),
        "inspect" => cmd_inspect(rest),
        "drive" => cmd_drive(rest),
        "flush" => cmd_flush(rest),
        "rebuild-index" => cmd_rebuild_index(rest),
        "--help" | "-h" | "help" => {
            crate::print_usage();
        }
        other => usage_error(&format!("unknown vault subcommand: {}", other)),
    }
}

fn parse_chunk_kb(spec: &str) -> Result<CdcConfig, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("invalid --chunk-kb value '': expected a power-of-two integer KiB".to_string());
    }
    let kb: usize = trimmed.parse().map_err(|_| {
        format!(
            "invalid --chunk-kb value '{}': expected a power-of-two integer KiB",
            spec
        )
    })?;
    if kb == 0 {
        return Err(format!(
            "invalid --chunk-kb value '{}': must be >= 1",
            spec
        ));
    }
    let avg_bytes = kb.checked_mul(1024).ok_or_else(|| {
        format!(
            "invalid --chunk-kb value '{}': overflows byte size",
            spec
        )
    })?;
    let cfg = CdcConfig {
        min_chunk: (avg_bytes / 4).max(1),
        avg_chunk: avg_bytes,
        max_chunk: avg_bytes.checked_mul(4).unwrap_or(avg_bytes),
    };
    cfg.validate()
        .map_err(|e| format!("invalid --chunk-kb value '{}': {}", spec, e))?;
    Ok(cfg)
}

fn write_cdc_config(vault_dir: &Path, avg_kb: usize) -> Result<(), String> {
    let dest = vault_dir.join(CLI_CDC_CONFIG_FILE);
    let tmp = vault_dir.join(format!("{}.tmp-{}", CLI_CDC_CONFIG_FILE, std::process::id()));
    let content = format!("{}\navg_kb={}\n", CLI_CDC_CONFIG_HEADER, avg_kb);
    {
        let mut f = File::create(&tmp)
            .map_err(|e| format!("failed to write {}: {}", tmp.display(), e))?;
        f.write_all(content.as_bytes())
            .map_err(|e| format!("failed to write {}: {}", tmp.display(), e))?;
        f.sync_all()
            .map_err(|e| format!("failed to sync {}: {}", tmp.display(), e))?;
    }
    fs::rename(&tmp, &dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to publish {}: {}", dest.display(), e)
    })?;
    Ok(())
}

fn read_cdc_config(vault_dir: &Path) -> Result<Option<CdcConfig>, String> {
    let p = vault_dir.join(CLI_CDC_CONFIG_FILE);
    let text = match fs::read_to_string(&p) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("failed to read {}: {}", p.display(), e)),
    };
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| format!("empty vault cdc config: {}", p.display()))?;
    if header != CLI_CDC_CONFIG_HEADER {
        return Err(format!(
            "invalid vault cdc config header in {}: {:?}",
            p.display(),
            header
        ));
    }
    let mut avg_kb: Option<String> = None;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some(val) = line.strip_prefix("avg_kb=") {
            if avg_kb.is_some() {
                return Err(format!("duplicate avg_kb entry in {}", p.display()));
            }
            avg_kb = Some(val.to_string());
        } else {
            return Err(format!("unknown line in {}: {:?}", p.display(), line));
        }
    }
    let val = avg_kb.ok_or_else(|| format!("missing avg_kb in {}", p.display()))?;
    Ok(Some(
        parse_chunk_kb(&val)
            .map_err(|e| format!("corrupt {}: {}", p.display(), e))?,
    ))
}

pub(crate) fn load_key_file(path: Option<&Path>) -> Option<VaultKey> {
    path.map(|kp| {
        VaultKey::from_key_file(kp)
            .unwrap_or_else(|e| data_error(&format!("failed to load key file: {}", e)))
    })
}

fn extract_key_file(args: &[String]) -> (Option<PathBuf>, Vec<String>) {
    let mut key_file: Option<PathBuf> = None;
    let mut out: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        if name == "--key-file" {
            let val = flag_value(args, i, "--key-file", inline);
            key_file = Some(PathBuf::from(val));
            if inline.is_none() {
                i += 1;
            }
        } else {
            out.push(args[i].clone());
        }
        i += 1;
    }
    (key_file, out)
}

pub(crate) fn open_existing_vault_keyed(vault_dir: &Path, key: Option<VaultKey>) -> Vault {
    open_existing_vault_opts(
        vault_dir,
        PackCodec::LegacyPzm,
        true,
        None,
        DurabilityMode::FullFsync,
        key,
    )
}

fn open_existing_vault_opts(
    vault_dir: &Path,
    pack_codec: PackCodec,
    use_stat_cache: bool,
    metadata_format: Option<MetadataFormat>,
    durability: DurabilityMode,
    encryption_key: Option<VaultKey>,
) -> Vault {
    if !vault_dir.is_dir() {
        data_error(&format!(
            "vault directory does not exist: {}",
            vault_dir.display()
        ));
    }
    if !vault_dir.join("manifests").is_dir() || !vault_dir.join("packs").is_dir() {
        data_error(&format!(
            "not a prism vault (missing manifests/ or packs/): {}",
            vault_dir.display()
        ));
    }
    let mut cfg = VaultConfig::default();
    cfg.pack_codec = pack_codec;
    cfg.use_stat_cache = use_stat_cache;
    cfg.metadata_format = metadata_format;
    cfg.durability = durability;
    cfg.encryption_key = encryption_key;
    match read_cdc_config(vault_dir) {
        Ok(Some(cdc)) => cfg.cdc = cdc,
        Ok(None) => {}
        Err(e) => data_error(&e),
    }
    match Vault::init_with_config(vault_dir, cfg) {
        Ok(v) => v,
        Err(e) => data_error(&format!("failed to open vault: {}", e)),
    }
}

pub(crate) fn resolve_snapshot_id(vault: &Vault, target: &str) -> SnapshotId {
    if target.eq_ignore_ascii_case("HEAD") {
        match vault.head() {
            Ok(Some(id)) => id,
            Ok(None) => data_error("vault is empty: HEAD has no snapshot yet"),
            Err(e) => data_error(&format!("failed to read HEAD: {}", e)),
        }
    } else {
        match SnapshotId::from_str(target) {
            Ok(id) => id,
            Err(e) => data_error(&e.to_string()),
        }
    }
}

fn index_file_bytes(vault_dir: &Path) -> u64 {
    fs::metadata(vault_dir.join("index").join("chunks.idx"))
        .map(|m| m.len())
        .unwrap_or(0)
}

fn json_opt_str(v: Option<&str>) -> String {
    match v {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".to_string(),
    }
}

fn json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(s));
        out.push('"');
    }
    out.push(']');
    out
}

fn json_path_array(items: &[PathBuf]) -> String {
    let strs: Vec<String> = items.iter().map(|p| p.display().to_string()).collect();
    json_str_array(&strs)
}

fn cmd_init(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut chunk_cfg: Option<(usize, CdcConfig)> = None;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--chunk-kb" => {
                let val = flag_value(&args, i, "--chunk-kb", inline);
                let cfg = match parse_chunk_kb(&val) {
                    Ok(c) => c,
                    Err(e) => usage_error(&e),
                };
                chunk_cfg = Some((cfg.avg_chunk / 1024, cfg));
                if inline.is_none() {
                    i += 1;
                }
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault init: {}", args[i]));
            }
            other => positionals.push(other),
        }
        i += 1;
    }
    if positionals.len() != 1 {
        usage_error("vault init requires <vault_dir> [--chunk-kb <avg>] [--key-file <path>]");
    }
    let vault_dir = Path::new(positionals[0]);
    let mut cfg = VaultConfig::default();
    cfg.encryption_key = load_key_file(key_file.as_deref());
    if let Some((_, cdc)) = chunk_cfg {
        cfg.cdc = cdc;
    } else if let Ok(Some(existing_cdc)) = read_cdc_config(vault_dir) {
        cfg.cdc = existing_cdc;
    }
    let vault = match Vault::init_with_config(vault_dir, cfg) {
        Ok(v) => v,
        Err(e) => data_error(&format!("vault init failed: {}", e)),
    };
    if let Some((avg_kb, _)) = chunk_cfg {
        if let Err(e) = write_cdc_config(vault_dir, avg_kb) {
            data_error(&e);
        }
    }
    let active = vault.config();
    println!(
        "Initialized prism vault at {} (FastCDC min={} B, avg={} B, max={} B, peeling={}, level={})",
        vault_dir.display(),
        active.cdc.min_chunk,
        active.cdc.avg_chunk,
        active.cdc.max_chunk,
        if active.enable_peeling { "on" } else { "off" },
        active.pack_level
    );
}

fn cmd_snapshot(args: &[String]) {
    let mut positionals: Vec<&str> = Vec::new();
    let mut label = String::new();
    let mut json_mode = false;
    let mut use_v7 = false;
    let mut use_ultra = false;
    let mut use_stat_cache = true;
    let mut legacy_meta = false;
    let mut durability = DurabilityMode::FullFsync;
    let mut key_file: Option<PathBuf> = None;
    let mut changed_paths: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--label" => {
                label = flag_value(args, i, "--label", inline);
                if inline.is_none() {
                    i += 1;
                }
            }
            "--v7" => {
                if inline.is_some() {
                    usage_error("--v7 does not take a value");
                }
                use_v7 = true;
            }
            "--ultra" => {
                if inline.is_some() {
                    usage_error("--ultra does not take a value");
                }
                use_ultra = true;
            }
            "--no-stat-cache" => {
                if inline.is_some() {
                    usage_error("--no-stat-cache does not take a value");
                }
                use_stat_cache = false;
            }
            "--legacy-meta" => {
                if inline.is_some() {
                    usage_error("--legacy-meta does not take a value");
                }
                legacy_meta = true;
            }
            "--sync-data" => {
                if inline.is_some() {
                    usage_error("--sync-data does not take a value");
                }
                durability = DurabilityMode::SyncData;
            }
            "--deferred-flush" => {
                if inline.is_some() {
                    usage_error("--deferred-flush does not take a value");
                }
                durability = DurabilityMode::DeferredFlush;
            }
            "--key-file" => {
                let val = flag_value(args, i, "--key-file", inline);
                key_file = Some(PathBuf::from(val));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--changed" => {
                let val = flag_value(args, i, "--changed", inline);
                changed_paths.push(val);
                if inline.is_none() {
                    i += 1;
                }
            }
            "--changed-paths" => {
                let val = flag_value(args, i, "--changed-paths", inline);
                let text = fs::read_to_string(&val).unwrap_or_else(|e| {
                    data_error(&format!("failed to read --changed-paths {}: {}", val, e))
                });
                for line in text.lines() {
                    let t = line.trim();
                    if !t.is_empty() {
                        changed_paths.push(t.to_string());
                    }
                }
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault snapshot: {}", args[i]));
            }
            other => positionals.push(other),
        }
        i += 1;
    }
    if use_v7 && use_ultra {
        usage_error("--v7 and --ultra cannot be combined");
    }
    if positionals.len() != 2 {
        usage_error(
            "vault snapshot requires <vault_dir> <input_dir> [--label <label>] [--v7 | --ultra] [--no-stat-cache] [--sync-data | --deferred-flush] [--key-file <path>] [--changed <rel> | --changed-paths <file>] [--json]",
        );
    }
    let pack_codec = if use_ultra {
        PackCodec::V7Ultra
    } else if use_v7 {
        PackCodec::V7Auto
    } else {
        PackCodec::LegacyPzm
    };
    let vault_dir = Path::new(positionals[0]);
    let input_dir = Path::new(positionals[1]);
    let meta_fmt = if legacy_meta {
        Some(MetadataFormat::LegacyTextV2)
    } else {
        None
    };
    let encryption_key = load_key_file(key_file.as_deref());
    let (id, st) = if !changed_paths.is_empty() {
        if !vault_dir.is_dir()
            || !vault_dir.join("manifests").is_dir()
            || !vault_dir.join("packs").is_dir()
        {
            data_error(&format!(
                "not a prism vault (missing manifests/ or packs/): {}",
                vault_dir.display()
            ));
        }
        let mut cfg = VaultConfig::default();
        cfg.pack_codec = pack_codec;
        cfg.use_stat_cache = use_stat_cache;
        cfg.metadata_format = meta_fmt;
        cfg.durability = durability;
        cfg.encryption_key = encryption_key;
        match read_cdc_config(vault_dir) {
            Ok(Some(cdc)) => cfg.cdc = cdc,
            Ok(None) => {}
            Err(e) => data_error(&e),
        }
        match Vault::open_and_snapshot_paths(vault_dir, cfg, input_dir, &changed_paths, &label) {
            Ok(res) => res,
            Err(e) => data_error(&format!("vault snapshot failed: {}", e)),
        }
    } else {
        let vault = open_existing_vault_opts(
            vault_dir,
            pack_codec,
            use_stat_cache,
            meta_fmt,
            durability,
            encryption_key,
        );
        match vault.create_snapshot_with_stats(input_dir, &label) {
            Ok(res) => res,
            Err(e) => data_error(&format!("vault snapshot failed: {}", e)),
        }
    };
    let unique_chunks = st.unique_chunks;
    let index_bytes = index_file_bytes(vault_dir);
    let wal_bytes = fs::metadata(vault_dir.join("commit.wal"))
        .map(|m| m.len())
        .unwrap_or(0);
    let sim_index_bytes = fs::metadata(vault_dir.join("index").join("sim.idx"))
        .map(|m| m.len())
        .unwrap_or(0);
    let stat_cache_bytes = fs::metadata(vault_dir.join("index").join("stat_cache.bin"))
        .map(|m| m.len())
        .unwrap_or(0)
        .saturating_add(
            fs::metadata(vault_dir.join("index").join("stat_cache.wal"))
                .map(|m| m.len())
                .unwrap_or(0),
        );
    let incremental_bytes = st.pack_bytes;

    if json_mode {
        println!(
            "{{\"snapshot_id\":\"{}\",\"label\":\"{}\",\"codec\":\"{}\",\"logical_bytes\":{},\"pack_bytes\":{},\"manifest_bytes\":{},\"index_bytes\":{},\"sim_index_bytes\":{},\"stat_cache_bytes\":{},\"wal_bytes\":{},\"incremental_bytes\":{},\"unique_chunks\":{},\"new_chunks\":{},\"reused_chunks\":{},\"peeled_files\":{},\"raw_chunked_files\":{},\"empty_files\":{},\"files_reused_whole\":{},\"delta_chunks\":{},\"stat_cache_hits\":{},\"files_hashed\":{}}}",
            json_escape(id.as_str()),
            json_escape(&label),
            pack_codec.as_str(),
            st.logical_bytes,
            st.pack_bytes,
            st.manifest_bytes,
            index_bytes,
            sim_index_bytes,
            stat_cache_bytes,
            wal_bytes,
            incremental_bytes,
            unique_chunks,
            st.new_chunks,
            st.reused_chunks,
            st.peeled_files,
            st.raw_chunked_files,
            st.empty_files,
            st.files_reused_whole,
            st.delta_chunks,
            st.stat_cache_hits,
            st.files_hashed
        );
    } else {
        println!("Snapshot: {} ({})", id, pack_codec.as_str());
        if !label.is_empty() {
            println!("  Label: {}", label);
        }
        println!(
            "  Logical: {} B | Pack (incremental): {} B | Manifest: {} B | Index: {} B",
            st.logical_bytes, st.pack_bytes, st.manifest_bytes, index_bytes
        );
        println!(
            "  Chunks: {} unique ({} new, {} as deltas, {} reused) | Files: {} peeled, {} raw ({} empty, {} reused whole, {} stat-cache hits, {} hashed)",
            unique_chunks,
            st.new_chunks,
            st.delta_chunks,
            st.reused_chunks,
            st.peeled_files,
            st.raw_chunked_files,
            st.empty_files,
            st.files_reused_whole,
            st.stat_cache_hits,
            st.files_hashed
        );
    }
}

fn cmd_list(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut json_mode = false;
    for arg in &args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault list: {}", arg));
            }
            other => positionals.push(other),
        }
    }
    if positionals.len() != 1 {
        usage_error("vault list requires <vault_dir> [--key-file <path>] [--json]");
    }
    let vault_dir = Path::new(positionals[0]);
    let vault = open_existing_vault_keyed(vault_dir, load_key_file(key_file.as_deref()));
    let list = match vault.list() {
        Ok(l) => l,
        Err(e) => data_error(&format!("vault list failed: {}", e)),
    };

    if json_mode {
        let mut s = format!(
            "{{\"vault\":\"{}\",\"count\":{},\"snapshots\":[",
            json_escape(&vault_dir.display().to_string()),
            list.len()
        );
        for (i, info) in list.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"seq\":{},\"id\":\"{}\",\"parent\":{},\"label\":\"{}\",\"file_count\":{},\"packed_files\":{},\"pack_id\":\"{}\",\"pack_bytes\":{},\"logical_bytes\":{}}}",
                info.seq,
                json_escape(info.id.as_str()),
                json_opt_str(info.parent.as_ref().map(|p| p.as_str())),
                json_escape(&info.label),
                info.file_count,
                info.packed_files,
                json_escape(&info.pack_id),
                info.pack_bytes,
                info.logical_bytes
            ));
        }
        s.push_str("]}");
        println!("{}", s);
    } else if list.is_empty() {
        println!("No snapshots in vault.");
    } else {
        println!(
            "{:<4} {:<64} {:>6} {:>7} {:>12} {:>11}  {}",
            "SEQ", "ID", "FILES", "PACKED", "LOGICAL (B)", "PACK (B)", "LABEL"
        );
        for info in &list {
            println!(
                "{:<4} {:<64} {:>6} {:>7} {:>12} {:>11}  {}",
                info.seq,
                info.id,
                info.file_count,
                info.packed_files,
                info.logical_bytes,
                info.pack_bytes,
                info.label
            );
        }
    }
}

fn cmd_stats(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut json_mode = false;
    for arg in &args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault stats: {}", arg));
            }
            other => positionals.push(other),
        }
    }
    if positionals.len() != 1 {
        usage_error("vault stats requires <vault_dir> [--key-file <path>] [--json]");
    }
    let vault_dir = Path::new(positionals[0]);
    let vault = open_existing_vault_keyed(vault_dir, load_key_file(key_file.as_deref()));
    let st = match vault.stats() {
        Ok(s) => s,
        Err(e) => data_error(&format!("vault stats failed: {}", e)),
    };
    if json_mode {
        println!(
            "{{\"snapshot_count\":{},\"total_logical_bytes\":{},\"latest_logical_bytes\":{},\"pack_bytes\":{},\"manifest_bytes\":{},\"index_bytes\":{},\"sim_index_bytes\":{},\"stat_cache_bytes\":{},\"wal_bytes\":{},\"pins_bytes\":{},\"physical_bytes\":{},\"unique_chunks\":{},\"reused_chunks\":{},\"latest_reused_chunks\":{},\"peeled_files\":{},\"raw_chunked_files\":{},\"total_peeled_files\":{},\"total_raw_chunked_files\":{},\"incremental_bytes_added\":{}}}",
            st.snapshot_count,
            st.total_logical_bytes,
            st.latest_logical_bytes,
            st.pack_bytes,
            st.manifest_bytes,
            st.index_bytes,
            st.sim_index_bytes,
            st.stat_cache_bytes,
            st.wal_bytes,
            st.pins_bytes,
            st.physical_bytes,
            st.unique_chunks,
            st.reused_chunks,
            st.latest_reused_chunks,
            st.peeled_files,
            st.raw_chunked_files,
            st.total_peeled_files,
            st.total_raw_chunked_files,
            st.incremental_bytes_added
        );
    } else {
        let ratio = if st.physical_bytes > 0 {
            format!(
                "{:.2}x",
                st.total_logical_bytes as f64 / st.physical_bytes as f64
            )
        } else {
            "n/a".to_string()
        };
        println!("Prism Vault Stats: {}", vault_dir.display());
        println!("  Snapshots: {}", st.snapshot_count);
        println!(
            "  Logical: {} B total ({} B latest)",
            st.total_logical_bytes, st.latest_logical_bytes
        );
        println!(
            "  Physical: {} B total (packs {} B, manifests {} B, index {} B, pins {} B)",
            st.physical_bytes, st.pack_bytes, st.manifest_bytes, st.index_bytes, st.pins_bytes
        );
        println!("  Deduplication ratio (total logical / physical): {}", ratio);
        println!(
            "  Incremental bytes added (latest pack): {} B",
            st.incremental_bytes_added
        );
        println!(
            "  Chunks: {} unique, {} reused total ({} latest)",
            st.unique_chunks, st.reused_chunks, st.latest_reused_chunks
        );
        println!(
            "  Files (latest): {} peeled, {} raw | (all snapshots): {} peeled, {} raw",
            st.peeled_files, st.raw_chunked_files, st.total_peeled_files, st.total_raw_chunked_files
        );
    }
}

fn cmd_restore(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    for arg in &args {
        if arg.starts_with('-') {
            usage_error(&format!("unknown flag for vault restore: {}", arg));
        }
        positionals.push(arg);
    }
    if positionals.len() != 3 {
        usage_error("vault restore requires <vault_dir> <snapshot_id|HEAD> <dest_dir> [--key-file <path>]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let id = resolve_snapshot_id(&vault, positionals[1]);
    let dest = Path::new(positionals[2]);
    match vault.restore(&id, dest) {
        Ok(n) => {
            println!("Restored {} files from snapshot {} to {}", n, id, dest.display());
        }
        Err(e) => data_error(&format!("vault restore failed: {}", e)),
    }
}

fn cmd_verify(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut json_mode = false;
    for arg in &args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault verify: {}", arg));
            }
            other => positionals.push(other),
        }
    }
    if positionals.is_empty() || positionals.len() > 2 {
        usage_error("vault verify requires <vault_dir> [snapshot_id|HEAD] [--key-file <path>] [--json]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let target = positionals.get(1).copied().unwrap_or("HEAD");
    let id = resolve_snapshot_id(&vault, target);
    let ver = match vault.verify_snapshot(&id) {
        Ok(v) => v,
        Err(e) => data_error(&format!("vault verify failed: {}", e)),
    };
    if json_mode {
        println!(
            "{{\"ok\":true,\"snapshot_id\":\"{}\",\"files_checked\":{},\"packs_checked\":{},\"logical_bytes\":{}}}",
            json_escape(ver.snapshot_id.as_str()),
            ver.files_checked,
            ver.packs_checked,
            ver.logical_bytes
        );
    } else {
        println!(
            "OK: Verified snapshot {} ({} files, {} packs, {} B logical)",
            ver.snapshot_id, ver.files_checked, ver.packs_checked, ver.logical_bytes
        );
    }
}

fn cmd_export(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    for arg in &args {
        if arg.starts_with('-') {
            usage_error(&format!("unknown flag for vault export: {}", arg));
        }
        positionals.push(arg);
    }
    if positionals.len() != 3 {
        usage_error("vault export requires <vault_dir> <snapshot_id|HEAD> <output.pzm> [--key-file <path>]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let id = resolve_snapshot_id(&vault, positionals[1]);
    let out = Path::new(positionals[2]);
    if let Err(e) = vault.export_pzm(&id, out) {
        data_error(&format!("vault export failed: {}", e));
    }
    let size = fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    println!(
        "Exported snapshot {} to {} ({} B)",
        id,
        out.display(),
        size
    );
}

fn cmd_pin(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut reason = String::new();
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--reason" => {
                reason = flag_value(&args, i, "--reason", inline);
                if inline.is_none() {
                    i += 1;
                }
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault pin: {}", args[i]));
            }
            other => positionals.push(other),
        }
        i += 1;
    }
    if positionals.len() != 2 {
        usage_error("vault pin requires <vault_dir> <snapshot_id|HEAD> [--reason <text>] [--key-file <path>]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let id = resolve_snapshot_id(&vault, positionals[1]);
    if let Err(e) = vault.pin(&id, &reason) {
        data_error(&format!("vault pin failed: {}", e));
    }
    if reason.is_empty() {
        println!("Pinned snapshot {}", id);
    } else {
        println!("Pinned snapshot {} (reason: {})", id, reason);
    }
}

fn cmd_unpin(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    for arg in &args {
        if arg.starts_with('-') {
            usage_error(&format!("unknown flag for vault unpin: {}", arg));
        }
        positionals.push(arg);
    }
    if positionals.len() != 2 {
        usage_error("vault unpin requires <vault_dir> <snapshot_id> [--key-file <path>]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let id = match SnapshotId::from_str(positionals[1]) {
        Ok(id) => id,
        Err(e) => data_error(&e.to_string()),
    };
    match vault.unpin(&id) {
        Ok(true) => println!("Unpinned snapshot {}", id),
        Ok(false) => println!("Snapshot {} was not pinned", id),
        Err(e) => data_error(&format!("vault unpin failed: {}", e)),
    }
}

fn cmd_pins(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut json_mode = false;
    for arg in &args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault pins: {}", arg));
            }
            other => positionals.push(other),
        }
    }
    if positionals.len() != 1 {
        usage_error("vault pins requires <vault_dir> [--key-file <path>] [--json]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let pins = match vault.pins() {
        Ok(p) => p,
        Err(e) => data_error(&format!("vault pins failed: {}", e)),
    };
    if json_mode {
        let mut s = format!("{{\"count\":{},\"pins\":[", pins.len());
        for (i, p) in pins.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"snapshot_id\":\"{}\",\"reason\":\"{}\"}}",
                json_escape(p.snapshot_id.as_str()),
                json_escape(&p.reason)
            ));
        }
        s.push_str("]}");
        println!("{}", s);
    } else if pins.is_empty() {
        println!("No pinned snapshots.");
    } else {
        for p in &pins {
            if p.reason.is_empty() {
                println!("{}", p.snapshot_id);
            } else {
                println!("{}  {}", p.snapshot_id, p.reason);
            }
        }
    }
}

fn cmd_gc(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut apply = false;
    let mut quarantine: Option<PathBuf> = None;
    let mut json_mode = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--apply" => {
                if inline.is_some() {
                    usage_error("--apply does not take a value");
                }
                apply = true;
            }
            "--quarantine" => {
                let val = flag_value(&args, i, "--quarantine", inline);
                if val.is_empty() {
                    usage_error("--quarantine requires a non-empty directory path");
                }
                quarantine = Some(PathBuf::from(val));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault gc: {}", args[i]));
            }
            other => positionals.push(other),
        }
        i += 1;
    }
    if positionals.len() != 1 {
        usage_error("vault gc requires <vault_dir> [--apply] [--quarantine <dir>] [--key-file <path>] [--json]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let detailed = match vault.gc_dry_run_detailed() {
        Ok(r) => r,
        Err(e) => data_error(&format!("vault gc scan failed: {}", e)),
    };
    let (mode, report) = if apply {
        if let Some(qdir) = quarantine.as_deref() {
            match vault.cleanup_orphans_to_quarantine(qdir) {
                Ok(r) => ("quarantine", r),
                Err(e) => data_error(&format!("vault gc quarantine failed: {}", e)),
            }
        } else {
            match vault.cleanup_orphans() {
                Ok(r) => ("delete", r),
                Err(e) => data_error(&format!("vault gc cleanup failed: {}", e)),
            }
        }
    } else {
        ("dry-run", detailed.base.clone())
    };
    let pinned_strs: Vec<String> = detailed
        .pinned_roots
        .iter()
        .map(|p| p.as_str().to_string())
        .collect();
    let q_str = quarantine.as_ref().map(|p| p.display().to_string());

    if json_mode {
        println!(
            "{{\"mode\":\"{}\",\"applied\":{},\"quarantine_dir\":{},\"retained_snapshots\":{},\"pinned_roots\":{},\"reachable_chunks\":{},\"unreachable_chunks_in_retained_packs\":{},\"orphan_pack_bytes\":{},\"orphan_packs\":{},\"orphan_manifests\":{},\"orphan_temps\":{},\"retained_packs\":{}}}",
            mode,
            if apply { "true" } else { "false" },
            json_opt_str(q_str.as_deref()),
            detailed.retained_snapshots,
            json_str_array(&pinned_strs),
            detailed.reachable_chunks,
            detailed.unreachable_chunks_in_retained_packs,
            detailed.orphan_pack_bytes,
            json_path_array(&report.orphan_packs),
            json_path_array(&report.orphan_manifests),
            json_path_array(&report.orphan_temps),
            json_path_array(&report.retained_packs)
        );
    } else {
        let verb = match mode {
            "dry-run" => "Would remove (dry-run; pass --apply to execute)",
            "quarantine" => "Quarantined",
            _ => "Removed",
        };
        println!("Vault GC ({})", mode);
        if !apply && quarantine.is_some() {
            println!("  Note: --quarantine ignored during dry-run (pass --apply to move orphans).");
        }
        println!(
            "  Retained: {} snapshots, {} pinned roots, {} packs, {} reachable chunks ({} unreachable in retained packs)",
            detailed.retained_snapshots,
            detailed.pinned_roots.len(),
            report.retained_packs.len(),
            detailed.reachable_chunks,
            detailed.unreachable_chunks_in_retained_packs
        );
        println!(
            "  {}: {} orphan packs ({} B), {} orphan manifests, {} orphan temp files",
            verb,
            report.orphan_packs.len(),
            detailed.orphan_pack_bytes,
            report.orphan_manifests.len(),
            report.orphan_temps.len()
        );
        if let Some(qdir) = q_str.as_deref() {
            if apply {
                println!("  Quarantine directory: {}", qdir);
            }
        }
        for p in &report.orphan_packs {
            println!("    [pack] {}", p.display());
        }
        for p in &report.orphan_manifests {
            println!("    [manifest] {}", p.display());
        }
        for p in &report.orphan_temps {
            println!("    [temp] {}", p.display());
        }
    }
}

fn cmd_compact(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut apply = false;
    let mut json_mode = false;
    for arg in &args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--apply" => {
                if inline.is_some() {
                    usage_error("--apply does not take a value");
                }
                apply = true;
            }
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault compact: {}", arg));
            }
            other => positionals.push(other),
        }
    }
    if positionals.len() != 1 {
        usage_error("vault compact requires <vault_dir> [--apply] [--key-file <path>] [--json]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let r = if apply {
        vault.compact()
    } else {
        vault.compact_dry_run()
    };
    let r = match r {
        Ok(x) => x,
        Err(e) => data_error(&format!("vault compact failed: {}", e)),
    };
    if json_mode {
        println!(
            "{{\"applied\":{},\"mixed_packs\":{},\"packs_removed\":{},\"packs_stubbed\":{},\"chunks_repacked\":{},\"unreachable_chunks_reclaimed\":{},\"new_pack_id\":{},\"bytes_before\":{},\"bytes_after\":{}}}",
            apply,
            r.mixed_packs,
            r.packs_removed,
            r.packs_stubbed,
            r.chunks_repacked,
            r.unreachable_chunks_reclaimed,
            json_opt_str(r.new_pack_id.as_deref()),
            r.bytes_before,
            r.bytes_after
        );
    } else {
        println!(
            "Vault compact ({}): mixed_packs={}, removed={}, stubbed={}, repacked_chunks={}, reclaimed_unreachable={}, {} B -> {} B",
            if apply { "apply" } else { "dry-run" },
            r.mixed_packs,
            r.packs_removed,
            r.packs_stubbed,
            r.chunks_repacked,
            r.unreachable_chunks_reclaimed,
            r.bytes_before,
            r.bytes_after
        );
    }
}

fn cmd_restore_file(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    for arg in &args {
        if arg.starts_with('-') {
            usage_error(&format!("unknown flag for vault restore-file: {}", arg));
        }
        positionals.push(arg);
    }
    if positionals.len() != 4 {
        usage_error("vault restore-file requires <vault_dir> <snapshot_id|HEAD> <rel_path> <dest_file> [--key-file <path>]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    let id = resolve_snapshot_id(&vault, positionals[1]);
    let rel = positionals[2];
    let dest = Path::new(positionals[3]);
    match vault.restore_file(&id, rel, dest) {
        Ok(n) => println!("Restored {} ({} B) from {} to {}", rel, n, id, dest.display()),
        Err(e) => data_error(&format!("vault restore-file failed: {}", e)),
    }
}

fn cmd_inspect(args: &[String]) {
    let mut positionals: Vec<&str> = Vec::new();
    let mut vault_dir: Option<PathBuf> = None;
    let mut json_mode = false;
    let mut i = 0;
    while i < args.len() {
        let (name, inline) = split_flag_value(&args[i]);
        match name {
            "--vault" => {
                let val = flag_value(args, i, "--vault", inline);
                vault_dir = Some(PathBuf::from(val));
                if inline.is_none() {
                    i += 1;
                }
            }
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault inspect: {}", args[i]));
            }
            other => positionals.push(other),
        }
        i += 1;
    }
    if positionals.len() != 1 {
        usage_error("vault inspect requires <target_dir> [--vault <vault_dir>] [--json]");
    }
    let report = match inspect_path(Path::new(positionals[0]), vault_dir.as_deref()) {
        Ok(r) => r,
        Err(e) => data_error(&format!("vault inspect failed: {}", e)),
    };
    if json_mode {
        println!("{}", inspector::format_json(&report));
    } else {
        print!("{}", inspector::format_table(&report));
    }
}

fn cmd_drive(args: &[String]) {
    let Some(sub) = args.first() else {
        usage_error("vault drive requires <init|write|read|stat|ls|rename|rm|checkpoint|evict|restore-version|status>");
    };
    let rest = &args[1..];
    let open = |dir: &str| -> PrismDrive {
        match PrismDrive::open_or_init(Path::new(dir), DriveConfig::default()) {
            Ok(d) => d,
            Err(e) => data_error(&format!("vault drive open failed: {}", e)),
        }
    };
    match sub.as_str() {
        "init" => {
            if rest.len() != 1 {
                usage_error("vault drive init requires <drive_dir>");
            }
            let _ = open(rest[0].as_str());
            println!("Initialized Prism Drive workspace at {}", rest[0]);
        }
        "write" => {
            if rest.len() != 3 {
                usage_error("vault drive write requires <drive_dir> <rel_path> <src_file>");
            }
            let d = open(&rest[0]);
            let data = fs::read(&rest[2])
                .unwrap_or_else(|e| data_error(&format!("failed to read {}: {}", rest[2], e)));
            if let Err(e) = d.write_file(&rest[1], &data) {
                data_error(&format!("vault drive write failed: {}", e));
            }
            println!("Wrote {} ({} B)", rest[1], data.len());
        }
        "read" => {
            if rest.len() != 3 {
                usage_error("vault drive read requires <drive_dir> <rel_path> <dest_file>");
            }
            let d = open(&rest[0]);
            let bytes = d
                .read_file(&rest[1])
                .unwrap_or_else(|e| data_error(&format!("vault drive read failed: {}", e)));
            fs::write(&rest[2], &bytes)
                .unwrap_or_else(|e| data_error(&format!("failed to write {}: {}", rest[2], e)));
            println!("Read {} ({} B) -> {}", rest[1], bytes.len(), rest[2]);
        }
        "stat" => {
            if rest.len() != 2 {
                usage_error("vault drive stat requires <drive_dir> <rel_path>");
            }
            let d = open(&rest[0]);
            let e = d
                .stat(&rest[1])
                .unwrap_or_else(|err| data_error(&format!("vault drive stat failed: {}", err)));
            println!("{:?}", e);
        }
        "ls" => {
            if rest.len() != 1 {
                usage_error("vault drive ls requires <drive_dir>");
            }
            let d = open(&rest[0]);
            for e in d.list() {
                println!("{}", e.rel_path);
            }
        }
        "rename" => {
            if rest.len() != 3 {
                usage_error("vault drive rename requires <drive_dir> <from> <to>");
            }
            let d = open(&rest[0]);
            if let Err(e) = d.rename(&rest[1], &rest[2]) {
                data_error(&format!("vault drive rename failed: {}", e));
            }
            println!("Renamed {} -> {}", rest[1], rest[2]);
        }
        "rm" => {
            if rest.len() != 2 {
                usage_error("vault drive rm requires <drive_dir> <rel_path>");
            }
            let d = open(&rest[0]);
            if let Err(e) = d.remove(&rest[1]) {
                data_error(&format!("vault drive rm failed: {}", e));
            }
            println!("Removed {}", rest[1]);
        }
        "checkpoint" => {
            if rest.is_empty() || rest.len() > 2 {
                usage_error("vault drive checkpoint requires <drive_dir> [label]");
            }
            let d = open(&rest[0]);
            let label = rest.get(1).map(|s| s.as_str()).unwrap_or("drive-ckpt");
            let sid = d
                .checkpoint(label)
                .unwrap_or_else(|e| data_error(&format!("vault drive checkpoint failed: {}", e)));
            println!("{}", sid);
        }
        "evict" => {
            if rest.is_empty() || rest.len() > 2 {
                usage_error("vault drive evict requires <drive_dir> [label]");
            }
            let d = open(&rest[0]);
            let label = rest.get(1).map(|s| s.as_str()).unwrap_or("drive-evict");
            let (sid, n) = d
                .evict_cold(label)
                .unwrap_or_else(|e| data_error(&format!("vault drive evict failed: {}", e)));
            println!("Evicted {} file(s) to cold snapshot {}", n, sid);
        }
        "restore-version" => {
            if rest.len() != 3 {
                usage_error("vault drive restore-version requires <drive_dir> <rel_path> <snapshot_id>");
            }
            let d = open(&rest[0]);
            let sid = SnapshotId::from_str(&rest[2])
                .unwrap_or_else(|e| data_error(&e.to_string()));
            let n = d
                .restore_version(&rest[1], &sid)
                .unwrap_or_else(|e| data_error(&format!("vault drive restore-version failed: {}", e)));
            println!("Restored {} ({} B) from {}", rest[1], n, sid);
        }
        "status" => {
            if rest.len() != 1 {
                usage_error("vault drive status requires <drive_dir>");
            }
            let d = open(&rest[0]);
            let rep = d
                .space_report()
                .unwrap_or_else(|e| data_error(&format!("vault drive status failed: {}", e)));
            println!(
                "{{\"entries\":{},\"hot_files\":{},\"cold_files\":{},\"sparse_files\":{},\"symlinks\":{},\"logical_bytes\":{},\"hot_physical_bytes\":{},\"sparse_allocated_bytes\":{},\"vault_physical_bytes\":{},\"meta_bytes\":{},\"total_physical_bytes\":{}}}",
                rep.entries,
                rep.hot_files,
                rep.cold_files,
                rep.sparse_files,
                rep.symlinks,
                rep.logical_bytes,
                rep.hot_physical_bytes,
                rep.sparse_allocated_bytes,
                rep.vault_physical_bytes,
                rep.meta_bytes,
                rep.total_physical_bytes
            );
        }
        other => usage_error(&format!("unknown vault drive subcommand: {}", other)),
    }
}

fn cmd_flush(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    for arg in &args {
        if arg.starts_with('-') {
            usage_error(&format!("unknown flag for vault flush: {}", arg));
        }
        positionals.push(arg);
    }
    if positionals.len() != 1 {
        usage_error("vault flush requires <vault_dir> [--key-file <path>]");
    }
    let vault = open_existing_vault_keyed(Path::new(positionals[0]), load_key_file(key_file.as_deref()));
    if let Err(e) = vault.flush() {
        data_error(&format!("vault flush failed: {}", e));
    }
    println!("Flushed vault commit journal at {}", positionals[0]);
}

fn cmd_rebuild_index(args: &[String]) {
    let (key_file, args) = extract_key_file(args);
    let mut positionals: Vec<&str> = Vec::new();
    let mut json_mode = false;
    for arg in &args {
        let (name, inline) = split_flag_value(arg);
        match name {
            "--json" => {
                if inline.is_some() {
                    usage_error("--json does not take a value");
                }
                json_mode = true;
            }
            other if other.starts_with('-') => {
                usage_error(&format!("unknown flag for vault rebuild-index: {}", arg));
            }
            other => positionals.push(other),
        }
    }
    if positionals.len() != 1 {
        usage_error("vault rebuild-index requires <vault_dir> [--key-file <path>] [--json]");
    }
    let vault_dir = Path::new(positionals[0]);
    let vault = open_existing_vault_keyed(vault_dir, load_key_file(key_file.as_deref()));
    let st = match vault.rebuild_index() {
        Ok(s) => s,
        Err(e) => data_error(&format!("vault rebuild-index failed: {}", e)),
    };
    let index_bytes = index_file_bytes(vault_dir);
    if json_mode {
        println!(
            "{{\"packs_scanned\":{},\"packs_skipped\":{},\"chunks_indexed\":{},\"duplicate_chunks_skipped\":{},\"index_bytes\":{}}}",
            st.packs_scanned,
            st.packs_skipped,
            st.chunks_indexed,
            st.duplicate_chunks_skipped,
            index_bytes
        );
    } else {
        println!(
            "Rebuilt chunk index ({} B): {} packs scanned, {} skipped, {} chunks indexed, {} duplicates skipped",
            index_bytes,
            st.packs_scanned,
            st.packs_skipped,
            st.chunks_indexed,
            st.duplicate_chunks_skipped
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chunk_kb_valid_and_invalid() {
        let c64 = parse_chunk_kb("64").unwrap();
        assert_eq!(c64.min_chunk, 16 * 1024);
        assert_eq!(c64.avg_chunk, 64 * 1024);
        assert_eq!(c64.max_chunk, 256 * 1024);

        let c1 = parse_chunk_kb("1").unwrap();
        assert_eq!(c1.min_chunk, 256);
        assert_eq!(c1.avg_chunk, 1024);
        assert_eq!(c1.max_chunk, 4096);

        let cmax = parse_chunk_kb(&(1usize << 20).to_string()).unwrap();
        assert_eq!(cmax.avg_chunk, 1usize << 30);

        for bad in [
            "",
            "0",
            "-4",
            "3",
            "48",
            "abc",
            "64.0",
            &(1usize << 21).to_string(),
            "999999999999999999999999",
        ] {
            assert!(parse_chunk_kb(bad).is_err(), "expected error for {:?}", bad);
        }
    }

    #[test]
    fn json_escape_handles_controls_quotes_and_backslashes() {
        assert_eq!(
            json_escape("a\"b\\c\nd\re\tf\u{0000}\u{001f}"),
            "a\\\"b\\\\c\\nd\\re\\tf\\u0000\\u001f"
        );
    }
}
