#![forbid(unsafe_code)]

//! Phase 2A `prism pack --profile max` encoder.
//!
//! - Wires `prism-lzx::v7` (`PZS\x07`, incl. `BwtCm` EMA16, `LzDense` L22, `NumericVec`,
//!   `Audio`, `RasterV2`, `TableV2`, `Records`, `BcjLz`, `TextV2Lz`) alongside existing
//!   `prism-vm` DAG transforms (`Paeth2D`, `DctAdaptive`, `DctSpatial`, `StitchMask`, `FieldLz`).
//! - Global solid clustering (up to `max_ram_mib`, default `64 MiB`, capped at `128 MiB`)
//!   partitioned by rich semantic domain + extension + PNG `(bpp, stride)` (no dropped hints).
//! - Recursive container peeling (incl. `.tar.gz` via `FileFormula::PeeledDeflateNested`)
//!   gated by real serialized compressed byte comparisons instead of heuristic margins.
//! - Fast verified-random bypass (`Opcode::Identity` DAG) and anytime monotonic refinement
//!   under deterministic `--work-budget` and optional `--time-budget` caps.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use prism_isa::crypto::aead_seal_frame;
use prism_isa::{
    crc32_ieee, parse_header_v1, sha256, write_header_v1, DagNode, DagRecipe, InputRef, Opcode,
    Sha256, PZM_ARGON2_DEFAULT, PZM_FLAG_ENCRYPTED, PZM_FLAG_EXT_FS_METADATA,
    PZM_FLAG_KDF_ARGON2ID, PZM_FLAG_PARITY, PZM_MAGIC_TAIL,
};
use prism_lzx::v7::router::{compress_with_route, is_incompressible_random, probe_route};
use prism_lzx::v7::{self, RouteDecision};
use prism_peel::{jpeg_component_quant_tables, peel_pdf_verified_capped};
use prism_vm::archive_reader::{
    ArchiveIndex, ChunkDescriptor, ClusterDescriptor, FileEntry, FileFormula,
    NestedPdfSegmentBinding, SegmentedStreamBinding, SpliceInsert, TarEntryBinding,
    ZipEntryBinding, PZM_PARITY_MAGIC,
};
use prism_vm::transforms::{paeth2d_encode, transpose_encode};

use crate::limits::{check_cluster_id_available, INDEX_FRAME_ID, MAX_CLUSTER_UNCOMP_BYTES};
use crate::{
    build_dct_cluster_frame, classify_payload, collect_paths_sorted, encode_basic_frame,
    encode_optimal_cluster_frame, fastcdc_ranges, generate_random_salt, metadata_mode_mtime,
    peel_in_memory, sibling_temp_path, structural_simhash64, symlink_target_bytes,
    try_peel_top_level, verify_path_with_passphrase, CollectedKind, DctHint, FrameBuilder,
    ImageHint, PackOptions, PackStats, PrePeeledKind, StreamClass, TempFileGuard,
    DCT_ADAPTIVE_BAND_TARGET, MODE_TYPE_DIR, MODE_TYPE_SYMLINK, STREAMING_INGEST_THRESHOLD,
};

const MAX_PEEL_DEPTH: usize = 6;
const DEFAULT_MAX_RAM_MIB: usize = 64;
const MAX_ALLOWED_RAM_MIB: usize = (MAX_CLUSTER_UNCOMP_BYTES as usize) / (1024 * 1024);
/// Keep non-random clusters <= 32 MiB so even 2-3 node v1 DAGs stay strictly under
/// `MAX_CLUSTER_WORKING_SET` (128 MiB) and large single files decode in parallel shards.
const MAX_V1_DAG_SHARD_BYTES: usize = 32 * 1024 * 1024;

#[inline]
fn is_unpackable_cluster_frame(frame: &[u8]) -> bool {
    if frame.starts_with(b"PZS\x07") || frame.starts_with(b"PZX1") || frame.starts_with(b"CMX1") {
        return true;
    }
    let mut cur = 0usize;
    DagRecipe::decode(frame, &mut cur)
        .and_then(|r| r.verify(frame.len().saturating_sub(cur)))
        .is_ok()
}

/// Configuration for [`pack_path_with_max_config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxPackConfig {
    /// Deterministic refinement budget (candidate codec/order trials across clusters).
    pub work_budget: u32,
    /// Optional wall-clock limit for refinement passes (fast baseline always completes).
    pub time_budget_secs: Option<f64>,
    /// Maximum solid cluster target in MiB (`1..=128`, bounded by decoder cap).
    pub max_ram_mib: usize,
    /// Phase 2B ablation switches (all enabled by default under `--profile max`).
    pub enable_c03: bool,
    pub enable_c03_tree: bool,
    pub enable_ccst: bool,
    pub enable_ccst_vl: bool,
    pub enable_page_ccst: bool,
    pub enable_bcj_bwt: bool,
    pub enable_cm_max: bool,
    pub enable_peel: bool,
}

impl Default for MaxPackConfig {
    fn default() -> Self {
        Self {
            work_budget: 256,
            time_budget_secs: None,
            max_ram_mib: DEFAULT_MAX_RAM_MIB,
            enable_c03: true,
            enable_c03_tree: true,
            enable_ccst: true,
            enable_ccst_vl: true,
            enable_page_ccst: true,
            enable_bcj_bwt: true,
            // Symmetric bit-level CM (`cm_max.rs`) is an opt-in engineering comparator only
            // (`--enable-cm-max`); keep `--profile max` fast-restore by default.
            enable_cm_max: false,
            enable_peel: true,
        }
    }
}

/// Extension seam for experimental whole-cluster reversible pre-transforms.
pub trait PreTransformHook: Send + Sync {
    fn name(&self) -> &'static str;
    fn try_encode(&self, raw: &[u8], domain: MaxDomain) -> Option<Vec<u8>>;
}

/// Extension seam for experimental cross-stream replay/residual models.
pub trait ReplayModelHook: Send + Sync {
    fn name(&self) -> &'static str;
    fn try_repack_residuals(&self, raw: &[u8]) -> Option<Vec<u8>>;
}

#[derive(Default)]
pub struct MaxHooks<'a> {
    pub pre_transforms: &'a [&'a dyn PreTransformHook],
    pub replay_models: &'a [&'a dyn ReplayModelHook],
}

/// Fine-grained semantic grouping inside `--profile max` (maps cleanly back to v1 `StreamClass` IDs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaxDomain {
    SourceCode(u8),
    StructuredText(u8),
    CsvTsv,
    SqliteDb,
    Audio,
    Raster,
    PngPixels { bpp: u8, stride: u32 },
    NumericBinary,
    Executable,
    JpegDctGrid,
    DeflateRecipes,
    ReplayResiduals,
    GenericBinary,
    RandomBypass,
}

impl MaxDomain {
    fn wire_class(self) -> StreamClass {
        match self {
            Self::SourceCode(_) => StreamClass::ProseAndCode,
            Self::StructuredText(_) | Self::CsvTsv | Self::SqliteDb => StreamClass::SemiStructuredText,
            Self::Audio | Self::NumericBinary => StreamClass::TypedNumericBinary,
            Self::Raster | Self::PngPixels { .. } => StreamClass::ImagePixels,
            Self::Executable => StreamClass::ExecutableCode,
            Self::JpegDctGrid => StreamClass::JpegDctGrid,
            Self::DeflateRecipes | Self::ReplayResiduals => StreamClass::ReplayResiduals,
            Self::GenericBinary | Self::RandomBypass => StreamClass::GenericBinary,
        }
    }

    fn is_random(self) -> bool {
        matches!(self, Self::RandomBypass)
    }

    fn is_dct(self) -> bool {
        matches!(self, Self::JpegDctGrid)
    }
}

fn source_ext_group(ext: &str) -> Option<u8> {
    match ext {
        "c" | "h" | "cpp" | "hpp" | "cc" | "cxx" | "hh" => Some(1),
        "rs" => Some(2),
        "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" => Some(3),
        "py" | "pyi" => Some(4),
        "go" => Some(5),
        "html" | "htm" | "css" | "scss" | "sass" | "less" | "svg" => Some(6),
        "md" | "txt" | "rst" | "adoc" | "tex" | "org" => Some(7),
        "toml" | "yaml" | "yml" | "ini" | "cfg" | "conf" | "env" => Some(8),
        "sh" | "bash" | "zsh" | "fish" | "ps1" | "bat" => Some(9),
        "java" | "kt" | "scala" | "cs" | "swift" | "zig" | "lua" | "rb" | "php" | "pl" | "r" => Some(10),
        _ => None,
    }
}

fn structured_ext_group(ext: &str) -> Option<u8> {
    match ext {
        "json" | "jsonl" | "ndjson" => Some(2),
        "xml" | "plist" | "xhtml" => Some(3),
        "sql" | "sqlite" | "db" | "sqlite3" => Some(4),
        "log" => Some(5),
        "obj" | "step" | "stp" | "gcode" => Some(6),
        _ => None,
    }
}

fn classify_max_domain(data: &[u8], hint_ext: &str, check_random: bool) -> MaxDomain {
    if check_random && is_incompressible_random(data) {
        return MaxDomain::RandomBypass;
    }
    if data.len() >= 16 && data.starts_with(b"SQLite format 3\0") {
        return MaxDomain::SqliteDb;
    }
    if matches!(hint_ext, "csv" | "tsv") {
        return MaxDomain::CsvTsv;
    }
    if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WAVE"
        || matches!(hint_ext, "wav" | "aif" | "aiff" | "au" | "pcm")
    {
        return MaxDomain::Audio;
    }
    if data.len() >= 6 && data.starts_with(b"\x93NUMPY")
        || matches!(hint_ext, "npy" | "npz" | "fits" | "f32" | "f64" | "i32" | "i64")
    {
        return MaxDomain::NumericBinary;
    }
    if data.len() >= 26 && data.starts_with(b"BM")
        || data.starts_with(b"P5\n")
        || data.starts_with(b"P6\n")
        || data.starts_with(b"P5\r")
        || data.starts_with(b"P6\r")
        || data.starts_with(b"II*\0")
        || data.starts_with(b"MM\0*")
        || matches!(hint_ext, "bmp" | "pgm" | "ppm" | "tif" | "tiff")
    {
        return MaxDomain::Raster;
    }
    if let Some(g) = source_ext_group(hint_ext) {
        // Still allow actual binary executable magics to override misnamed extensions.
        if matches!(classify_payload(data, hint_ext), StreamClass::ExecutableCode) {
            return MaxDomain::Executable;
        }
        return MaxDomain::SourceCode(g);
    }
    if let Some(g) = structured_ext_group(hint_ext) {
        return MaxDomain::StructuredText(g);
    }
    match classify_payload(data, hint_ext) {
        StreamClass::ExecutableCode => MaxDomain::Executable,
        StreamClass::SemiStructuredText => MaxDomain::StructuredText(0),
        StreamClass::ProseAndCode => MaxDomain::SourceCode(0),
        StreamClass::ImagePixels => MaxDomain::Raster,
        StreamClass::TypedNumericBinary => MaxDomain::NumericBinary,
        StreamClass::ReplayResiduals => MaxDomain::ReplayResiduals,
        StreamClass::JpegDctGrid => MaxDomain::JpegDctGrid,
        StreamClass::GenericBinary => MaxDomain::GenericBinary,
    }
}

fn encode_raw_identity_frame(raw: &[u8]) -> Vec<u8> {
    let recipe = DagRecipe {
        nodes: vec![DagNode {
            op: Opcode::Identity,
            out_len: raw.len() as u32,
            params: Vec::new(),
            inputs: vec![InputRef::RawSlice {
                offset: 0,
                len: raw.len() as u32,
            }],
        }],
    };
    let mut out = Vec::with_capacity(raw.len() + 16);
    recipe.encode(&mut out);
    out.extend_from_slice(raw);
    out
}

fn fast_serialized_len(slice: &[u8], domain: MaxDomain) -> u64 {
    if slice.is_empty() {
        return 0;
    }
    if domain.is_random() {
        return (slice.len() + 12) as u64;
    }
    // Real serialized PZS v7 fast frame length (includes all headers, tables, CRC32C).
    let comp = v7::compress(slice, 3);
    comp.len().min(slice.len() + 12) as u64
}

fn encode_best_for_xform(buf: &[u8], max_ram_mib: usize, enable_cm_max: bool) -> Vec<u8> {
    let mut best = v7::compress(buf, 3);
    let id_cap = buf.len() + 12;
    if best.len() > id_cap {
        best = encode_raw_identity_frame(buf);
    }
    if buf.len() <= 8 * 1024 * 1024 {
        if let Some(b) = compress_with_route(buf, 22, RouteDecision::BwtCm, true) {
            if b.len() < best.len() {
                best = b;
            }
        }
    }
    if let Some(d) = compress_with_route(buf, 22, RouteDecision::LzDense, true) {
        if d.len() < best.len() {
            best = d;
        }
    }
    if enable_cm_max && buf.len() <= 32 * 1024 * 1024 {
        if let Some(cmx) = crate::xforms::wrap_cmx(buf, max_ram_mib) {
            if cmx.len() < best.len() {
                best = cmx;
            }
        }
    }
    best
}

fn estimate_domain_group_l9(domain: MaxDomain, buf: &[u8], l3_len: u64) -> u64 {
    let raw_cap = (buf.len() + 12) as u64;
    let mut best = l3_len.min(raw_cap);
    let cand = match domain {
        MaxDomain::Executable => compress_with_route(buf, 9, RouteDecision::BcjLz, true)
            .or_else(|| compress_with_route(buf, 9, RouteDecision::LzDense, true)),
        MaxDomain::DeflateRecipes
        | MaxDomain::ReplayResiduals
        | MaxDomain::SourceCode(_)
        | MaxDomain::StructuredText(_)
        | MaxDomain::CsvTsv
        | MaxDomain::SqliteDb => {
            if buf.len() <= 8 * 1024 * 1024 {
                compress_with_route(buf, 9, RouteDecision::BwtCm, true)
                    .or_else(|| compress_with_route(buf, 9, RouteDecision::LzDense, true))
            } else {
                compress_with_route(buf, 9, RouteDecision::LzDense, true)
            }
        }
        _ => Some(v7::compress(buf, 9)),
    };
    if let Some(c) = cand {
        best = best.min(c.len() as u64);
    }
    best
}

fn estimate_parts_serialized(
    dedup_map: &HashMap<[u8; 32], u32>,
    parts: &[(&[u8], MaxDomain)],
    raw_threshold: Option<u64>,
) -> u64 {
    // Group unique chunks by domain before measuring, matching `build_clusters()`
    // so multi-entry containers (ZIP/OOXML/PDF/TAR) credit cross-entry homology
    // and pay one frame header per domain rather than one per inner entry.
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    let mut by_domain: Vec<(MaxDomain, Vec<u8>)> = Vec::new();
    let mut dom_pos: HashMap<MaxDomain, usize> = HashMap::new();
    let mut total_uncomp = 0usize;
    for &(part, domain) in parts {
        if part.is_empty() {
            continue;
        }
        for (s, e) in fastcdc_ranges(part) {
            let sl = &part[s..e];
            if sl.is_empty() {
                continue;
            }
            let d = sha256(sl);
            if dedup_map.contains_key(&d) || !seen.insert(d) {
                continue;
            }
            let idx = *dom_pos.entry(domain).or_insert_with(|| {
                let i = by_domain.len();
                by_domain.push((domain, Vec::new()));
                i
            });
            total_uncomp += sl.len();
            by_domain[idx].1.extend_from_slice(sl);
        }
    }
    let mut l3_lens: Vec<u64> = Vec::with_capacity(by_domain.len());
    let mut total_l3: u64 = 0;
    for (domain, buf) in &by_domain {
        let est = if domain.is_random() {
            (buf.len() + 12) as u64
        } else {
            let comp = v7::compress(buf, 3);
            comp.len().min(buf.len() + 12) as u64
        };
        l3_lens.push(est);
        total_l3 += est;
    }
    // Fast path: if L3 already beats raw_threshold, accept without paying L9 probe cost.
    // Otherwise check real L9 serialized frames (BwtCm / BcjLz / LzDense) so strong
    // peels (e.g. .tar.gz Go binaries, XML-heavy .xlsx, German .txt.gz) are judged fairly.
    if let Some(thresh) = raw_threshold {
        if total_l3 < thresh || total_uncomp > 24 * 1024 * 1024 {
            return total_l3;
        }
        let mut total_l9: u64 = 0;
        for ((domain, buf), l3_len) in by_domain.iter().zip(l3_lens) {
            if domain.is_random() {
                total_l9 += l3_len;
            } else {
                total_l9 += estimate_domain_group_l9(*domain, buf, l3_len);
            }
        }
        return total_l9;
    }
    total_l3
}

struct MaxChunkItem {
    chunk_id: u32,
    domain: MaxDomain,
    ext_key: u16,
    group_simhash: u64,
    origin_group: u32,
    origin_size: u64,
    seq_in_group: u32,
    img_hint: Option<ImageHint>,
    dct_hint: Option<DctHint>,
    bytes: Vec<u8>,
}

struct MaxCluster {
    cluster_id: u32,
    domain: MaxDomain,
    img_hint: Option<ImageHint>,
    items: Vec<MaxChunkItem>,
    raw: Vec<u8>,
    chunk_lens: Vec<usize>,
    dct_hints: Vec<Option<DctHint>>,
    best_frame: Vec<u8>,
    best_winning_v7: Option<RouteDecision>,
}

struct MaxPackEngine {
    cluster_target: usize,
    workers: usize,
    enable_c03: bool,
    enable_c03_tree: bool,
    enable_ccst_vl: bool,
    enable_page_ccst: bool,
    enable_peel: bool,
    dedup_map: HashMap<[u8; 32], u32>,
    c03_recipes: HashMap<u32, crate::c03_replay::C03RecipeTokens>,
    chunk_descriptors: Vec<ChunkDescriptor>,
    next_origin_group: u32,
    pending: Vec<MaxChunkItem>,
    canonical_expanded_bytes: u64,
    dedup_saved_bytes: u64,
    containers_peeled: usize,
    pdf_streams_peeled: usize,
    jpegs_peeled: usize,
}

impl MaxPackEngine {
    fn new(cluster_target: usize, cfg: &MaxPackConfig) -> Self {
        let workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1);
        Self {
            cluster_target: cluster_target.clamp(64 * 1024, MAX_CLUSTER_UNCOMP_BYTES as usize),
            workers,
            enable_c03: cfg.enable_c03,
            enable_c03_tree: cfg.enable_c03_tree,
            enable_ccst_vl: cfg.enable_ccst_vl,
            enable_page_ccst: cfg.enable_page_ccst,
            enable_peel: cfg.enable_peel,
            dedup_map: HashMap::new(),
            c03_recipes: HashMap::new(),
            chunk_descriptors: Vec::new(),
            next_origin_group: 0,
            pending: Vec::new(),
            canonical_expanded_bytes: 0,
            dedup_saved_bytes: 0,
            containers_peeled: 0,
            pdf_streams_peeled: 0,
            jpegs_peeled: 0,
        }
    }

    fn intern_deflate_recipe(&mut self, recipe: &[u8], plaintext: &[u8]) -> std::io::Result<u32> {
        let converted = if self.enable_c03_tree {
            crate::c03_replay::convert_recipe_to_c03_v3(recipe, plaintext)
        } else {
            None
        };
        let stored = converted.as_deref().unwrap_or(recipe);
        let cid = self.intern_atom(stored, MaxDomain::DeflateRecipes, None)?;
        if self.enable_c03 && !self.c03_recipes.contains_key(&cid) {
            if let Some(tok) = crate::c03_replay::split_recipe_with_plaintext(stored, plaintext) {
                self.c03_recipes.insert(cid, tok);
            }
        }
        Ok(cid)
    }

    fn alloc_group_id(&mut self) -> u32 {
        let g = self.next_origin_group;
        self.next_origin_group = self.next_origin_group.wrapping_add(1);
        g
    }

    fn ext_key_for(ext: &str) -> u16 {
        let mut h = 0x811Cu16;
        for b in ext.bytes() {
            h ^= b as u16;
            h = h.wrapping_mul(0x0101);
        }
        h
    }

    fn intern_chunk(
        &mut self,
        bytes: &[u8],
        domain: MaxDomain,
        ext_key: u16,
        group_simhash: u64,
        origin_group: u32,
        origin_size: u64,
        seq_in_group: u32,
        img_hint: Option<ImageHint>,
        dct_hint: Option<DctHint>,
    ) -> std::io::Result<u32> {
        self.canonical_expanded_bytes += bytes.len() as u64;
        let digest = sha256(bytes);
        if let Some(&existing) = self.dedup_map.get(&digest) {
            self.dedup_saved_bytes += bytes.len() as u64;
            return Ok(existing);
        }
        if self.chunk_descriptors.len() >= u32::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "resource limit: chunk count reached u32::MAX",
            ));
        }
        let chunk_id = self.chunk_descriptors.len() as u32;
        self.chunk_descriptors.push(ChunkDescriptor {
            cluster_id: 0,
            offset_in_cluster: 0,
            len: bytes.len() as u32,
        });
        self.dedup_map.insert(digest, chunk_id);
        self.pending.push(MaxChunkItem {
            chunk_id,
            domain,
            ext_key,
            group_simhash,
            origin_group,
            origin_size,
            seq_in_group,
            img_hint,
            dct_hint,
            bytes: bytes.to_vec(),
        });
        Ok(chunk_id)
    }

    fn intern_atom(&mut self, bytes: &[u8], domain: MaxDomain, img_hint: Option<ImageHint>) -> std::io::Result<u32> {
        let g = self.alloc_group_id();
        let sh = structural_simhash64(bytes);
        self.intern_chunk(bytes, domain, 0, sh, g, bytes.len() as u64, 0, img_hint, None)
    }

    fn intern_fastcdc(&mut self, bytes: &[u8], domain: MaxDomain, ext: &str, img_hint: Option<ImageHint>) -> std::io::Result<Vec<u32>> {
        if bytes.is_empty() {
            return Ok(Vec::new());
        }
        let group_id = self.alloc_group_id();
        let group_sh = structural_simhash64(bytes);
        let ext_key = Self::ext_key_for(ext);
        let origin_sz = bytes.len() as u64;
        let ranges = if let Some(hint) = img_hint {
            let stride = hint.stride as usize;
            let mut out = Vec::new();
            if stride > 0 {
                let rows_per_band = (256 * 1024 / stride).max(1);
                let band_bytes = rows_per_band * stride;
                let mut pos = 0usize;
                while pos < bytes.len() {
                    let end = (pos + band_bytes).min(bytes.len());
                    out.push((pos, end));
                    pos = end;
                }
            } else {
                out = fastcdc_ranges(bytes);
            }
            out
        } else {
            fastcdc_ranges(bytes)
        };
        let mut ids = Vec::with_capacity(ranges.len());
        for (seq, (s, e)) in ranges.into_iter().enumerate() {
            ids.push(self.intern_chunk(
                &bytes[s..e],
                domain,
                ext_key,
                group_sh,
                group_id,
                origin_sz,
                seq as u32,
                img_hint,
                None,
            )?);
        }
        Ok(ids)
    }

    fn intern_dct_grid(
        &mut self,
        grid_le: &[u8],
        blocks_w: u16,
        blocks_h: u16,
        quant: Option<[u16; 64]>,
    ) -> std::io::Result<Vec<u32>> {
        let g = self.alloc_group_id();
        let row_bytes = (blocks_w as usize).saturating_mul(128);
        if row_bytes == 0 || grid_le.len() < row_bytes {
            let id = self.intern_chunk(grid_le, MaxDomain::JpegDctGrid, 0, 0, g, grid_le.len() as u64, 0, None, None)?;
            return Ok(vec![id]);
        }
        let target_rows = (DCT_ADAPTIVE_BAND_TARGET / row_bytes).max(1).min(u16::MAX as usize);
        let mut ids = Vec::new();
        let mut row = 0usize;
        let total_rows = blocks_h as usize;
        let mut seq = 0u32;
        while row < total_rows {
            let take = target_rows.min(total_rows - row);
            let s = row * row_bytes;
            let e = (row + take) * row_bytes;
            if e > grid_le.len() {
                break;
            }
            let hint = Some(DctHint {
                blocks_w,
                blocks_h: take as u16,
                quant,
            });
            ids.push(self.intern_chunk(
                &grid_le[s..e],
                MaxDomain::JpegDctGrid,
                0,
                0,
                g,
                grid_le.len() as u64,
                seq,
                None,
                hint,
            )?);
            row += take;
            seq += 1;
        }
        Ok(ids)
    }

    fn peel_pays_exact(&self, raw_bytes: &[u8], parts: &[(&[u8], MaxDomain)]) -> bool {
        let raw_domain = classify_max_domain(raw_bytes, "", true);
        let raw_est = estimate_parts_serialized(&self.dedup_map, &[(raw_bytes, raw_domain)], None);
        let peeled_est = estimate_parts_serialized(&self.dedup_map, parts, Some(raw_est));
        peeled_est < raw_est
    }

    fn ingest_deflate_payload(
        &mut self,
        raw_bytes: &[u8],
        plaintext: &[u8],
        recipe: &[u8],
        hint_ext: &str,
        depth: usize,
    ) -> std::io::Result<Option<FileFormula>> {
        let nested_peeled = if depth < MAX_PEEL_DEPTH {
            let inner_ext = if hint_ext == "tgz" || hint_ext == "gz" {
                "tar"
            } else {
                ""
            };
            let p = try_peel_top_level(plaintext, inner_ext);
            if matches!(p, PrePeeledKind::Tar(_) | PrePeeledKind::Pdf(_) | PrePeeledKind::Zip(_) | PrePeeledKind::PdfImages { .. }) {
                Some((p, inner_ext))
            } else {
                None
            }
        } else {
            None
        };

        let plain_dom = classify_max_domain(plaintext, "", true);
        let raw_dom = classify_max_domain(raw_bytes, hint_ext, false);
        let raw_est = fast_serialized_len(raw_bytes, raw_dom);

        if let Some((np, inner_ext)) = nested_peeled {
            // Check real serialized cost of peeling the deflate stream AND its inner container!
            let flat_est = estimate_parts_serialized(
                &self.dedup_map,
                &[(plaintext, plain_dom), (recipe, MaxDomain::DeflateRecipes)],
                Some(raw_est),
            );
            let inner_pays = match &np {
                PrePeeledKind::Tar(tar) => {
                    let mut tparts: Vec<(&[u8], MaxDomain)> =
                        vec![(&tar.gap_blob, MaxDomain::ReplayResiduals), (recipe, MaxDomain::DeflateRecipes)];
                    for e in &tar.entries {
                        tparts.push((&e.inner_bytes, classify_max_domain(&e.inner_bytes, &e.hint_ext, true)));
                    }
                    let nested_est = estimate_parts_serialized(&self.dedup_map, &tparts, Some(raw_est.min(flat_est)));
                    nested_est < raw_est && nested_est <= flat_est
                }
                _ => flat_est < raw_est,
            };
            if inner_pays {
                self.containers_peeled += 1;
                let inner_formula = Box::new(self.ingest_pre_peeled(plaintext, inner_ext, np, depth + 1)?);
                let recipe_chunk = self.intern_deflate_recipe(recipe, plaintext)?;
                return Ok(Some(FileFormula::PeeledDeflateNested {
                    inner_formula,
                    recipe_chunk,
                    original_len: raw_bytes.len() as u32,
                }));
            }
        }

        if self.peel_pays_exact(
            raw_bytes,
            &[(plaintext, plain_dom), (recipe, MaxDomain::DeflateRecipes)],
        ) {
            self.containers_peeled += 1;
            let canonical_chunks = self.intern_fastcdc(plaintext, plain_dom, "", None)?;
            let recipe_chunk = self.intern_deflate_recipe(recipe, plaintext)?;
            return Ok(Some(FileFormula::PeeledDeflate {
                canonical_chunks,
                recipe_chunk,
                original_len: raw_bytes.len() as u32,
            }));
        }
        Ok(None)
    }

    fn ingest_pre_peeled(
        &mut self,
        raw_bytes: &[u8],
        hint_ext: &str,
        peeled: PrePeeledKind,
        depth: usize,
    ) -> std::io::Result<FileFormula> {
        match peeled {
            PrePeeledKind::Png(png) => {
                let stride = png.stride_bytes as usize;
                let rows_per_band = if stride > 0 { (256 * 1024 / stride).max(1) } else { 1 };
                let first_band_end = (rows_per_band * stride).min(png.pixels.len());
                let has_dedup = !png.pixels.is_empty()
                    && self.dedup_map.contains_key(&sha256(&png.pixels[..first_band_end]));
                let profitable = if has_dedup {
                    true
                } else {
                    let f_len = fast_serialized_len(&png.filters, MaxDomain::ReplayResiduals);
                    let r_len = fast_serialized_len(&png.recipe, MaxDomain::ReplayResiduals);
                    let p_len = if stride > 0 && png.pixels.len() % stride == 0 {
                        let (pf, pr) = paeth2d_encode(&png.pixels, png.bpp as usize, stride);
                        let tr = transpose_encode(&pr, png.bpp as usize);
                        let dag_p = encode_paeth_png_dag(&png.pixels, ImageHint { bpp: png.bpp, stride: png.stride_bytes })
                            .map(|b| b.len() as u64)
                            .unwrap_or(u64::MAX);
                        let v7_p = fast_serialized_len(&pf, MaxDomain::ReplayResiduals)
                            + fast_serialized_len(&tr, MaxDomain::Raster);
                        dag_p.min(v7_p)
                    } else {
                        fast_serialized_len(&png.pixels, MaxDomain::Raster)
                    };
                    if f_len + r_len + p_len < raw_bytes.len() as u64 {
                        true
                    } else {
                        let f9 = estimate_domain_group_l9(MaxDomain::ReplayResiduals, &png.filters, f_len);
                        let r9 = estimate_domain_group_l9(MaxDomain::ReplayResiduals, &png.recipe, r_len);
                        let rv2_est = crate::xforms::encode_png_raster_v2_payload(&png.pixels, png.bpp, png.stride_bytes)
                            .map(|b| (14 + b.len()) as u64)
                            .unwrap_or(u64::MAX);
                        let p9 = if stride > 0 && png.pixels.len() % stride == 0 {
                            let (pf, pr) = paeth2d_encode(&png.pixels, png.bpp as usize, stride);
                            let tr = transpose_encode(&pr, png.bpp as usize);
                            let pf_est = estimate_domain_group_l9(MaxDomain::ReplayResiduals, &pf, fast_serialized_len(&pf, MaxDomain::ReplayResiduals));
                            let tr_est = estimate_domain_group_l9(MaxDomain::Raster, &tr, fast_serialized_len(&tr, MaxDomain::Raster));
                            p_len.min(pf_est + tr_est).min(rv2_est)
                        } else {
                            estimate_domain_group_l9(MaxDomain::Raster, &png.pixels, p_len).min(rv2_est)
                        };
                        f9 + r9 + p9 < raw_bytes.len() as u64
                    }
                };
                if profitable {
                    self.containers_peeled += 1;
                    let filter_chunk =
                        self.intern_atom(&png.filters, MaxDomain::ReplayResiduals, None)?;
                    let hint = ImageHint {
                        bpp: png.bpp,
                        stride: png.stride_bytes,
                    };
                    let pixel_chunks = self.intern_fastcdc(
                        &png.pixels,
                        MaxDomain::PngPixels {
                            bpp: png.bpp,
                            stride: png.stride_bytes,
                        },
                        "png",
                        Some(hint),
                    )?;
                    let recipe_chunk =
                        self.intern_atom(&png.recipe, MaxDomain::ReplayResiduals, None)?;
                    return Ok(FileFormula::PeeledPng {
                        bpp: png.bpp,
                        stride_bytes: png.stride_bytes,
                        ycocg: png.ycocg,
                        filter_chunk,
                        pixel_chunks,
                        recipe_chunk,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::JpegV2(jpg) => {
                let has_dedup = jpg
                    .components
                    .iter()
                    .any(|c| !c.grid_le.is_empty() && self.dedup_map.contains_key(&sha256(&c.grid_le)));
                let profitable = if has_dedup {
                    true
                } else {
                    let mut est = prism_vm::rans::rans_encode_4x(&jpg.recipe).len() + 48;
                    let qts = jpeg_component_quant_tables(raw_bytes)
                        .filter(|q| q.len() == jpg.components.len());
                    for (ci, comp) in jpg.components.iter().enumerate() {
                        if let Some(a) = qts.as_ref().and_then(|q| {
                            prism_vm::dct_adaptive::dct_adaptive_encode(
                                &comp.grid_le,
                                comp.blocks_w as usize,
                                comp.blocks_h as usize,
                                &q[ci],
                            )
                        }) {
                            est += a.len() + 140;
                        } else if let Some(p) = prism_vm::dct_spatial::dct_spatial_encode(
                            &comp.grid_le,
                            comp.blocks_w as usize,
                            comp.blocks_h as usize,
                        ) {
                            est += p.dc_packed.len()
                                + p.eob_packed.len()
                                + p.ac_packed.len()
                                + p.eob_nz_packed.len()
                                + p.extra_bits.len()
                                + 16;
                        } else {
                            est = usize::MAX;
                            break;
                        }
                    }
                    est < raw_bytes.len()
                };
                if profitable {
                    self.containers_peeled += 1;
                    self.jpegs_peeled += 1;
                    let mut comp_grid_chunks = Vec::with_capacity(jpg.components.len());
                    let qts = jpeg_component_quant_tables(raw_bytes)
                        .filter(|q| q.len() == jpg.components.len());
                    for (ci, comp) in jpg.components.into_iter().enumerate() {
                        let quant = qts.as_ref().map(|q| q[ci]);
                        comp_grid_chunks.push(self.intern_dct_grid(
                            &comp.grid_le,
                            comp.blocks_w,
                            comp.blocks_h,
                            quant,
                        )?);
                    }
                    let recipe_chunk =
                        self.intern_atom(&jpg.recipe, MaxDomain::ReplayResiduals, None)?;
                    return Ok(FileFormula::PeeledJpegV2 {
                        comp_grid_chunks,
                        recipe_chunk,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::Zip(z) => {
                let mut parts: Vec<(&[u8], MaxDomain)> =
                    vec![(&z.gap_blob, MaxDomain::ReplayResiduals)];
                for e in &z.entries {
                    parts.push((&e.inner_bytes, classify_max_domain(&e.inner_bytes, "", true)));
                    if let Some(rc) = &e.deflate_recipe {
                        parts.push((rc, MaxDomain::DeflateRecipes));
                    }
                }
                if self.peel_pays_exact(raw_bytes, &parts) {
                    self.containers_peeled += 1;
                    let gap_blob_chunk =
                        self.intern_atom(&z.gap_blob, MaxDomain::ReplayResiduals, None)?;
                    let mut bindings = Vec::with_capacity(z.entries.len());
                    for e in z.entries {
                        let inner_formula =
                            Box::new(self.ingest_bytes(&e.inner_bytes, "", depth + 1)?);
                        let deflate_recipe_chunk = match e.deflate_recipe.as_ref() {
                            Some(rc) => Some(self.intern_deflate_recipe(rc, &e.inner_bytes)?),
                            None => None,
                        };
                        bindings.push(ZipEntryBinding {
                            prefix_gap_chunk: gap_blob_chunk,
                            prefix_offset: e.prefix_offset,
                            prefix_len: e.prefix_len,
                            is_deflated: e.is_deflated,
                            inner_formula,
                            deflate_recipe_chunk,
                            expected_compressed_len: e.compressed_len,
                        });
                    }
                    return Ok(FileFormula::PeeledZip {
                        gap_blob_chunk,
                        entries: bindings,
                        suffix_offset: z.suffix_offset,
                        suffix_len: z.suffix_len,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::Pdf(mut pdf) => {
                // Skip giant individual PDF streams (e.g. >8 MiB solid image masks) when total
                // expansion exceeds 24 MiB so the remaining streams still peel under resource caps.
                let sum_plain: usize = pdf.segments.iter().map(|s| s.peeled.plaintext.len()).sum();
                if sum_plain > 24 * 1024 * 1024 && pdf.segments.iter().any(|s| s.peeled.plaintext.len() > 8 * 1024 * 1024) {
                    if let Some(capped) = peel_pdf_verified_capped(raw_bytes, 8 * 1024 * 1024) {
                        pdf = capped;
                    }
                }
                let has_nested = depth < MAX_PEEL_DEPTH
                    && pdf.segments.iter().any(|s| {
                        let b = &s.peeled.plaintext;
                        (b.len() >= 16 && b[..b.len().min(512)].windows(5).any(|w| w == b"%PDF-"))
                            || b.starts_with(b"PK\x03\x04")
                            || b.starts_with(&[0x1F, 0x8B, 0x08])
                            || b.starts_with(b"\x89PNG\r\n\x1a\n")
                            || (b.len() >= 64 && b[0] == 0xFF && b[1] == 0xD8)
                    });
                let mut parts: Vec<(&[u8], MaxDomain)> =
                    vec![(&pdf.gap_blob, MaxDomain::SourceCode(0))];
                for seg in &pdf.segments {
                    parts.push((
                        &seg.peeled.plaintext,
                        classify_max_domain(&seg.peeled.plaintext, "", true),
                    ));
                    parts.push((&seg.peeled.recipe, MaxDomain::DeflateRecipes));
                }
                // Also accept nested PDF containers (e.g. `obj 1` -> `%PDF-1.7` -> `.xlsx`/Flate)
                // when peeling the top PDF exposes embedded containers even if flat estimate is close.
                if has_nested || self.peel_pays_exact(raw_bytes, &parts) {
                    self.containers_peeled += 1;
                    self.pdf_streams_peeled += pdf.segments.len();
                    let gap_blob_chunk =
                        self.intern_atom(&pdf.gap_blob, MaxDomain::SourceCode(0), None)?;
                    if has_nested {
                        let mut seg_bindings = Vec::with_capacity(pdf.segments.len());
                        for seg in pdf.segments {
                            let inner_formula =
                                Box::new(self.ingest_bytes(&seg.peeled.plaintext, "", depth + 1)?);
                            let recipe_chunk =
                                self.intern_deflate_recipe(&seg.peeled.recipe, &seg.peeled.plaintext)?;
                            seg_bindings.push(NestedPdfSegmentBinding {
                                prefix_offset: seg.prefix_offset,
                                prefix_len: seg.prefix_len,
                                inner_formula,
                                recipe_chunk,
                                expected_compressed_len: seg.compressed_len,
                            });
                        }
                        return Ok(FileFormula::PeeledPdfNested {
                            gap_blob_chunk,
                            segments: seg_bindings,
                            suffix_offset: pdf.suffix_offset,
                            suffix_len: pdf.suffix_len,
                            original_len: raw_bytes.len() as u32,
                        });
                    }
                    let mut seg_bindings = Vec::with_capacity(pdf.segments.len());
                    for seg in pdf.segments {
                        let dom = classify_max_domain(&seg.peeled.plaintext, "", true);
                        let canonical_chunks =
                            self.intern_fastcdc(&seg.peeled.plaintext, dom, "", None)?;
                        let recipe_chunk =
                            self.intern_deflate_recipe(&seg.peeled.recipe, &seg.peeled.plaintext)?;
                        seg_bindings.push(SegmentedStreamBinding {
                            prefix_offset: seg.prefix_offset,
                            prefix_len: seg.prefix_len,
                            canonical_chunks,
                            recipe_chunk,
                            expected_compressed_len: seg.compressed_len,
                        });
                    }
                    return Ok(FileFormula::PeeledPdf {
                        gap_blob_chunk,
                        segments: seg_bindings,
                        suffix_offset: pdf.suffix_offset,
                        suffix_len: pdf.suffix_len,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::PdfImages { base, base_peeled, images } => {
                let base_formula = self.ingest_pre_peeled(&base, "pdf", *base_peeled, depth + 1)?;
                let mut inserts = Vec::with_capacity(images.len());
                let mut removed = 0usize;
                for (start, len, jpg) in images {
                    let img = &raw_bytes[start..start + len];
                    let inner =
                        self.ingest_pre_peeled(img, "jpg", PrePeeledKind::JpegV2(jpg), depth + 1)?;
                    inserts.push(SpliceInsert {
                        at: (start - removed) as u32,
                        inner: Box::new(inner),
                        expected_len: len as u32,
                    });
                    removed += len;
                }
                return Ok(FileFormula::Spliced {
                    base: Box::new(base_formula),
                    inserts,
                    original_len: raw_bytes.len() as u32,
                });
            }
            PrePeeledKind::Tar(tar) => {
                let mut parts: Vec<(&[u8], MaxDomain)> =
                    vec![(&tar.gap_blob, MaxDomain::ReplayResiduals)];
                for e in &tar.entries {
                    parts.push((
                        &e.inner_bytes,
                        classify_max_domain(&e.inner_bytes, &e.hint_ext, true),
                    ));
                }
                if self.peel_pays_exact(raw_bytes, &parts) {
                    self.containers_peeled += 1;
                    let gap_blob_chunk =
                        self.intern_atom(&tar.gap_blob, MaxDomain::ReplayResiduals, None)?;
                    let mut entries = Vec::with_capacity(tar.entries.len());
                    for e in tar.entries {
                        let expected_len = e.inner_bytes.len() as u32;
                        let inner_formula =
                            Box::new(self.ingest_bytes(&e.inner_bytes, &e.hint_ext, depth + 1)?);
                        entries.push(TarEntryBinding {
                            prefix_offset: e.prefix_offset,
                            prefix_len: e.prefix_len,
                            inner_formula,
                            expected_len,
                        });
                    }
                    return Ok(FileFormula::PeeledTar {
                        gap_blob_chunk,
                        entries,
                        suffix_offset: tar.suffix_offset,
                        suffix_len: tar.suffix_len,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::Gzip(gz) => {
                if let Some(f) =
                    self.ingest_deflate_payload(raw_bytes, &gz.plaintext, &gz.recipe, hint_ext, depth)?
                {
                    return Ok(f);
                }
            }
            PrePeeledKind::Zlib(zl) => {
                if let Some(f) =
                    self.ingest_deflate_payload(raw_bytes, &zl.plaintext, &zl.recipe, hint_ext, depth)?
                {
                    return Ok(f);
                }
            }
            PrePeeledKind::Raw => {}
        }
        let dom = classify_max_domain(raw_bytes, hint_ext, true);
        let ids = self.intern_fastcdc(raw_bytes, dom, hint_ext, None)?;
        Ok(FileFormula::DirectChunks(ids))
    }

    fn ingest_bytes(&mut self, bytes: &[u8], hint_ext: &str, depth: usize) -> std::io::Result<FileFormula> {
        let peeled = if self.enable_peel && depth < MAX_PEEL_DEPTH && !is_incompressible_random(bytes) {
            try_peel_top_level(bytes, hint_ext)
        } else {
            PrePeeledKind::Raw
        };
        self.ingest_pre_peeled(bytes, hint_ext, peeled, depth)
    }

    fn ingest_large_file_streaming(
        &mut self,
        path: &Path,
        hint_ext: &str,
    ) -> std::io::Result<(u64, [u8; 32], FileFormula)> {
        let f = File::open(path)?;
        let mut reader = BufReader::with_capacity(256 * 1024, f);
        let mut hasher = Sha256::new();
        let mut total_size: u64 = 0;
        let mut chunk_ids: Vec<u32> = Vec::new();
        let mut window = vec![0u8; 2 * 1024 * 1024];
        let mut dom_opt: Option<MaxDomain> = None;

        loop {
            let mut filled = 0usize;
            while filled < window.len() {
                let n = reader.read(&mut window[filled..])?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled == 0 {
                break;
            }
            let slice = &window[..filled];
            hasher.update(slice);
            total_size += filled as u64;
            let dom = *dom_opt.get_or_insert_with(|| classify_max_domain(slice, hint_ext, true));
            let ids = self.intern_fastcdc(slice, dom, hint_ext, None)?;
            chunk_ids.extend_from_slice(&ids);
        }

        Ok((total_size, hasher.finalize(), FileFormula::DirectChunks(chunk_ids)))
    }

    fn build_clusters(&mut self) -> Result<Vec<MaxCluster>, String> {
        let mut pending = std::mem::take(&mut self.pending);
        pending.sort_by_key(|it| (it.domain, it.ext_key, it.group_simhash, it.origin_group, it.seq_in_group, it.chunk_id));

        let mut clusters: Vec<MaxCluster> = Vec::new();
        let mut cur_items: Vec<MaxChunkItem> = Vec::new();
        let mut cur_bytes: usize = 0;
        let mut cur_domain: Option<MaxDomain> = None;
        let mut cur_origin: Option<u32> = None;

        let flush = |items: &mut Vec<MaxChunkItem>, clusters: &mut Vec<MaxCluster>| -> Result<(), String> {
            if items.is_empty() {
                return Ok(());
            }
            let cid = clusters.len() as u32;
            check_cluster_id_available(cid)?;
            let dom = items[0].domain;
            let img_hint = items[0].img_hint;
            let moved = std::mem::take(items);
            let total: usize = moved.iter().map(|i| i.bytes.len()).sum();
            let mut raw = Vec::with_capacity(total);
            let mut chunk_lens = Vec::with_capacity(moved.len());
            let mut dct_hints = Vec::with_capacity(moved.len());
            for it in &moved {
                raw.extend_from_slice(&it.bytes);
                chunk_lens.push(it.bytes.len());
                dct_hints.push(it.dct_hint);
            }
            clusters.push(MaxCluster {
                cluster_id: cid,
                domain: dom,
                img_hint,
                items: moved,
                raw,
                chunk_lens,
                dct_hints,
                best_frame: Vec::new(),
                best_winning_v7: None,
            });
            Ok(())
        };

        for it in pending {
            let max_items = if it.domain.is_dct() { 8 } else { usize::MAX };
            let target = if it.domain.is_random() {
                self.cluster_target.min(16 * 1024 * 1024)
            } else {
                self.cluster_target.min(MAX_V1_DAG_SHARD_BYTES)
            };
            // Keep Audio (WAV/AIFF), Raster (BMP/PGM/PPM/TIFF), CSV/TSV (when CCST-VL enabled),
            // and SQLite DBs (when Page-CCST enabled) per-file so container headers/tables remain clean.
            let split_per_file = (matches!(it.domain, MaxDomain::Audio | MaxDomain::Raster)
                || (self.enable_ccst_vl && matches!(it.domain, MaxDomain::CsvTsv))
                || (self.enable_page_ccst && matches!(it.domain, MaxDomain::SqliteDb)))
                && cur_origin != Some(it.origin_group);
            let split = cur_domain != Some(it.domain)
                || split_per_file
                || (!cur_items.is_empty()
                    && (cur_bytes + it.bytes.len() > target || cur_items.len() >= max_items));
            if split {
                flush(&mut cur_items, &mut clusters)?;
                cur_bytes = 0;
                cur_domain = Some(it.domain);
                cur_origin = Some(it.origin_group);
            }
            cur_bytes += it.bytes.len();
            cur_items.push(it);
        }
        flush(&mut cur_items, &mut clusters)?;
        Ok(clusters)
    }

    fn assign_chunk_descriptors(&mut self, clusters: &[MaxCluster]) {
        for cl in clusters {
            let mut off = 0u32;
            for it in &cl.items {
                let len = it.bytes.len() as u32;
                self.chunk_descriptors[it.chunk_id as usize] = ChunkDescriptor {
                    cluster_id: cl.cluster_id,
                    offset_in_cluster: off,
                    len,
                };
                off += len;
            }
        }
    }
}

fn candidate_routes_for_domain(domain: MaxDomain, raw: &[u8]) -> Vec<RouteDecision> {
    let mut routes = Vec::new();
    let auto = probe_route(raw, 22);
    if !matches!(auto, RouteDecision::Raw) {
        routes.push(auto);
    }
    let extras: &[RouteDecision] = match domain {
        MaxDomain::Audio => &[RouteDecision::Audio, RouteDecision::BwtCm, RouteDecision::LzDense],
        MaxDomain::Raster => &[RouteDecision::RasterV2, RouteDecision::LzDense, RouteDecision::BwtCm],
        MaxDomain::PngPixels { .. } => &[RouteDecision::LzDense, RouteDecision::BwtCm],
        MaxDomain::NumericBinary => &[RouteDecision::NumericVec, RouteDecision::LzDense],
        MaxDomain::Executable => &[RouteDecision::BcjLz, RouteDecision::LzDense, RouteDecision::BwtCm],
        MaxDomain::StructuredText(_) => &[
            RouteDecision::TableV2,
            RouteDecision::Records,
            RouteDecision::BwtCm,
            RouteDecision::LzDense,
            RouteDecision::TextV2Lz,
        ],
        MaxDomain::CsvTsv => &[
            RouteDecision::TableV2,
            RouteDecision::BwtCm,
            RouteDecision::LzDense,
            RouteDecision::Records,
        ],
        MaxDomain::SqliteDb => &[RouteDecision::BwtCm, RouteDecision::LzDense, RouteDecision::NumericVec],
        MaxDomain::SourceCode(_) => &[RouteDecision::BwtCm, RouteDecision::TextV2Lz, RouteDecision::LzDense],
        MaxDomain::DeflateRecipes | MaxDomain::ReplayResiduals => &[RouteDecision::BwtCm, RouteDecision::LzDense],
        MaxDomain::GenericBinary => &[RouteDecision::LzDense, RouteDecision::BwtCm],
        MaxDomain::JpegDctGrid | MaxDomain::RandomBypass => &[],
    };
    for &r in extras {
        if !routes.contains(&r) {
            routes.push(r);
        }
    }
    routes
}

fn encode_baseline_frame(cl: &MaxCluster) -> (Vec<u8>, Option<RouteDecision>) {
    let id_frame = encode_raw_identity_frame(&cl.raw);
    if cl.domain.is_random() {
        return (id_frame, None);
    }
    if cl.domain.is_dct() {
        if let Some(dct) = build_dct_cluster_frame(&cl.raw, &cl.chunk_lens, &cl.dct_hints) {
            if dct.len() < id_frame.len() && is_unpackable_cluster_frame(&dct) {
                return (dct, None);
            }
        }
        return (id_frame, None);
    }
    let v7_fast = v7::compress(&cl.raw, 3);
    if v7_fast.len() < id_frame.len() {
        (v7_fast, Some(probe_route(&cl.raw, 3)))
    } else {
        (id_frame, None)
    }
}

fn encode_paeth_png_dag(raw: &[u8], hint: ImageHint) -> Option<Vec<u8>> {
    let stride = hint.stride as usize;
    if stride == 0 || raw.len() % stride != 0 {
        return None;
    }
    let (filters, residuals) = paeth2d_encode(raw, hint.bpp as usize, stride);
    let mut fb = FrameBuilder::new();
    let nf = fb.add_lz_rans_subgraph(&filters, 72);
    let tr_res = transpose_encode(&residuals, hint.bpp as usize);
    let n_tr = fb.add_lz_mag_subgraph(&tr_res, 144);
    let n_untr = fb.add_node(
        Opcode::Transpose,
        residuals.len(),
        (hint.bpp as u16).to_le_bytes().to_vec(),
        vec![n_tr],
    );
    let mut params = Vec::with_capacity(6);
    params.push(hint.bpp);
    params.extend_from_slice(&hint.stride.to_le_bytes());
    params.push(0);
    fb.add_node(Opcode::Paeth2D, raw.len(), params, vec![nf, n_untr]);
    Some(fb.finish())
}

fn repack_with_order(items: &[MaxChunkItem]) -> (Vec<u8>, Vec<usize>, Vec<Option<DctHint>>) {
    let total: usize = items.iter().map(|i| i.bytes.len()).sum();
    let mut raw = Vec::with_capacity(total);
    let mut lens = Vec::with_capacity(items.len());
    let mut hints = Vec::with_capacity(items.len());
    for it in items {
        raw.extend_from_slice(&it.bytes);
        lens.push(it.bytes.len());
        hints.push(it.dct_hint);
    }
    (raw, lens, hints)
}

/// Pack a file or directory using the anytime monotonic `max` profile.
pub fn pack_path_with_max_config(
    input: &Path,
    output_pzm: &Path,
    opts: &PackOptions,
    cfg: &MaxPackConfig,
    hooks: &MaxHooks<'_>,
) -> Result<PackStats, String> {
    let start = Instant::now();
    let deadline = cfg.time_budget_secs.map(|s| Duration::from_secs_f64(s.max(0.0)));
    let budget_exceeded = |used: u32| -> bool {
        used >= cfg.work_budget || deadline.is_some_and(|d| start.elapsed() >= d)
    };

    let mut paths = Vec::new();
    collect_paths_sorted(input, input, &mut paths).map_err(|e| e.to_string())?;
    let mut ext_col = crate::mac_meta::ExtCollector::scan(input, false)?;
    let ext_fs = paths.iter().any(|c| c.kind != CollectedKind::Regular)
        || ext_col.has_data()
        || !ext_col.xattr_map.is_empty();
    if let Some(parent) = output_pzm.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let cluster_target = cfg.max_ram_mib.clamp(1, MAX_ALLOWED_RAM_MIB) * 1024 * 1024;
    let mut engine = MaxPackEngine::new(cluster_target, cfg);
    let workers = engine.workers;
    let mut entries = Vec::with_capacity(paths.len());
    let mut raw_input_bytes: u64 = 0;

    // Stage 1: parallel pre-peeling in bounded 24 MiB batches + recursive ingest.
    let mut idx = 0usize;
    while idx < paths.len() {
        let item = paths[idx].clone();
        let meta0 = fs::symlink_metadata(&item.disk).map_err(|e| e.to_string())?;
        let (mode0, mtime0) = metadata_mode_mtime(&meta0);
        let (_, msec0, mnsec0) = crate::mac_meta::metadata_mode_mtime_ns(&meta0);
        let f_idx = entries.len() as u32;
        match item.kind {
            CollectedKind::Symlink => {
                let target = symlink_target_bytes(&item.disk).map_err(|e| e.to_string())?;
                raw_input_bytes += target.len() as u64;
                let formula = engine
                    .ingest_pre_peeled(&target, "", PrePeeledKind::Raw, 0)
                    .map_err(|e| e.to_string())?;
                ext_col.record_file(f_idx, &item.rel, msec0, mnsec0, true, None, None);
                entries.push(FileEntry {
                    path: item.rel,
                    original_size: target.len() as u64,
                    mode: MODE_TYPE_SYMLINK | (mode0 & 0o777),
                    mtime: mtime0,
                    sha256: sha256(&target),
                    formula,
                });
                idx += 1;
                continue;
            }
            CollectedKind::EmptyDir => {
                let formula = engine
                    .ingest_pre_peeled(b"", "", PrePeeledKind::Raw, 0)
                    .map_err(|e| e.to_string())?;
                ext_col.record_file(f_idx, &item.rel, msec0, mnsec0, false, None, None);
                entries.push(FileEntry {
                    path: item.rel,
                    original_size: 0,
                    mode: MODE_TYPE_DIR | (mode0 & 0o7777),
                    mtime: mtime0,
                    sha256: sha256(b""),
                    formula,
                });
                idx += 1;
                continue;
            }
            CollectedKind::Regular => {}
        }
        if let Some(canon_idx) = ext_col.lookup_hardlink(&meta0) {
            let canon_sha = entries[canon_idx as usize].sha256;
            raw_input_bytes += meta0.len();
            ext_col.record_file(f_idx, &item.rel, msec0, mnsec0, false, Some(canon_idx), None);
            entries.push(FileEntry {
                path: item.rel,
                original_size: meta0.len(),
                mode: mode0,
                mtime: mtime0,
                sha256: canon_sha,
                formula: FileFormula::DirectChunks(Vec::new()),
            });
            idx += 1;
            continue;
        }
        if crate::mac_meta::is_likely_sparse(&meta0) {
            if let Some((exts, packed, logical_sha)) =
                crate::mac_meta::read_sparse_extents(&item.disk, meta0.len())
                    .map_err(|e| e.to_string())?
            {
                let formula = engine
                    .ingest_pre_peeled(&packed, "", PrePeeledKind::Raw, 0)
                    .map_err(|e| e.to_string())?;
                raw_input_bytes += meta0.len();
                ext_col.register_inode(&meta0, f_idx);
                ext_col.record_file(
                    f_idx,
                    &item.rel,
                    msec0,
                    mnsec0,
                    false,
                    None,
                    Some((meta0.len(), exts)),
                );
                entries.push(FileEntry {
                    path: item.rel,
                    original_size: meta0.len(),
                    mode: mode0,
                    mtime: mtime0,
                    sha256: logical_sha,
                    formula,
                });
                idx += 1;
                continue;
            }
        }
        if meta0.len() > STREAMING_INGEST_THRESHOLD && !peel_in_memory(&item.disk, meta0.len()) {
            let ext0 = item
                .disk
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let (orig_sz, digest, formula) = engine
                .ingest_large_file_streaming(&item.disk, &ext0)
                .map_err(|e| e.to_string())?;
            raw_input_bytes += orig_sz;
            ext_col.register_inode(&meta0, f_idx);
            ext_col.record_file(f_idx, &item.rel, msec0, mnsec0, false, None, None);
            entries.push(FileEntry {
                path: item.rel,
                original_size: orig_sz,
                mode: mode0,
                mtime: mtime0,
                sha256: digest,
                formula,
            });
            idx += 1;
            continue;
        }

        let mut batch_files = Vec::new();
        let mut batch_bytes = 0usize;
        while idx < paths.len() {
            let it = &paths[idx];
            if it.kind != CollectedKind::Regular {
                break;
            }
            let m = fs::symlink_metadata(&it.disk).map_err(|e| e.to_string())?;
            if (crate::mac_meta::hardlink_key(&m).is_some() || crate::mac_meta::is_likely_sparse(&m))
                && !batch_files.is_empty()
            {
                break;
            }
            if m.len() > STREAMING_INGEST_THRESHOLD && !peel_in_memory(&it.disk, m.len()) {
                break;
            }
            if !batch_files.is_empty() && batch_bytes + (m.len() as usize) > 24 * 1024 * 1024 {
                break;
            }
            let (md_mode, md_mtime) = metadata_mode_mtime(&m);
            let (_, md_sec, md_nsec) = crate::mac_meta::metadata_mode_mtime_ns(&m);
            let ext = it
                .disk
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let bytes = fs::read(&it.disk).map_err(|e| e.to_string())?;
            batch_bytes += bytes.len();
            let is_hl_cand = crate::mac_meta::hardlink_key(&m).is_some();
            batch_files.push((it.rel.clone(), ext, bytes, md_mode, md_mtime, md_sec, md_nsec, m));
            idx += 1;
            if is_hl_cand {
                break;
            }
        }

        let mut pre_results: Vec<PrePeeledKind> = Vec::with_capacity(batch_files.len());
        let do_peel = cfg.enable_peel;
        if batch_files.len() == 1 || workers == 1 {
            for (_, ext, bytes, _, _, _, _, _) in &batch_files {
                let p = if !do_peel || is_incompressible_random(bytes) {
                    PrePeeledKind::Raw
                } else {
                    try_peel_top_level(bytes, ext)
                };
                pre_results.push(p);
            }
        } else {
            let mut slots: Vec<Option<PrePeeledKind>> = (0..batch_files.len()).map(|_| None).collect();
            let chunk_sz = batch_files.len().div_ceil(workers);
            thread::scope(|s| {
                let mut f_rem = batch_files.as_slice();
                let mut s_rem = slots.as_mut_slice();
                while !f_rem.is_empty() {
                    let take = chunk_sz.min(f_rem.len());
                    let (fh, ft) = f_rem.split_at(take);
                    let (sh, st) = s_rem.split_at_mut(take);
                    f_rem = ft;
                    s_rem = st;
                    s.spawn(move || {
                        for ((_, ext, bytes, _, _, _, _, _), out_slot) in
                            fh.iter().zip(sh.iter_mut())
                        {
                            *out_slot = Some(if !do_peel || is_incompressible_random(bytes) {
                                PrePeeledKind::Raw
                            } else {
                                try_peel_top_level(bytes, ext)
                            });
                        }
                    });
                }
            });
            for sl in slots {
                pre_results.push(sl.unwrap());
            }
        }

        for ((rel_path, ext, bytes, md_mode, md_mtime, md_sec, md_nsec, md), peeled) in
            batch_files.into_iter().zip(pre_results)
        {
            let cur_idx = entries.len() as u32;
            raw_input_bytes += bytes.len() as u64;
            let digest = sha256(&bytes);
            let formula = engine
                .ingest_pre_peeled(&bytes, &ext, peeled, 0)
                .map_err(|e| e.to_string())?;
            ext_col.register_inode(&md, cur_idx);
            ext_col.record_file(cur_idx, &rel_path, md_sec, md_nsec, false, None, None);
            entries.push(FileEntry {
                path: rel_path,
                original_size: bytes.len() as u64,
                mode: md_mode,
                mtime: md_mtime,
                sha256: digest,
                formula,
            });
        }
    }

    // Stage 2: build global solid semantic clusters.
    let mut clusters = engine.build_clusters()?;

    // Pass 0 (Anytime fast valid baseline across all clusters in parallel).
    if clusters.len() <= 1 || workers == 1 {
        for cl in &mut clusters {
            let (f, w) = encode_baseline_frame(cl);
            cl.best_frame = f;
            cl.best_winning_v7 = w;
        }
    } else {
        let batch = clusters.len().div_ceil(workers);
        thread::scope(|s| {
            let mut rem = clusters.as_mut_slice();
            while !rem.is_empty() {
                let take = batch.min(rem.len());
                let (head, tail) = rem.split_at_mut(take);
                rem = tail;
                s.spawn(move || {
                    for cl in head {
                        let (f, w) = encode_baseline_frame(cl);
                        cl.best_frame = f;
                        cl.best_winning_v7 = w;
                    }
                });
            }
        });
    }

    // Pass 1 (Monotonic budgeted codec tournament, largest clusters first).
    let mut order_by_size: Vec<usize> = (0..clusters.len()).collect();
    order_by_size.sort_by_key(|&i| std::cmp::Reverse(clusters[i].raw.len()));
    let mut work_used: u32 = 0;

    for &ci in &order_by_size {
        if budget_exceeded(work_used) {
            break;
        }
        let cl = &mut clusters[ci];
        if cl.domain.is_random() || cl.domain.is_dct() || cl.raw.len() < 32 {
            continue;
        }
        let mut consider = |cand: Vec<u8>, route: Option<RouteDecision>, clear_v7: bool| {
            if cand.len() < cl.best_frame.len() && is_unpackable_cluster_frame(&cand) {
                cl.best_frame = cand;
                if clear_v7 {
                    cl.best_winning_v7 = None;
                } else if route.is_some() {
                    cl.best_winning_v7 = route;
                }
            }
        };

        // 1a. Strongest PZS v7 codec candidates (L22: EMA16 BwtCm, Dense L22, domain transforms).
        for route in candidate_routes_for_domain(cl.domain, &cl.raw) {
            if budget_exceeded(work_used) {
                break;
            }
            work_used = work_used.saturating_add(1);
            if let Some(cand) = compress_with_route(&cl.raw, 22, route, true) {
                consider(cand, Some(route), false);
            }
        }

        // 1b. Existing prism-vm DAG transforms (`Paeth2D` per `(bpp, stride)`, `StitchMask`, `FloatPlane`, `FieldLz`) + PNG RasterV2.
        if !budget_exceeded(work_used) {
            work_used = work_used.saturating_add(1);
            if let MaxDomain::PngPixels { bpp, stride } = cl.domain {
                if let Some(hint) = cl.img_hint {
                    if let Some(paeth) = encode_paeth_png_dag(&cl.raw, hint) {
                        consider(paeth, None, true);
                    }
                }
                if let Some(rv2) = crate::xforms::encode_png_raster_v2_payload(&cl.raw, bpp, stride) {
                    if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_PNG_RASTER_V2, &cl.raw, &rv2) {
                        consider(pzx, None, true);
                    }
                }
            } else {
                let dag = encode_optimal_cluster_frame(
                    &cl.raw,
                    cl.domain.wire_class(),
                    cl.img_hint,
                    &cl.chunk_lens,
                    &cl.dct_hints,
                    9,
                    144,
                );
                consider(dag, None, true);
            }
        }

        // 1b2. Phase 2C direct CmMax multi-context logistic mixer trial (bounded RAM, non-Audio/PNG/DCT/Random).
        if !budget_exceeded(work_used)
            && cfg.enable_cm_max
            && !matches!(
                cl.domain,
                MaxDomain::Audio | MaxDomain::PngPixels { .. } | MaxDomain::JpegDctGrid | MaxDomain::RandomBypass
            )
            && cl.raw.len() <= 32 * 1024 * 1024
        {
            work_used = work_used.saturating_add(1);
            if let Some(cmx) = crate::xforms::wrap_cmx(&cl.raw, cfg.max_ram_mib) {
                consider(cmx, None, true);
            }
        }

        // 1c. Phase 2B/2C/3C-2 pure-Rust PZX1 reversible pre-transforms (MDL-gated, strictly monotonic).
        if !budget_exceeded(work_used) && matches!(cl.domain, MaxDomain::Audio) && cl.raw.len() <= 32 * 1024 * 1024 {
            work_used = work_used.saturating_add(1);
            if let Some(flc) = crate::wav_flac::encode_wav_flac_payload(&cl.raw) {
                if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_WAV_FLAC, &cl.raw, &flc) {
                    consider(pzx, None, true);
                }
            }
        }
        if !budget_exceeded(work_used)
            && cfg.enable_ccst
            && matches!(
                cl.domain,
                MaxDomain::NumericBinary | MaxDomain::Audio | MaxDomain::Raster | MaxDomain::GenericBinary
            )
            && !cl.raw.starts_with(b"%PDF-")
            && cl.raw.len() >= 512
            && cl.raw.len() <= 32 * 1024 * 1024
        {
            work_used = work_used.saturating_add(1);
            let abs_deadline = deadline.map(|d| start + d);
            if let Some(a06) = crate::a06_a12::encode_a06_a12_payload_with_deadline(&cl.raw, abs_deadline) {
                if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_A06_A12, &cl.raw, &a06) {
                    consider(pzx, None, true);
                }
            }
            let allow_cmx = cfg.enable_cm_max && !matches!(cl.domain, MaxDomain::Audio);
            if cl.raw.len() >= 1024 {
                for xbuf in crate::ccst::try_encode_ccst_candidates(&cl.raw) {
                    let inner = encode_best_for_xform(&xbuf, cfg.max_ram_mib, allow_cmx);
                    if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_CCST, &cl.raw, &inner) {
                        consider(pzx, None, true);
                    }
                }
            }
        }
        if !budget_exceeded(work_used)
            && cfg.enable_ccst_vl
            && matches!(cl.domain, MaxDomain::CsvTsv)
        {
            work_used = work_used.saturating_add(1);
            if cl.raw.len() <= 4 * 1024 * 1024 {
                if let Some(cvt) = crate::cvna_tiny::encode_cvna_tiny_payload(&cl.raw) {
                    if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_CVNA_TINY, &cl.raw, &cvt) {
                        consider(pzx, None, true);
                    }
                }
            }
            if let Some(cvn) = crate::cvna_v3::encode_cvna_v3_payload(&cl.raw) {
                if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_CVNA_V3, &cl.raw, &cvn) {
                    consider(pzx, None, true);
                }
            }
            if let Some(xbuf) = crate::ccst_vl::try_encode_ccst_vl(&cl.raw) {
                let inner = encode_best_for_xform(&xbuf, cfg.max_ram_mib, cfg.enable_cm_max);
                if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_CCST_VL, &cl.raw, &inner) {
                    consider(pzx, None, true);
                }
            }
        }
        if !budget_exceeded(work_used)
            && cfg.enable_page_ccst
            && matches!(cl.domain, MaxDomain::SqliteDb)
        {
            work_used = work_used.saturating_add(1);
            if let Some(xbuf) = crate::page_ccst::try_encode_page_ccst(&cl.raw) {
                let inner = encode_best_for_xform(&xbuf, cfg.max_ram_mib, cfg.enable_cm_max);
                if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_PAGE_CCST, &cl.raw, &inner) {
                    consider(pzx, None, true);
                }
            }
        }
        if !budget_exceeded(work_used)
            && cfg.enable_bcj_bwt
            && matches!(cl.domain, MaxDomain::Executable)
        {
            work_used = work_used.saturating_add(1);
            if let Some(xbuf) = crate::xforms::encode_bcj_payload(&cl.raw) {
                for route in [RouteDecision::BwtCm, RouteDecision::LzDense] {
                    if let Some(inner) = compress_with_route(&xbuf, 22, route, true) {
                        if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_BCJ, &cl.raw, &inner) {
                            consider(pzx, None, true);
                        }
                    }
                }
                if cfg.enable_cm_max && xbuf.len() <= 32 * 1024 * 1024 {
                    if let Some(inner) = crate::xforms::wrap_cmx(&xbuf, cfg.max_ram_mib) {
                        if let Some(pzx) = crate::xforms::wrap_pzx(crate::xforms::XFORM_BCJ, &cl.raw, &inner) {
                            consider(pzx, None, true);
                        }
                    }
                }
            }
        }
        if !budget_exceeded(work_used)
            && cfg.enable_c03
            && matches!(cl.domain, MaxDomain::DeflateRecipes)
            && cl.items.len() >= 2
        {
            let parsed_refs: Option<Vec<&crate::c03_replay::C03RecipeTokens>> = cl
                .items
                .iter()
                .map(|it| engine.c03_recipes.get(&it.chunk_id))
                .collect();
            if let Some(refs) = parsed_refs {
                work_used = work_used.saturating_add(1);
                if let Some(pzx) = crate::c03_replay::encode_c03_parsed(
                    &cl.raw,
                    &refs,
                    |cols| encode_best_for_xform(cols, cfg.max_ram_mib, cfg.enable_cm_max),
                ) {
                    consider(pzx, None, true);
                }
            }
        }

        // 1d. Plug-in hooks for further experimental transforms.
        for hook in hooks.pre_transforms {
            if budget_exceeded(work_used) {
                break;
            }
            work_used = work_used.saturating_add(1);
            if let Some(cand) = hook.try_encode(&cl.raw, cl.domain) {
                consider(cand, None, true);
            }
        }
        if matches!(cl.domain, MaxDomain::ReplayResiduals | MaxDomain::DeflateRecipes) {
            for hook in hooks.replay_models {
                if budget_exceeded(work_used) {
                    break;
                }
                work_used = work_used.saturating_add(1);
                if let Some(cand) = hook.try_repack_residuals(&cl.raw) {
                    consider(cand, None, true);
                }
            }
        }
    }

    // Pass 2 (Optional solid-order refinement on multi-file clusters if budget remains).
    for &ci in &order_by_size {
        if budget_exceeded(work_used) {
            break;
        }
        let cl = &mut clusters[ci];
        if cl.domain.is_random() || cl.domain.is_dct() || cl.raw.len() > 32 * 1024 * 1024 {
            continue;
        }
        let distinct_groups: HashSet<u32> = cl.items.iter().map(|i| i.origin_group).collect();
        if distinct_groups.len() < 2 {
            continue;
        }
        let Some(win_route) = cl.best_winning_v7 else {
            continue;
        };
        work_used = work_used.saturating_add(1);
        let mut alt_items_idx: Vec<usize> = (0..cl.items.len()).collect();
        alt_items_idx.sort_by_key(|&k| {
            let it = &cl.items[k];
            (it.origin_size, it.ext_key, it.origin_group, it.seq_in_group, it.chunk_id)
        });
        let alt_items: Vec<&MaxChunkItem> = alt_items_idx.iter().map(|&k| &cl.items[k]).collect();
        let total: usize = alt_items.iter().map(|i| i.bytes.len()).sum();
        let mut alt_raw = Vec::with_capacity(total);
        for it in &alt_items {
            alt_raw.extend_from_slice(&it.bytes);
        }
        if alt_raw != cl.raw {
            if let Some(cand) = compress_with_route(&alt_raw, 22, win_route, true) {
                if cand.len() < cl.best_frame.len() {
                    let reordered: Vec<MaxChunkItem> = {
                        let mut slots: Vec<Option<MaxChunkItem>> = cl.items.drain(..).map(Some).collect();
                        alt_items_idx.into_iter().map(|k| slots[k].take().unwrap()).collect()
                    };
                    let (r, l, h) = repack_with_order(&reordered);
                    cl.items = reordered;
                    cl.raw = r;
                    cl.chunk_lens = l;
                    cl.dct_hints = h;
                    cl.best_frame = cand;
                }
            }
        }
    }

    // Finalize chunk descriptors; `PZS\x07` clusters are self-describing by their
    // 4-byte cluster frame magic (byte 0 = 0x50), keeping header flags v1-frozen.
    // Pass 3 (Compact-folder single-cluster merge: eliminates multi-cluster framing bloat on <= 256 KiB folders!).
    let total_cl_raw: usize = clusters.iter().map(|c| c.raw.len()).sum();
    if clusters.len() >= 2
        && total_cl_raw <= 256 * 1024
        && clusters.iter().all(|c| !c.domain.is_random() && !c.domain.is_dct())
    {
        let cur_sum: usize = clusters.iter().map(|c| c.best_frame.len()).sum();
        let saved_idx = (clusters.len() - 1) * 10; // conservative ClusterDescriptor overhead saved
        let mut merged_raw = Vec::with_capacity(total_cl_raw);
        let mut merged_items: Vec<MaxChunkItem> = Vec::new();
        for cl in &clusters {
            merged_raw.extend_from_slice(&cl.raw);
        }
        let mut cand = v7::compress(&merged_raw, 22);
        for route in [RouteDecision::BwtCm, RouteDecision::LzDense, RouteDecision::TextV2Lz] {
            if let Some(c) = compress_with_route(&merged_raw, 22, route, true) {
                if c.len() < cand.len() {
                    cand = c;
                }
            }
        }
        if cfg.enable_cm_max {
            if let Some(cmx) = crate::xforms::wrap_cmx(&merged_raw, cfg.max_ram_mib) {
                if cmx.len() < cand.len() {
                    cand = cmx;
                }
            }
        }
        if cand.len() < cur_sum.saturating_add(saved_idx) && is_unpackable_cluster_frame(&cand) {
            for cl in clusters.drain(..) {
                merged_items.extend(cl.items);
            }
            let chunk_lens: Vec<usize> = merged_items.iter().map(|i| i.bytes.len()).collect();
            let dct_hints: Vec<Option<DctHint>> = merged_items.iter().map(|i| i.dct_hint).collect();
            clusters.push(MaxCluster {
                cluster_id: 0,
                domain: MaxDomain::GenericBinary,
                img_hint: None,
                items: merged_items,
                raw: merged_raw,
                chunk_lens,
                dct_hints,
                best_frame: cand,
                best_winning_v7: None,
            });
        }
    }

    engine.assign_chunk_descriptors(&clusters);

    let mut flags: u32 = 0;
    if opts.passphrase.is_some() {
        flags |= PZM_FLAG_ENCRYPTED;
    }
    if opts.parity {
        flags |= PZM_FLAG_PARITY;
    }
    if ext_fs {
        flags |= PZM_FLAG_EXT_FS_METADATA;
    }

    let (header, aead_key) = if let Some(ref pass) = opts.passphrase {
        flags |= PZM_FLAG_KDF_ARGON2ID;
        let salt = generate_random_salt().map_err(|e| e.to_string())?;
        let header = write_header_v1(flags, Some(&salt), Some(PZM_ARGON2_DEFAULT));
        let key = parse_header_v1(&header)
            .and_then(|h| h.derive_key(pass.as_bytes()))
            .map_err(|e| format!("{e:?}"))?;
        (header, key)
    } else {
        (write_header_v1(flags, None, None), None)
    };

    let tmp_path = sibling_temp_path(output_pzm, "tmp");
    let mut tmp_guard = TempFileGuard(Some(tmp_path.clone()));
    {
        let out_file = File::create(&tmp_path).map_err(|e| e.to_string())?;
        let mut writer = BufWriter::with_capacity(512 * 1024, out_file);
        writer.write_all(&header).map_err(|e| e.to_string())?;
        let mut written_offset = header.len() as u64;
        let mut parity_stripe: Vec<u8> = Vec::new();
        let mut cluster_descriptors = Vec::with_capacity(clusters.len());

        for cl in clusters {
            let disk_frame = if let Some(ref key) = aead_key {
                aead_seal_frame(key, cl.cluster_id, b"PZM1-CLUSTER", &cl.best_frame)
            } else {
                cl.best_frame
            };
            if opts.parity {
                if disk_frame.len() > parity_stripe.len() {
                    parity_stripe.resize(disk_frame.len(), 0);
                }
                for (p, &b) in parity_stripe.iter_mut().zip(disk_frame.iter()) {
                    *p ^= b;
                }
            }
            let file_offset = written_offset;
            let crc = crc32_ieee(&disk_frame);
            writer.write_all(&disk_frame).map_err(|e| e.to_string())?;
            written_offset += disk_frame.len() as u64;
            cluster_descriptors.push(ClusterDescriptor {
                file_offset,
                compressed_len: disk_frame.len() as u32,
                uncompressed_len: cl.raw.len() as u32,
                stream_class: cl.domain.wire_class() as u8,
                crc32: crc,
            });
        }

        if opts.parity {
            writer.write_all(&PZM_PARITY_MAGIC).map_err(|e| e.to_string())?;
            let plen = parity_stripe.len() as u32;
            writer.write_all(&plen.to_le_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(&parity_stripe).map_err(|e| e.to_string())?;
            written_offset += 12 + (plen as u64);
        }

        let unique_chunks = engine.chunk_descriptors.len();
        let clusters_created = cluster_descriptors.len();
        let files_packed = entries.len();
        let index = ArchiveIndex {
            clusters: cluster_descriptors,
            chunks: engine.chunk_descriptors,
            files: entries,
            ext_meta: ext_col.into_table(),
        };
        let index_raw = index.encode();
        let index_plain_frame = encode_basic_frame(&index_raw, 64);
        let index_disk_frame = if let Some(ref key) = aead_key {
            aead_seal_frame(key, INDEX_FRAME_ID, b"PZM1-INDEX", &index_plain_frame)
        } else {
            index_plain_frame
        };

        let idx_offset = written_offset;
        let idx_comp_len = index_disk_frame.len() as u64;
        let idx_raw_len = index_raw.len() as u32;
        let idx_crc = crc32_ieee(&index_disk_frame);
        writer.write_all(&index_disk_frame).map_err(|e| e.to_string())?;
        written_offset += idx_comp_len;
        writer.write_all(&idx_offset.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&idx_comp_len.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&idx_raw_len.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&idx_crc.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&PZM_MAGIC_TAIL).map_err(|e| e.to_string())?;
        written_offset += 28;
        writer.flush().map_err(|e| e.to_string())?;
        writer
            .into_inner()
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;

        if opts.verify_after {
            verify_path_with_passphrase(&tmp_path, opts.passphrase.as_deref().map(|s| s.as_bytes()))?;
        }
        fs::rename(&tmp_path, output_pzm).map_err(|e| e.to_string())?;
        tmp_guard.0 = None;

        Ok(PackStats {
            files_packed,
            containers_peeled: engine.containers_peeled,
            pdf_streams_peeled: engine.pdf_streams_peeled,
            jpegs_peeled: engine.jpegs_peeled,
            raw_input_bytes,
            canonical_expanded_bytes: engine.canonical_expanded_bytes,
            dedup_saved_bytes: engine.dedup_saved_bytes,
            archive_bytes: written_offset,
            clusters_created,
            unique_chunks,
            encrypted: aead_key.is_some(),
            has_parity: opts.parity,
        })
    }
}
