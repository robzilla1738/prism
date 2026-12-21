#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread;

use prism_isa::crypto::{aead_open_frame, aead_seal_frame};
use prism_isa::{
    crc32_ieee, hex_sha256, parse_header_v1, sha256, write_header_v1, DagRecipe, IsaError, Opcode,
    Sha256, PZM_ARGON2_DEFAULT, PZM_FLAG_ENCRYPTED, PZM_FLAG_KDF_ARGON2ID, PZM_FLAG_PARITY,
    PZM_MAGIC_TAIL,
};
use prism_lift::{encode_lifted_frame, looks_liftable};
use prism_peel::{
    find_pdf_jpeg_streams, jpeg_component_quant_tables, peel_gzip_verified, peel_jpeg_v2_verified, peel_pdf_verified, peel_png_verified,
    peel_tar_verified, peel_zip_verified, peel_zlib_verified, PeeledJpegV2Data, PeeledPdfContainer,
    PeeledPngData, PeeledStream, PeeledTarContainer, PeeledZipContainer,
};
use prism_vm::archive_reader::{
    eval_formula_with_scratch, ArchiveIndex, ChunkDescriptor, ClusterDescriptor, ClusterSource,
    FileEntry, FileFormula, MemoryArchiveReader, SegmentedStreamBinding, SpliceInsert,
    TarEntryBinding, ZipEntryBinding, PZM_PARITY_MAGIC,
};
use prism_vm::deflate_replay::{replay_deflate_decode_with_scratch, ReferenceLzPredictor};
use prism_vm::rans::estimate_rans_bytes;
use prism_vm::transforms::{
    bcj_arm64_encode, bcj_x86_encode, delta_encode, float_plane_encode, paeth2d_encode,
    rle_zero_encode, transpose_encode, xor_prev_encode,
};
use prism_vm::{encode_basic_frame, execute_cluster_frame, FrameBuilder};

/// Default Micro-Solid Homology Cluster size (`2 MiB` for fast levels 1..5, `4 MiB` for deep levels 6..9).
pub const CLUSTER_TARGET_FAST: usize = 2 * 1024 * 1024;
pub const CLUSTER_TARGET_DEEP: usize = 4 * 1024 * 1024;
/// Bounded LRU cache capacity (`16` clusters) for streaming unpack/mount.
pub const STREAM_LRU_CLUSTERS: usize = 16;

mod a06_a12;
mod c03_replay;
mod ccst;
mod ccst_vl;
mod cvna_tiny;
mod cvna_v3;
pub mod export;
pub mod limits;
pub mod live;
mod mac_meta;
pub mod max_pack;
pub use mac_meta::check_strict_mac_meta;
mod page_ccst;
pub mod stream;
mod unicode_norm;
mod wav_flac;
mod xforms;
pub use export::{
    export_archive_to_path, export_archive_to_tar, export_archive_to_zip, ExportFormat,
    ExportStats,
};
pub use max_pack::{
    pack_path_with_max_config, MaxDomain, MaxHooks, MaxPackConfig, PreTransformHook,
    ReplayModelHook,
};
pub use limits::{
    check_cluster_id_available, detect_path_collisions, find_exact_duplicate_paths, ResourceLimits,
    UnpackOptions, UnpackReport, EXPANSION_RATIO_FLOOR_BYTES, INDEX_FRAME_ID, MAX_ARCHIVE_FILES,
    MAX_CLUSTER_COMP_BYTES, MAX_CLUSTER_UNCOMP_BYTES, MAX_EXPANSION_RATIO, MAX_INDEX_FRAME_BYTES,
    MAX_INDEX_RAW_BYTES, MAX_PARITY_STRIPE_BYTES, MAX_PATH_BYTES, MAX_SYMLINK_TARGET_BYTES,
    MAX_TOTAL_UNCOMPRESSED_BYTES,
};
pub use live::FileRangeRead;

/// Smaller cluster target for [`PackProfile::Seekable`] so random range reads
/// decode at most ~256 KiB per touched cluster.
pub const SEEKABLE_CLUSTER_TARGET: usize = 256 * 1024;
/// Header flag bit `0x04`: archive carries extended filesystem types in `FileEntry::mode`
/// (Unix file-type bits: directory `0o040000`, symlink `0o120000`; entry content of a symlink
/// is the raw link-target bytes). Both v1 readers (`MemoryArchiveReader`, `StreamArchiveReader`)
/// test only flag bits `0x01`/`0x02` and ignore unknown bits, so a v1 reader opening such an
/// archive degrades gracefully: directories become empty regular files and symlinks become
/// regular files containing the target text. No v1 reader can be made to write outside the
/// destination directory by these entries (unpack path validation is independent of types).
pub const PZM_FLAG_EXT_FS_METADATA: u32 = 0x0000_0004;

pub const MODE_TYPE_MASK: u32 = 0o170000;
pub const MODE_TYPE_DIR: u32 = 0o040000;
pub const MODE_TYPE_SYMLINK: u32 = 0o120000;
pub const MODE_TYPE_REGULAR: u32 = 0o100000;

/// Files larger than this are ingested by bounded-window streaming (`DirectChunks`, no peel),
/// for every extension. Container peel APIs take `&[u8]`, so peeling a larger container would
/// require holding the whole file in RAM; correctness/memory bound win over peel benefit here.
/// Band size for JPEG coefficient grids coded with `DctAdaptive`. Its context
/// model restarts at every band, so bands are larger than the generic
/// cluster target; the value was chosen by measurement (lab/REPORT.md).
pub const DCT_ADAPTIVE_BAND_TARGET: usize = 8 * 1024 * 1024;

/// Coefficient grids at or above this size skip the `DctSpatial` size trial.
const DCT_SPATIAL_TRIAL_LIMIT: usize = 256 * 1024;

pub const STREAMING_INGEST_THRESHOLD: u64 = 16 * 1024 * 1024;

/// Largest JPEG / PDF that is still read whole so it can be peeled, even
/// though it is above [`STREAMING_INGEST_THRESHOLD`]. Camera and scanner
/// output routinely exceeds 16 MiB, and these are exactly the files whose
/// inner streams recompress well.
pub const PEEL_IN_MEMORY_LIMIT: u64 = 256 * 1024 * 1024;

fn peel_in_memory(path: &Path, len: u64) -> bool {
    if len > PEEL_IN_MEMORY_LIMIT {
        return false;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(ext.as_str(), "jpg" | "jpeg" | "jpe" | "jfif" | "pdf") {
        return false;
    }
    let mut head = [0u8; 5];
    let ok = File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head))
        .is_ok();
    ok && (head[..2] == [0xFF, 0xD8] || &head == b"%PDF-")
}

fn mode_has_type(mode: u32, ty: u32) -> bool {
    mode & MODE_TYPE_MASK == ty
}

fn entry_is_symlink_mode(mode: u32) -> bool {
    mode_has_type(mode, MODE_TYPE_SYMLINK)
}

fn entry_is_dir_mode(mode: u32) -> bool {
    mode_has_type(mode, MODE_TYPE_DIR)
}

/// `(unix mode incl. file-type bits, mtime secs since epoch)`; `mtime == 0` means unknown/legacy.
fn metadata_mode_mtime(md: &fs::Metadata) -> (u32, u64) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mtime = if md.mtime() < 0 { 0 } else { md.mtime() as u64 };
        (md.mode(), mtime)
    }
    #[cfg(not(unix))]
    {
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        (0o100644, mtime)
    }
}

/// Fresh 16-byte AEAD salt from OS entropy. Fails closed: never a deterministic fallback,
/// because reusing a PBKDF2 salt under one passphrase reuses the whole ChaCha20 keystream
/// (frame nonces are sequential cluster ids), which is catastrophic for AEAD/ChaCha.
fn generate_random_salt() -> std::io::Result<[u8; 16]> {
    for candidate in ["/dev/urandom", "/dev/random"] {
        if let Ok(mut f) = File::open(candidate) {
            let mut buf = [0u8; 16];
            if f.read_exact(&mut buf).is_ok() {
                return Ok(buf);
            }
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "no OS entropy source available (/dev/urandom, /dev/random); refusing deterministic salt",
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum StreamClass {
    SemiStructuredText = 0,
    ProseAndCode = 1,
    ImagePixels = 2,
    TypedNumericBinary = 3,
    ExecutableCode = 4,
    ReplayResiduals = 5,
    GenericBinary = 6,
    JpegDctGrid = 7,
}

impl StreamClass {
    pub const COUNT: usize = 8;

    pub fn name(self) -> &'static str {
        match self {
            Self::SemiStructuredText => "SemiStructuredText",
            Self::ProseAndCode => "ProseAndCode",
            Self::ImagePixels => "ImagePixels",
            Self::TypedNumericBinary => "TypedNumericBinary",
            Self::ExecutableCode => "ExecutableCode",
            Self::ReplayResiduals => "ReplayResiduals",
            Self::GenericBinary => "GenericBinary",
            Self::JpegDctGrid => "JpegDctGrid",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::SemiStructuredText,
            1 => Self::ProseAndCode,
            2 => Self::ImagePixels,
            3 => Self::TypedNumericBinary,
            4 => Self::ExecutableCode,
            5 => Self::ReplayResiduals,
            7 => Self::JpegDctGrid,
            _ => Self::GenericBinary,
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic 256-entry Gear-Hash Table for Post-Peel FastCDC
// ---------------------------------------------------------------------------

const GEAR_TABLE: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut i = 0;
    while i < 256 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        table[i] = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        i += 1;
    }
    table
};

pub fn fastcdc_ranges(data: &[u8]) -> Vec<(usize, usize)> {
    const MIN_CHUNK: usize = 16 * 1024;
    const AVG_MASK: u64 = 0x0000_FFFF_0000_0000;
    const MAX_CHUNK: usize = 256 * 1024;

    if data.len() <= 32 * 1024 {
        return vec![(0, data.len())];
    }

    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < data.len() {
        let rem = data.len() - start;
        if rem <= MIN_CHUNK {
            ranges.push((start, data.len()));
            break;
        }
        let max_end = (start + MAX_CHUNK).min(data.len());
        let mut h: u64 = 0;
        let mut pos = start + MIN_CHUNK;
        let mut cut = max_end;
        while pos < max_end {
            h = (h << 1).wrapping_add(GEAR_TABLE[data[pos] as usize]);
            if (h & AVG_MASK) == 0 {
                cut = pos;
                break;
            }
            pos += 1;
        }
        ranges.push((start, cut));
        start = cut;
    }
    ranges
}

// ---------------------------------------------------------------------------
// 64-Bit Structural SimHash & Stream Classifier
// ---------------------------------------------------------------------------

pub fn structural_simhash64(data: &[u8]) -> u64 {
    if data.len() < 4 {
        return data.iter().fold(0u64, |a, &b| (a << 8) | (b as u64));
    }
    let mut weights = [0i32; 64];
    let step = (data.len() / 2048).max(1);
    let mut i = 0usize;
    while i + 4 <= data.len() {
        let b0 = if data[i].is_ascii_digit() { b'0' } else { data[i] };
        let b1 = if data[i + 1].is_ascii_digit() { b'0' } else { data[i + 1] };
        let b2 = if data[i + 2].is_ascii_digit() { b'0' } else { data[i + 2] };
        let b3 = if data[i + 3].is_ascii_digit() { b'0' } else { data[i + 3] };
        let shingle = u32::from_le_bytes([b0, b1, b2, b3]) as u64;
        let mut h = shingle.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 31;
        for bit in 0..64 {
            if ((h >> bit) & 1) != 0 {
                weights[bit] += 1;
            } else {
                weights[bit] -= 1;
            }
        }
        i += step;
    }
    let mut out = 0u64;
    for (bit, &w) in weights.iter().enumerate() {
        if w >= 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

pub fn classify_payload(data: &[u8], hint_ext: &str) -> StreamClass {
    if data.len() >= 4 {
        let m4 = &data[..4];
        if m4 == b"\x7FELF"
            || m4 == b"\xCF\xFA\xED\xFE"
            || m4 == b"\xFE\xED\xFA\xCF"
            || &data[..2] == b"MZ"
            || matches!(hint_ext, "so" | "dylib" | "dll" | "exe" | "o" | "rlib")
        {
            return StreamClass::ExecutableCode;
        }
    }

    if looks_liftable(data)
        && (matches!(
            hint_ext,
            "json" | "jsonl" | "ndjson" | "csv" | "tsv" | "svg" | "xml" | "html" | "obj" | "step"
                | "stp" | "gcode" | "sql" | "log"
        ) || (!is_source_or_prose_ext(hint_ext) && has_structured_delimiters(data)))
    {
        return StreamClass::SemiStructuredText;
    }

    let sample = &data[..data.len().min(4096)];
    if !sample.is_empty() {
        let printable = sample
            .iter()
            .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
            .count();
        if printable * 100 / sample.len() >= 85 {
            return StreamClass::ProseAndCode;
        }
    }

    if detect_numeric_stride(data).is_some() {
        return StreamClass::TypedNumericBinary;
    }

    StreamClass::GenericBinary
}

fn is_source_or_prose_ext(ext: &str) -> bool {
    matches!(
        ext,
        "c" | "h" | "cpp" | "hpp" | "cc" | "cxx" | "hh" | "rs" | "js" | "mjs" | "cjs" | "ts"
            | "tsx" | "jsx" | "py" | "pyi" | "go" | "java" | "kt" | "scala" | "cs" | "swift"
            | "zig" | "lua" | "rb" | "php" | "pl" | "r" | "sh" | "bash" | "zsh" | "md" | "txt"
            | "rst" | "toml" | "yaml" | "yml" | "ini" | "cfg" | "css" | "scss"
    )
}

fn has_structured_delimiters(data: &[u8]) -> bool {
    let s = &data[..data.len().min(2048)];
    let count = s
        .iter()
        .filter(|&&b| matches!(b, b'{' | b'}' | b',' | b':' | b'<' | b'>'))
        .count();
    count * 100 / s.len().max(1) >= 6
}

/// Fast `<10 µs` analytical feature probe predicting whether `StitchMask` structural lifting
/// will outperform direct `FieldLz + ContextRans` (avoids wasted 7-stream trials on non-numeric XML/prose!).
fn should_try_stitch_mask(data: &[u8], level: u8) -> bool {
    let s = &data[..data.len().min(8192)];
    if s.len() < 128 {
        return false;
    }
    let mut digits = 0usize;
    let mut delims = 0usize;
    for &b in s {
        if b.is_ascii_digit() {
            digits += 1;
        } else if matches!(b, b',' | b':' | b'{' | b'}' | b'\n' | b' ') {
            delims += 1;
        }
    }
    let digit_pct = digits * 100 / s.len();
    if level <= 3 {
        // Fast mode: only route directly to StitchMask when numeric density >= 14% (CSV, JSONL, .obj)!
        digit_pct >= 14 && delims * 100 / s.len() >= 8
    } else {
        // Deep mode: try StitchMask whenever numeric density >= 4%
        digit_pct >= 4
    }
}

fn detect_numeric_stride(data: &[u8]) -> Option<usize> {
    if data.len() < 256 {
        return None;
    }
    let sample = &data[..data.len().min(8192)];
    let mut base_diff: u64 = 0;
    for i in 1..sample.len() {
        base_diff += (sample[i].wrapping_sub(sample[i - 1]) as i8).unsigned_abs() as u64;
    }
    let mut best_stride = None;
    let mut best_score = (base_diff * 78) / 100;

    for &stride in &[4usize, 8, 12, 16, 2] {
        if sample.len() % stride != 0 && data.len() % stride != 0 {
            continue;
        }
        let mut s_diff: u64 = 0;
        for i in stride..sample.len() {
            s_diff += (sample[i].wrapping_sub(sample[i - stride]) as i8).unsigned_abs() as u64;
        }
        if s_diff < best_score {
            best_score = s_diff;
            best_stride = Some(stride);
        }
    }
    best_stride
}

// ---------------------------------------------------------------------------
// Analytical Router (`--level 1..3`) & Tournament DAG Optimizer (`--level 4..9`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImageHint {
    bpp: u8,
    stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DctHint {
    blocks_w: u16,
    blocks_h: u16,
    /// Component quantization table (zigzag). Enables `DctAdaptive`.
    quant: Option<[u16; 64]>,
}

/// Code one grid band with the smaller of `DctAdaptive` (when the quant
/// table is known) and `DctSpatial`.
fn add_best_dct_node(fb: &mut FrameBuilder, slice: &[u8], h: DctHint) -> Option<prism_isa::InputRef> {
    if let Some(q) = h.quant {
        if let Some(coded) =
            prism_vm::dct_adaptive::dct_adaptive_encode(slice, h.blocks_w as usize, h.blocks_h as usize, &q)
        {
            // On grids of real photos the adaptive coder wins by 8-10 points, so
            // the spatial trial only runs on small grids, where fixed costs decide.
            let adaptive_wins = slice.len() >= DCT_SPATIAL_TRIAL_LIMIT || {
                let spatial =
                    prism_vm::dct_spatial::dct_spatial_encode(slice, h.blocks_w as usize, h.blocks_h as usize);
                spatial
                    .as_ref()
                    .map(|p| {
                        p.dc_packed.len() + p.eob_packed.len() + p.ac_packed.len() + p.eob_nz_packed.len()
                            + p.extra_bits.len()
                    })
                    .map_or(true, |sl| coded.len() + 128 <= sl)
            };
            if adaptive_wins {
                let s0 = fb.add_raw_slice(&coded);
                let mut params = vec![0u8; 132];
                params[0..2].copy_from_slice(&h.blocks_w.to_le_bytes());
                params[2..4].copy_from_slice(&h.blocks_h.to_le_bytes());
                for (k, v) in q.iter().enumerate() {
                    params[4 + 2 * k..6 + 2 * k].copy_from_slice(&v.to_le_bytes());
                }
                return Some(fb.add_node(Opcode::DctAdaptive, slice.len(), params, vec![s0]));
            }
        }
    }
    fb.add_dct_spatial_subgraph(slice, h.blocks_w, h.blocks_h)
}

fn build_dct_cluster_frame(raw: &[u8], chunk_lens: &[usize], dct_hints: &[Option<DctHint>]) -> Option<Vec<u8>> {
    if chunk_lens.is_empty() || chunk_lens.len() != dct_hints.len() || chunk_lens.len() > 8 {
        return None;
    }
    let mut fb = FrameBuilder::new();
    if chunk_lens.len() == 1 {
        let h = dct_hints[0]?;
        add_best_dct_node(&mut fb, raw, h)?;
        return Some(fb.finish());
    }

    let mut nodes = Vec::with_capacity(chunk_lens.len());
    let mut off = 0usize;
    for (&clen, &h_opt) in chunk_lens.iter().zip(dct_hints.iter()) {
        let h = h_opt?;
        let slice = &raw[off..off + clen];
        off += clen;
        nodes.push(add_best_dct_node(&mut fb, slice, h)?);
    }
    fb.add_node(Opcode::SplitJoin, raw.len(), Vec::new(), nodes);
    if fb.nodes.len() > prism_isa::MAX_DAG_NODES {
        return None;
    }
    Some(fb.finish())
}

fn build_split_join_frame(raw: &[u8], chunk_lens: &[usize], chain_limit: usize) -> Option<Vec<u8>> {
    if chunk_lens.len() < 2 || chunk_lens.len() > 8 {
        return None;
    }
    // Only beneficial when chunks have distinct byte distributions (check entropy divergence quickly!)
    let whole_est = estimate_rans_bytes(raw);
    let mut sum_est = 0usize;
    let mut off = 0usize;
    for &clen in chunk_lens {
        sum_est += estimate_rans_bytes(&raw[off..off + clen]);
        off += clen;
    }
    if sum_est + 64 >= whole_est {
        return None;
    }

    let mut fb = FrameBuilder::new();
    let mut leaves = Vec::with_capacity(chunk_lens.len());
    off = 0;
    for &clen in chunk_lens {
        let slice = &raw[off..off + clen];
        off += clen;
        leaves.push(fb.add_lz_rans_subgraph(slice, (chain_limit / 2).max(12)));
    }
    fb.add_node(Opcode::SplitJoin, raw.len(), Vec::new(), leaves);
    if fb.nodes.len() > prism_isa::MAX_DAG_NODES {
        return None;
    }
    Some(fb.finish())
}

fn encode_optimal_cluster_frame(
    raw: &[u8],
    class: StreamClass,
    img_hint: Option<ImageHint>,
    chunk_lens: &[usize],
    dct_hints: &[Option<DctHint>],
    level: u8,
    chain_limit: usize,
) -> Vec<u8> {
    // Dedicated 2D Spatial-DCT (`0x13 DctSpatial`) cluster path!
    if class == StreamClass::JpegDctGrid {
        if let Some(dct_frame) = build_dct_cluster_frame(raw, chunk_lens, dct_hints) {
            return dct_frame;
        }
    }

    // `<30 µs` Direct Analytical Router for Fast Levels (`--level 1..=3`): zero multi-DAG trials!
    if level <= 3 {
        match class {
            StreamClass::SemiStructuredText if should_try_stitch_mask(raw, level) => {
                if let Some(lifted) = encode_lifted_frame(raw, chain_limit) {
                    if lifted.len() < raw.len() + 8 {
                        return lifted;
                    }
                }
            }
            StreamClass::ImagePixels => {
                if let Some(hint) = img_hint {
                    let stride = hint.stride as usize;
                    if stride > 0 && raw.len() % stride == 0 {
                        let (filters, residuals) = paeth2d_encode(raw, hint.bpp as usize, stride);
                        let mut fb = FrameBuilder::new();
                        let nf = fb.add_lz_rans_subgraph(&filters, chain_limit);
                        let tr_res = transpose_encode(&residuals, hint.bpp as usize);
                        let n_tr = fb.add_lz_mag_subgraph(&tr_res, chain_limit);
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
                        let cand = fb.finish();
                        if cand.len() < raw.len() + 8 {
                            return cand;
                        }
                    }
                }
            }
            StreamClass::TypedNumericBinary if raw.len() >= 128 && raw.len() % 4 == 0 => {
                let fp = float_plane_encode(raw, 4);
                let del = delta_encode(&fp, 1, 1);
                let mut fb = FrameBuilder::new();
                let n0 = fb.add_lz_rans_subgraph(&del, chain_limit);
                let n1 = fb.add_node(Opcode::Delta, fp.len(), vec![1, 1], vec![n0]);
                fb.add_node(Opcode::FloatPlane, raw.len(), vec![4], vec![n1]);
                let cand = fb.finish();
                if cand.len() < raw.len() + 8 {
                    return cand;
                }
            }
            StreamClass::ExecutableCode => {
                let x86 = bcj_x86_encode(raw);
                let mut fb = FrameBuilder::new();
                let nx = fb.add_lz_rans_subgraph(&x86, chain_limit);
                fb.add_node(Opcode::BcjX86, raw.len(), Vec::new(), vec![nx]);
                let cand = fb.finish();
                if cand.len() < raw.len() + 8 {
                    return cand;
                }
            }
            _ => {}
        }
        return encode_basic_frame(raw, chain_limit);
    }

    // Deep Tournament Mode (`--level 4..=9`):
    // Stage 1 probes candidate DAG pipelines at `probe_limit = chain_limit.min(24)` (cost-guided Lazy-2, <5 ms),
    // and when `chain_limit >= 64` (Optimal DP), Stage 2 re-encodes ONLY the winning pipeline with full Optimal DP!
    let probe_limit = chain_limit.min(24);
    let need_deep_refinement = chain_limit > probe_limit;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WinnerTag {
        Basic,
        SplitJoin,
        Lifted,
        PaethHint,
        TransposeImg(usize),
        FloatPlane4,
        StrideTranspose(usize),
        XorPrev8,
        BcjX86,
        BcjArm64,
    }

    let mut best_frame = encode_basic_frame(raw, probe_limit);
    let mut best_tag = WinnerTag::Basic;

    let consider = |cand: Vec<u8>, tag: WinnerTag, best_f: &mut Vec<u8>, best_t: &mut WinnerTag| {
        if cand.len() < best_f.len() {
            *best_f = cand;
            *best_t = tag;
        }
    };

    if chunk_lens.len() >= 2 && chunk_lens.len() <= 8 {
        if let Some(sj) = build_split_join_frame(raw, chunk_lens, probe_limit) {
            consider(sj, WinnerTag::SplitJoin, &mut best_frame, &mut best_tag);
        }
    }

    match class {
        StreamClass::SemiStructuredText => {
            if should_try_stitch_mask(raw, level) {
                if let Some(probe_lifted) = encode_lifted_frame(raw, probe_limit) {
                    consider(probe_lifted, WinnerTag::Lifted, &mut best_frame, &mut best_tag);
                }
            }
        }
        StreamClass::ImagePixels => {
            if let Some(hint) = img_hint {
                let stride = hint.stride as usize;
                if stride > 0 && raw.len() % stride == 0 {
                    let (filters, residuals) = paeth2d_encode(raw, hint.bpp as usize, stride);
                    let mut fb = FrameBuilder::new();
                    let nf = fb.add_lz_rans_subgraph(&filters, (probe_limit / 2).max(12));
                    let tr_res = transpose_encode(&residuals, hint.bpp as usize);
                    let n_tr = fb.add_lz_mag_subgraph(&tr_res, probe_limit);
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
                    consider(fb.finish(), WinnerTag::PaethHint, &mut best_frame, &mut best_tag);
                }
            }
            for &bpp in &[3usize, 4] {
                if raw.len() >= bpp * 16 {
                    let tr = transpose_encode(raw, bpp);
                    let del = delta_encode(&tr, 1, 1);
                    let mut fb = FrameBuilder::new();
                    let n0 = fb.add_lz_mag_subgraph(&del, probe_limit);
                    let n1 = fb.add_node(Opcode::Delta, del.len(), vec![1, 1], vec![n0]);
                    fb.add_node(
                        Opcode::Transpose,
                        raw.len(),
                        (bpp as u16).to_le_bytes().to_vec(),
                        vec![n1],
                    );
                    consider(fb.finish(), WinnerTag::TransposeImg(bpp), &mut best_frame, &mut best_tag);
                }
            }
        }
        StreamClass::TypedNumericBinary | StreamClass::GenericBinary => {
            if raw.len() >= 128 && raw.len() % 4 == 0 {
                let fp = float_plane_encode(raw, 4);
                let del = delta_encode(&fp, 1, 1);
                let mut fb = FrameBuilder::new();
                let n0 = fb.add_lz_rans_subgraph(&del, probe_limit);
                let n1 = fb.add_node(Opcode::Delta, fp.len(), vec![1, 1], vec![n0]);
                fb.add_node(Opcode::FloatPlane, raw.len(), vec![4], vec![n1]);
                consider(fb.finish(), WinnerTag::FloatPlane4, &mut best_frame, &mut best_tag);
            }
            let stride = detect_numeric_stride(raw).unwrap_or(4);
            if raw.len() >= stride * 16 {
                let tr = transpose_encode(raw, stride);
                let del = delta_encode(&tr, 1, 1);
                let rle = rle_zero_encode(&del);
                let mut fb = FrameBuilder::new();
                if rle.len() + 16 < del.len() {
                    let n_rle = fb.add_lz_rans_subgraph(&rle, probe_limit);
                    let n_unrle = fb.add_node(Opcode::RleZero, del.len(), Vec::new(), vec![n_rle]);
                    let n_undel = fb.add_node(Opcode::Delta, tr.len(), vec![1, 1], vec![n_unrle]);
                    fb.add_node(
                        Opcode::Transpose,
                        raw.len(),
                        (stride as u16).to_le_bytes().to_vec(),
                        vec![n_undel],
                    );
                } else {
                    let n_del = fb.add_lz_rans_subgraph(&del, probe_limit);
                    let n_undel = fb.add_node(Opcode::Delta, tr.len(), vec![1, 1], vec![n_del]);
                    fb.add_node(
                        Opcode::Transpose,
                        raw.len(),
                        (stride as u16).to_le_bytes().to_vec(),
                        vec![n_undel],
                    );
                }
                consider(fb.finish(), WinnerTag::StrideTranspose(stride), &mut best_frame, &mut best_tag);
            }
            if raw.len() >= 128 && raw.len() % 8 == 0 {
                let xr = xor_prev_encode(raw, 8);
                let rle = rle_zero_encode(&xr);
                let mut fb = FrameBuilder::new();
                let n0 = fb.add_lz_rans_subgraph(&rle, probe_limit);
                let n1 = fb.add_node(Opcode::RleZero, xr.len(), Vec::new(), vec![n0]);
                fb.add_node(Opcode::XorPrev, raw.len(), vec![8], vec![n1]);
                consider(fb.finish(), WinnerTag::XorPrev8, &mut best_frame, &mut best_tag);
            }
        }
        StreamClass::ExecutableCode => {
            let x86 = bcj_x86_encode(raw);
            let mut fb_x86 = FrameBuilder::new();
            let nx = fb_x86.add_lz_rans_subgraph(&x86, probe_limit);
            fb_x86.add_node(Opcode::BcjX86, raw.len(), Vec::new(), vec![nx]);
            consider(fb_x86.finish(), WinnerTag::BcjX86, &mut best_frame, &mut best_tag);

            if raw.len() >= 16 {
                let arm = bcj_arm64_encode(raw);
                let mut fb_arm = FrameBuilder::new();
                let na = fb_arm.add_lz_rans_subgraph(&arm, probe_limit);
                fb_arm.add_node(Opcode::BcjArm64, raw.len(), Vec::new(), vec![na]);
                consider(fb_arm.finish(), WinnerTag::BcjArm64, &mut best_frame, &mut best_tag);
            }
        }
        StreamClass::ProseAndCode | StreamClass::ReplayResiduals | StreamClass::JpegDctGrid => {}
    }

    // Stage 2: Upgrade ONLY the winning DAG topology to full `chain_limit` (Optimal DP for `--level 6..=9`)!
    if need_deep_refinement {
        let deep_cand = match best_tag {
            WinnerTag::Basic => Some(encode_basic_frame(raw, chain_limit)),
            WinnerTag::SplitJoin => build_split_join_frame(raw, chunk_lens, chain_limit),
            WinnerTag::Lifted => {
                let b_deep = encode_basic_frame(raw, chain_limit);
                match encode_lifted_frame(raw, chain_limit.min(36)) {
                    Some(lf) if lf.len() < b_deep.len() => Some(lf),
                    _ => Some(b_deep),
                }
            }
            WinnerTag::PaethHint => img_hint.and_then(|hint| {
                let stride = hint.stride as usize;
                if stride > 0 && raw.len() % stride == 0 {
                    let (filters, residuals) = paeth2d_encode(raw, hint.bpp as usize, stride);
                    let mut fb = FrameBuilder::new();
                    let nf = fb.add_lz_rans_subgraph(&filters, (chain_limit / 2).max(16));
                    let tr_res = transpose_encode(&residuals, hint.bpp as usize);
                    let n_tr = fb.add_lz_mag_subgraph(&tr_res, chain_limit);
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
                } else {
                    None
                }
            }),
            WinnerTag::TransposeImg(bpp) => {
                let tr = transpose_encode(raw, bpp);
                let del = delta_encode(&tr, 1, 1);
                let mut fb = FrameBuilder::new();
                let n0 = fb.add_lz_mag_subgraph(&del, chain_limit);
                let n1 = fb.add_node(Opcode::Delta, del.len(), vec![1, 1], vec![n0]);
                fb.add_node(
                    Opcode::Transpose,
                    raw.len(),
                    (bpp as u16).to_le_bytes().to_vec(),
                    vec![n1],
                );
                Some(fb.finish())
            }
            WinnerTag::FloatPlane4 => {
                let fp = float_plane_encode(raw, 4);
                let del = delta_encode(&fp, 1, 1);
                let mut fb = FrameBuilder::new();
                let n0 = fb.add_lz_rans_subgraph(&del, chain_limit);
                let n1 = fb.add_node(Opcode::Delta, fp.len(), vec![1, 1], vec![n0]);
                fb.add_node(Opcode::FloatPlane, raw.len(), vec![4], vec![n1]);
                Some(fb.finish())
            }
            WinnerTag::StrideTranspose(stride) => {
                let tr = transpose_encode(raw, stride);
                let del = delta_encode(&tr, 1, 1);
                let rle = rle_zero_encode(&del);
                let mut fb = FrameBuilder::new();
                if rle.len() + 16 < del.len() {
                    let n_rle = fb.add_lz_rans_subgraph(&rle, chain_limit);
                    let n_unrle = fb.add_node(Opcode::RleZero, del.len(), Vec::new(), vec![n_rle]);
                    let n_undel = fb.add_node(Opcode::Delta, tr.len(), vec![1, 1], vec![n_unrle]);
                    fb.add_node(
                        Opcode::Transpose,
                        raw.len(),
                        (stride as u16).to_le_bytes().to_vec(),
                        vec![n_undel],
                    );
                } else {
                    let n_del = fb.add_lz_rans_subgraph(&del, chain_limit);
                    let n_undel = fb.add_node(Opcode::Delta, tr.len(), vec![1, 1], vec![n_del]);
                    fb.add_node(
                        Opcode::Transpose,
                        raw.len(),
                        (stride as u16).to_le_bytes().to_vec(),
                        vec![n_undel],
                    );
                }
                Some(fb.finish())
            }
            WinnerTag::XorPrev8 => {
                let xr = xor_prev_encode(raw, 8);
                let rle = rle_zero_encode(&xr);
                let mut fb = FrameBuilder::new();
                let n0 = fb.add_lz_rans_subgraph(&rle, chain_limit);
                let n1 = fb.add_node(Opcode::RleZero, xr.len(), Vec::new(), vec![n0]);
                fb.add_node(Opcode::XorPrev, raw.len(), vec![8], vec![n1]);
                Some(fb.finish())
            }
            WinnerTag::BcjX86 => {
                let x86 = bcj_x86_encode(raw);
                let mut fb_x86 = FrameBuilder::new();
                let nx = fb_x86.add_lz_rans_subgraph(&x86, chain_limit);
                fb_x86.add_node(Opcode::BcjX86, raw.len(), Vec::new(), vec![nx]);
                Some(fb_x86.finish())
            }
            WinnerTag::BcjArm64 => {
                let arm = bcj_arm64_encode(raw);
                let mut fb_arm = FrameBuilder::new();
                let na = fb_arm.add_lz_rans_subgraph(&arm, chain_limit);
                fb_arm.add_node(Opcode::BcjArm64, raw.len(), Vec::new(), vec![na]);
                Some(fb_arm.finish())
            }
        };
        if let Some(dc) = deep_cand {
            if dc.len() < best_frame.len() {
                best_frame = dc;
            }
        }
    }

    best_frame
}

// ---------------------------------------------------------------------------
// Parallel Pre-Peel Stage (Concurrent PDF / JPEG / PNG / ZIP / TAR / GZ Peeling)
// ---------------------------------------------------------------------------

enum PrePeeledKind {
    Raw,
    Png(PeeledPngData),
    JpegV2(PeeledJpegV2Data),
    Zip(PeeledZipContainer),
    Pdf(PeeledPdfContainer),
    Tar(PeeledTarContainer),
    Gzip(PeeledStream),
    Zlib(PeeledStream),
    /// A PDF with embedded `/DCTDecode` JPEG images: each image is peeled on
    /// its own, and the rest of the PDF (`base`, the file with the image bytes
    /// cut out) is peeled as a PDF. Stored as [`FileFormula::Spliced`].
    PdfImages {
        base: Vec<u8>,
        base_peeled: Box<PrePeeledKind>,
        /// `(start, len, peeled)` of each image in the original file.
        images: Vec<(usize, usize, PeeledJpegV2Data)>,
    },
}

/// Embedded JPEGs smaller than this stay inside the PDF's own bytes.
const PDF_IMAGE_MIN_BYTES: usize = 4096;

fn try_peel_pdf_images(bytes: &[u8]) -> Option<PrePeeledKind> {
    let mut images = Vec::new();
    for (s, e) in find_pdf_jpeg_streams(bytes) {
        if e - s < PDF_IMAGE_MIN_BYTES {
            continue;
        }
        if let Some(jpg) = peel_jpeg_v2_verified(&bytes[s..e]) {
            images.push((s, e - s, jpg));
        }
    }
    if images.is_empty() {
        return None;
    }
    let mut base = Vec::with_capacity(bytes.len() - images.iter().map(|i| i.1).sum::<usize>());
    let mut prev = 0usize;
    for (s, l, _) in &images {
        base.extend_from_slice(&bytes[prev..*s]);
        prev = s + l;
    }
    base.extend_from_slice(&bytes[prev..]);
    let base_peeled = match peel_pdf_verified(&base) {
        Some(pdf) => PrePeeledKind::Pdf(pdf),
        None => PrePeeledKind::Raw,
    };
    Some(PrePeeledKind::PdfImages { base, base_peeled: Box::new(base_peeled), images })
}

fn try_peel_top_level(bytes: &[u8], hint_ext: &str) -> PrePeeledKind {
    if bytes.len() > u32::MAX as usize {
        return PrePeeledKind::Raw;
    }
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        if let Some(png) = peel_png_verified(bytes) {
            return PrePeeledKind::Png(png);
        }
    }
    if bytes.len() >= 64 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        if let Some(jpg) = peel_jpeg_v2_verified(bytes) {
            return PrePeeledKind::JpegV2(jpg);
        }
    }
    if bytes.starts_with(b"PK\x03\x04") {
        if let Some(z) = peel_zip_verified(bytes) {
            return PrePeeledKind::Zip(z);
        }
    }
    if matches!(hint_ext, "pdf" | "ai")
        || (bytes.len() >= 16 && bytes[..bytes.len().min(512)].windows(5).any(|w| w == b"%PDF-"))
    {
        if let Some(with_images) = try_peel_pdf_images(bytes) {
            return with_images;
        }
        if let Some(pdf) = peel_pdf_verified(bytes) {
            return PrePeeledKind::Pdf(pdf);
        }
    }
    if bytes.starts_with(&[0x1F, 0x8B, 0x08]) {
        if let Some(gz) = peel_gzip_verified(bytes) {
            return PrePeeledKind::Gzip(gz);
        }
    }
    if matches!(hint_ext, "tar") || (bytes.len() >= 1024 && bytes.len() % 512 == 0 && &bytes[257..262] == b"ustar") {
        if let Some(tar) = peel_tar_verified(bytes) {
            return PrePeeledKind::Tar(tar);
        }
    }
    if matches!(hint_ext, "zlib" | "zz") || (bytes.len() >= 16 && bytes[0] == 0x78) {
        if let Some(zl) = peel_zlib_verified(bytes) {
            return PrePeeledKind::Zlib(zl);
        }
    }
    PrePeeledKind::Raw
}

// ---------------------------------------------------------------------------
// Bounded-Memory Streaming Packer Engine (< 128 MiB RSS, AEAD + Parity Ready)
// ---------------------------------------------------------------------------

/// Named compression profiles with deterministic mappings to compression level,
/// cluster target size, and container-peeling policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackProfile {
    /// Level 1, 2 MiB clusters, peeling enabled — fastest encode.
    Fast,
    /// Level 6, 4 MiB clusters, peeling enabled — default ratio/speed balance.
    Balanced,
    /// Level 9, 4 MiB clusters, peeling enabled — deepest search for smallest output.
    Dense,
    /// Level 4, 256 KiB clusters, peeling disabled (`DirectChunks` only) — guarantees
    /// bounded true-partial reads via `read_file_range` and HTTP 206 `prism serve`.
    Seekable,
    /// Anytime monotonic max-density profile wiring `prism-lzx::v7` (`PZS\x07`),
    /// global solid semantic clustering, recursive `.tar.gz` peeling, and exact byte gating.
    Max,
}

impl PackProfile {
    pub const ALL: [PackProfile; 5] = [
        PackProfile::Fast,
        PackProfile::Balanced,
        PackProfile::Dense,
        PackProfile::Seekable,
        PackProfile::Max,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Dense => "dense",
            Self::Seekable => "seekable",
            Self::Max => "max",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" => Some(Self::Fast),
            "balanced" => Some(Self::Balanced),
            "dense" => Some(Self::Dense),
            "seekable" => Some(Self::Seekable),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn default_level(self) -> u8 {
        match self {
            Self::Fast => 1,
            Self::Balanced => 6,
            Self::Dense => 9,
            Self::Seekable => 4,
            Self::Max => 9,
        }
    }

    pub fn cluster_target(self) -> usize {
        match self {
            Self::Fast => CLUSTER_TARGET_FAST,
            Self::Balanced => CLUSTER_TARGET_DEEP,
            Self::Dense => CLUSTER_TARGET_DEEP,
            Self::Seekable => SEEKABLE_CLUSTER_TARGET,
            Self::Max => 64 * 1024 * 1024,
        }
    }

    pub fn allow_container_peel(self) -> bool {
        !matches!(self, Self::Seekable)
    }

    /// Deterministically build a [`PackOptions`] value for this profile.
    pub fn to_pack_options(
        self,
        verify_after: bool,
        passphrase: Option<String>,
        parity: bool,
    ) -> PackOptions {
        PackOptions {
            level: self.default_level(),
            verify_after,
            passphrase,
            parity,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub level: u8,
    pub verify_after: bool,
    pub passphrase: Option<String>,
    pub parity: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            level: 6,
            verify_after: false,
            passphrase: None,
            parity: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackStats {
    pub files_packed: usize,
    pub containers_peeled: usize,
    pub pdf_streams_peeled: usize,
    pub jpegs_peeled: usize,
    pub raw_input_bytes: u64,
    pub canonical_expanded_bytes: u64,
    pub dedup_saved_bytes: u64,
    pub archive_bytes: u64,
    pub clusters_created: usize,
    pub unique_chunks: usize,
    pub encrypted: bool,
    pub has_parity: bool,
}

struct PendingChunkItem {
    chunk_id: u32,
    group_simhash: u64,
    origin_group: u32,
    seq_in_group: u32,
    img_hint: Option<ImageHint>,
    dct_hint: Option<DctHint>,
    bytes: Vec<u8>,
}

struct ReadyClusterJob {
    cluster_id: u32,
    class: StreamClass,
    raw: Vec<u8>,
    img_hint: Option<ImageHint>,
    chunk_lens: Vec<usize>,
    dct_hints: Vec<Option<DctHint>>,
}

struct StreamingPackEngine<W: Write> {
    writer: W,
    written_offset: u64,
    level: u8,
    chain_limit: usize,
    cluster_target: usize,
    workers: usize,

    aead_key: Option<[u8; 32]>,
    enable_parity: bool,
    parity_stripe: Vec<u8>,

    dedup_map: HashMap<[u8; 32], u32>,
    chunk_descriptors: Vec<ChunkDescriptor>,
    cluster_descriptors: Vec<ClusterDescriptor>,
    next_cluster_id: u32,
    next_origin_group: u32,

    buckets: [Vec<PendingChunkItem>; StreamClass::COUNT],
    bucket_bytes: [usize; StreamClass::COUNT],
    ready_jobs: Vec<ReadyClusterJob>,

    pub canonical_expanded_bytes: u64,
    pub dedup_saved_bytes: u64,
    pub containers_peeled: usize,
    pub pdf_streams_peeled: usize,
    pub jpegs_peeled: usize,
}


impl<W: Write> StreamingPackEngine<W> {
    fn new_with_options_and_target(
        mut writer: W,
        opts: &PackOptions,
        ext_fs_metadata: bool,
        cluster_target: usize,
    ) -> std::io::Result<Self> {
        let level = opts.level.clamp(1, 9);
        let chain_limit = match level {
            1..=2 => 8,
            3 => 16,
            4..=5 => 32,
            6 => 48,
            7 => 80,
            8 => 112,
            _ => 144,
        };
        let cluster_target = cluster_target.max(16 * 1024);
        let workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .max(1);

        let mut flags: u32 = 0;
        if opts.passphrase.is_some() {
            flags |= PZM_FLAG_ENCRYPTED;
        }
        if opts.parity {
            flags |= PZM_FLAG_PARITY;
        }
        if ext_fs_metadata {
            flags |= PZM_FLAG_EXT_FS_METADATA;
        }

        // Random per-archive salt. The previous deterministic seed (`input path + file
        // count`) reused salt+key for the same passphrase+path, i.e. ChaCha20 keystream
        // reuse across archives. Fail closed. New encrypted archives derive the key with
        // Argon2id (format 1.2); readers still accept PBKDF2 archives.
        let (header, aead_key) = if let Some(ref pass) = opts.passphrase {
            flags |= PZM_FLAG_KDF_ARGON2ID;
            let salt = generate_random_salt()?;
            let header = write_header_v1(flags, Some(&salt), Some(PZM_ARGON2_DEFAULT));
            let key = parse_header_v1(&header)
                .and_then(|h| h.derive_key(pass.as_bytes()))
                .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            (header, key)
        } else {
            (write_header_v1(flags, None, None), None)
        };
        writer.write_all(&header)?;
        let written_offset = header.len() as u64;

        Ok(Self {
            writer,
            written_offset,
            level,
            chain_limit,
            cluster_target,
            workers,
            aead_key,
            enable_parity: opts.parity,
            parity_stripe: Vec::new(),
            dedup_map: HashMap::new(),
            chunk_descriptors: Vec::new(),
            cluster_descriptors: Vec::new(),
            next_cluster_id: 0,
            next_origin_group: 0,
            buckets: std::array::from_fn(|_| Vec::new()),
            bucket_bytes: [0usize; StreamClass::COUNT],
            ready_jobs: Vec::new(),
            canonical_expanded_bytes: 0,
            dedup_saved_bytes: 0,
            containers_peeled: 0,
            pdf_streams_peeled: 0,
            jpegs_peeled: 0,
        })
    }

    #[inline]
    fn alloc_group_id(&mut self) -> u32 {
        let g = self.next_origin_group;
        self.next_origin_group = self.next_origin_group.wrapping_add(1);
        g
    }

    fn seal_bucket(&mut self, cls: StreamClass) -> std::io::Result<()> {
        let b_idx = cls as usize;
        if self.buckets[b_idx].is_empty() {
            return Ok(());
        }
        let mut items = std::mem::take(&mut self.buckets[b_idx]);
        let total_len = self.bucket_bytes[b_idx];
        self.bucket_bytes[b_idx] = 0;

        // File-Group SimHash Routing: clusters distinct homologous files together while keeping
        // multi-chunk sequences from the SAME file (`origin_group`) in unbroken sequential order!
        if cls != StreamClass::JpegDctGrid {
            items.sort_by_key(|it| (it.group_simhash, it.origin_group, it.seq_in_group, it.chunk_id));
        }

        check_cluster_id_available(self.next_cluster_id)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let cluster_id = self.next_cluster_id;
        self.next_cluster_id += 1;

        let mut raw = Vec::with_capacity(total_len);
        let mut chunk_lens = Vec::with_capacity(items.len());
        let mut dct_hints = Vec::with_capacity(items.len());
        let mut single_hint = items[0].img_hint;

        for (k, it) in items.into_iter().enumerate() {
            if k > 0
                && single_hint.map(|h| (h.bpp, h.stride))
                    != it.img_hint.map(|h| (h.bpp, h.stride))
            {
                single_hint = None;
            }
            let offset_in_cluster = raw.len() as u32;
            let len = it.bytes.len() as u32;
            chunk_lens.push(it.bytes.len());
            dct_hints.push(it.dct_hint);
            raw.extend_from_slice(&it.bytes);
            self.chunk_descriptors[it.chunk_id as usize] = ChunkDescriptor {
                cluster_id,
                offset_in_cluster,
                len,
            };
        }

        self.ready_jobs.push(ReadyClusterJob {
            cluster_id,
            class: cls,
            raw,
            img_hint: single_hint,
            chunk_lens,
            dct_hints,
        });

        if self.ready_jobs.len() >= (self.workers * 2).max(4) {
            self.flush_ready_jobs()?;
        }
        Ok(())
    }

    fn flush_ready_jobs(&mut self) -> std::io::Result<()> {
        if self.ready_jobs.is_empty() {
            return Ok(());
        }
        let jobs = std::mem::take(&mut self.ready_jobs);
        let mut frames: Vec<Vec<u8>> = vec![Vec::new(); jobs.len()];
        let level = self.level;
        let chain_limit = self.chain_limit;

        if jobs.len() == 1 || self.workers == 1 {
            for (i, j) in jobs.iter().enumerate() {
                frames[i] = encode_optimal_cluster_frame(
                    &j.raw,
                    j.class,
                    j.img_hint,
                    &j.chunk_lens,
                    &j.dct_hints,
                    level,
                    chain_limit,
                );
            }
        } else {
            let batch = (jobs.len() + self.workers - 1) / self.workers;
            thread::scope(|s| {
                let mut j_rem = jobs.as_slice();
                let mut f_rem = frames.as_mut_slice();
                while !j_rem.is_empty() {
                    let take = batch.min(j_rem.len());
                    let (jh, jt) = j_rem.split_at(take);
                    let (fh, ft) = f_rem.split_at_mut(take);
                    j_rem = jt;
                    f_rem = ft;
                    s.spawn(move || {
                        for (j, slot) in jh.iter().zip(fh.iter_mut()) {
                            *slot = encode_optimal_cluster_frame(
                                &j.raw,
                                j.class,
                                j.img_hint,
                                &j.chunk_lens,
                                &j.dct_hints,
                                level,
                                chain_limit,
                            );
                        }
                    });
                }
            });
        }

        for (j, plain_frame) in jobs.into_iter().zip(frames.into_iter()) {
            debug_assert_eq!(j.cluster_id as usize, self.cluster_descriptors.len());
            let disk_frame = if let Some(ref key) = self.aead_key {
                aead_seal_frame(key, j.cluster_id, b"PZM1-CLUSTER", &plain_frame)
            } else {
                plain_frame
            };

            if self.enable_parity {
                if disk_frame.len() > self.parity_stripe.len() {
                    self.parity_stripe.resize(disk_frame.len(), 0);
                }
                for (p, &b) in self.parity_stripe.iter_mut().zip(disk_frame.iter()) {
                    *p ^= b;
                }
            }

            let file_offset = self.written_offset;
            let crc = crc32_ieee(&disk_frame);
            self.writer.write_all(&disk_frame)?;
            self.written_offset += disk_frame.len() as u64;
            self.cluster_descriptors.push(ClusterDescriptor {
                file_offset,
                compressed_len: disk_frame.len() as u32,
                uncompressed_len: j.raw.len() as u32,
                stream_class: j.class as u8,
                crc32: crc,
            });
        }
        Ok(())
    }

    fn intern_atom_grouped(
        &mut self,
        bytes: &[u8],
        class: StreamClass,
        group_simhash: u64,
        origin_group: u32,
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

        let img_key = img_hint.map(|h| (h.bpp, h.stride));
        let b_idx = class as usize;
        let max_items = if class == StreamClass::JpegDctGrid { 8 } else { usize::MAX };
        let hint_mismatch = class == StreamClass::ImagePixels
            && !self.buckets[b_idx].is_empty()
            && self.buckets[b_idx][0].img_hint.map(|h| (h.bpp, h.stride)) != img_key;
        if !self.buckets[b_idx].is_empty()
            && (hint_mismatch
                || self.bucket_bytes[b_idx] + bytes.len() > self.cluster_target
                || self.buckets[b_idx].len() >= max_items)
        {
            self.seal_bucket(class)?;
        }

        self.bucket_bytes[b_idx] += bytes.len();
        self.buckets[b_idx].push(PendingChunkItem {
            chunk_id,
            group_simhash,
            origin_group,
            seq_in_group,
            img_hint,
            dct_hint,
            bytes: bytes.to_vec(),
        });

        if self.bucket_bytes[b_idx] >= self.cluster_target || self.buckets[b_idx].len() >= max_items {
            self.seal_bucket(class)?;
        }
        Ok(chunk_id)
    }

    fn intern_atom(
        &mut self,
        bytes: &[u8],
        class: StreamClass,
        img_hint: Option<ImageHint>,
    ) -> std::io::Result<u32> {
        let g = self.alloc_group_id();
        let sh = structural_simhash64(bytes);
        self.intern_atom_grouped(bytes, class, sh, g, 0, img_hint, None)
    }

    fn intern_dct_grid(
        &mut self,
        grid_le: &[u8],
        blocks_w: u16,
        blocks_h: u16,
        quant: Option<[u16; 64]>,
    ) -> std::io::Result<Vec<u32>> {
        let g = self.alloc_group_id();
        let row_bytes = (blocks_w as usize) * 128;
        if row_bytes == 0 {
            return Ok(Vec::new());
        }
        let band_target = if quant.is_some() { DCT_ADAPTIVE_BAND_TARGET } else { CLUSTER_TARGET_FAST };
        let max_rows_per_band = (band_target / row_bytes).max(1).min(blocks_h as usize);
        let mut ids = Vec::new();
        let mut row = 0usize;
        let mut seq = 0u32;
        while row < blocks_h as usize {
            let take_rows = max_rows_per_band.min((blocks_h as usize) - row);
            let s = row * row_bytes;
            let e = (row + take_rows) * row_bytes;
            let hint = Some(DctHint {
                blocks_w,
                blocks_h: take_rows as u16,
                quant,
            });
            ids.push(self.intern_atom_grouped(
                &grid_le[s..e],
                StreamClass::JpegDctGrid,
                0,
                g,
                seq,
                None,
                hint,
            )?);
            row += take_rows;
            seq += 1;
        }
        Ok(ids)
    }

    fn intern_fastcdc(
        &mut self,
        bytes: &[u8],
        class: StreamClass,
        img_hint: Option<ImageHint>,
    ) -> std::io::Result<Vec<u32>> {
        let group_id = self.alloc_group_id();
        let group_sh = structural_simhash64(bytes);

        if let Some(hint) = img_hint {
            let stride = hint.stride as usize;
            if stride > 0 && bytes.len() % stride == 0 {
                let rows_per_band = (256 * 1024 / stride).max(1);
                let band_bytes = rows_per_band * stride;
                let mut ids = Vec::new();
                let mut off = 0usize;
                let mut seq = 0u32;
                while off < bytes.len() {
                    let end = (off + band_bytes).min(bytes.len());
                    ids.push(self.intern_atom_grouped(
                        &bytes[off..end],
                        class,
                        group_sh,
                        group_id,
                        seq,
                        Some(hint),
                        None,
                    )?);
                    off = end;
                    seq += 1;
                }
                return Ok(ids);
            }
        }
        let ranges = fastcdc_ranges(bytes);
        let mut ids = Vec::with_capacity(ranges.len());
        for (seq, (s, e)) in ranges.into_iter().enumerate() {
            ids.push(self.intern_atom_grouped(
                &bytes[s..e],
                class,
                group_sh,
                group_id,
                seq as u32,
                None,
                None,
            )?);
        }
        Ok(ids)
    }


    /// Estimated marginal archived cost of storing `parts` (canonical/recipe/gap
    /// byte strings with the stream class each would be interned under): FastCDC-
    /// chunk each part, drop chunks already in the dedup map or repeated within
    /// this estimate, then sum REAL optimal cluster-frame lengths over the missed
    /// bytes per part (windowed at 2 MiB chunk boundaries). Using the actual
    /// cluster encoder — lifted/text DAGs included — as the estimator matches the
    /// cost `finish` will really pay, per part, without inventing cross-part LZ:
    /// parts land in different class clusters when sealed.
    fn estimate_parts_cost(&self, parts: &[(&[u8], StreamClass)]) -> u64 {
        let mut seen: HashSet<[u8; 32]> = HashSet::new();
        let mut total: u64 = 0;
        for &(part, class) in parts {
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk_lens: Vec<usize> = Vec::new();
            for (start, end) in fastcdc_ranges(part) {
                let slice = &part[start..end];
                if slice.is_empty() {
                    continue;
                }
                let digest = sha256(slice);
                if self.dedup_map.contains_key(&digest) || !seen.insert(digest) {
                    continue;
                }
                buf.extend_from_slice(slice);
                chunk_lens.push(slice.len());
                if buf.len() >= 2 * 1024 * 1024 {
                    let hints = vec![None; chunk_lens.len()];
                    total += encode_optimal_cluster_frame(
                        &buf,
                        class,
                        None,
                        &chunk_lens,
                        &hints,
                        self.level,
                        self.chain_limit,
                    )
                    .len() as u64;
                    buf.clear();
                    chunk_lens.clear();
                }
            }
            if !buf.is_empty() {
                let hints = vec![None; chunk_lens.len()];
                total += encode_optimal_cluster_frame(
                    &buf,
                    class,
                    None,
                    &chunk_lens,
                    &hints,
                    self.level,
                    self.chain_limit,
                )
                .len() as u64;
            }
        }
        total
    }

    /// Per-file Never-Bloat decision: peel only if the estimated marginal archived
    /// cost of the peeled representation does not exceed the estimated marginal
    /// cost of storing the raw container bytes by more than `margin_pct` percent.
    /// Margins are calibrated per container kind against measured estimator bias
    /// on the shipped fixtures (the frame-length estimator cannot credit future
    /// cross-file dedup, and per-part frame overheads/noise dominate for tiny
    /// files): PDF 125% (bundled vector PDF alone measures est. ratio 1.17 yet
    /// its real peeled archive beats raw), ZIP 125% (ratio 1.16 on the lab
    /// stored-ZIP fixture at tiny absolute estimates — frame overheads dominate
    /// and future cross-file dedup of entries is unknowable at decision time;
    /// spec_v2 docx measures 1.05),
    /// TAR 125% (ratio 0.11 on the demo tar, >1.05 only on a tiny 5.6KiB
    /// fixture where per-part frame overheads dominate a single raw frame), DEFLATE 90% (require a 10% estimated win:
    /// match-heavy mutated gzip measures 0.94 while its real peeled archive
    /// expands past raw, because canonical/recipe split into separate clusters
    /// with per-cluster overheads the per-part estimate only approximates).
    /// The archive-level exact safety net in the pack entry points remains the
    /// backstop if estimates collectively miss.
    fn peel_pays(
        &self,
        raw_bytes: &[u8],
        peeled_parts: &[(&[u8], StreamClass)],
        margin_pct: u64,
    ) -> bool {
        let peeled_est = self.estimate_parts_cost(peeled_parts);
        let raw_class = classify_payload(raw_bytes, "");
        let raw_est = self.estimate_parts_cost(&[(raw_bytes, raw_class)]);
        // +64B slack absorbs one DAG frame-header overhead: a peeled file is
        // framed per part while raw is a single frame, which otherwise dominates
        // the comparison at tiny absolute sizes (e.g. a 5.6KiB tar: 178 vs 137).
        peeled_est * 100 <= raw_est * margin_pct + 6400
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
                let comp_recipe_len = prism_vm::rans::rans_encode_4x(&png.recipe).len();
                if has_dedup || comp_recipe_len <= raw_bytes.len() / 4 + 256 {
                    self.containers_peeled += 1;
                    let filter_chunk =
                        self.intern_atom(&png.filters, StreamClass::ReplayResiduals, None)?;
                    let hint = Some(ImageHint {
                        bpp: png.bpp,
                        stride: png.stride_bytes,
                    });
                    let pixel_chunks =
                        self.intern_fastcdc(&png.pixels, StreamClass::ImagePixels, hint)?;
                    let recipe_chunk =
                        self.intern_atom(&png.recipe, StreamClass::ReplayResiduals, None)?;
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
                // Per-file Never-Bloat Cost Guard: unless a component grid already
                // deduplicates against earlier files, require the exact DctSpatial
                // packed-size estimate (+ recipe) to beat the raw JPEG size. This
                // runs at every size: a large progressive JPEG whose packed streams
                // exceed its own bytes must fall back to Raw even though a paired
                // baseline sharing the grid still peels via the dedup path above.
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
                        self.intern_atom(&jpg.recipe, StreamClass::ReplayResiduals, None)?;
                    return Ok(FileFormula::PeeledJpegV2 {
                        comp_grid_chunks,
                        recipe_chunk,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::Zip(z) => {
                let mut parts: Vec<(&[u8], StreamClass)> =
                    vec![(&z.gap_blob, StreamClass::ReplayResiduals)];
                for e in &z.entries {
                    parts.push((
                        &e.inner_bytes,
                        classify_payload(&e.inner_bytes, ""),
                    ));
                    if let Some(rc) = &e.deflate_recipe {
                        parts.push((rc, StreamClass::ReplayResiduals));
                    }
                }
                let pays = self.peel_pays(raw_bytes, &parts, 125);
                if pays {
                    self.containers_peeled += 1;
                    let gap_blob_chunk =
                        self.intern_atom(&z.gap_blob, StreamClass::ReplayResiduals, None)?;
                    let mut bindings = Vec::with_capacity(z.entries.len());
                    for e in z.entries {
                        let inner_formula =
                            Box::new(self.ingest_bytes(&e.inner_bytes, "", depth + 1)?);
                        let deflate_recipe_chunk = match e.deflate_recipe.as_ref() {
                            Some(rc) => {
                                Some(self.intern_atom(rc, StreamClass::ReplayResiduals, None)?)
                            }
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
            PrePeeledKind::Pdf(pdf) => {
                let mut parts: Vec<(&[u8], StreamClass)> =
                    vec![(&pdf.gap_blob, StreamClass::ProseAndCode)];
                for seg in &pdf.segments {
                    parts.push((
                        &seg.peeled.plaintext,
                        classify_payload(&seg.peeled.plaintext, ""),
                    ));
                    parts.push((&seg.peeled.recipe, StreamClass::ReplayResiduals));
                }
                let pays = self.peel_pays(raw_bytes, &parts, 125);
                if pays {
                    self.containers_peeled += 1;
                    self.pdf_streams_peeled += pdf.segments.len();
                    let gap_blob_chunk =
                        self.intern_atom(&pdf.gap_blob, StreamClass::ProseAndCode, None)?;
                    let mut seg_bindings = Vec::with_capacity(pdf.segments.len());
                    for seg in pdf.segments {
                        let cls = classify_payload(&seg.peeled.plaintext, "");
                        let canonical_chunks =
                            self.intern_fastcdc(&seg.peeled.plaintext, cls, None)?;
                        let recipe_chunk = self.intern_atom(
                            &seg.peeled.recipe,
                            StreamClass::ReplayResiduals,
                            None,
                        )?;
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
                    let inner = self.ingest_pre_peeled(img, "jpg", PrePeeledKind::JpegV2(jpg), depth + 1)?;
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
                let mut parts: Vec<(&[u8], StreamClass)> =
                    vec![(&tar.gap_blob, StreamClass::ReplayResiduals)];
                for e in &tar.entries {
                    parts.push((
                        &e.inner_bytes,
                        classify_payload(&e.inner_bytes, &e.hint_ext),
                    ));
                }
                let pays = self.peel_pays(raw_bytes, &parts, 105);
                if pays {
                    self.containers_peeled += 1;
                    let gap_blob_chunk =
                        self.intern_atom(&tar.gap_blob, StreamClass::ReplayResiduals, None)?;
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
                // Note: if GZIP wraps a `.tar` (`tar.gz`), `ingest_bytes` on `gz.plaintext` could peel it,
                // while `PeeledDeflate` stores `canonical_chunks` directly (FastCDC already deduplicates `.tar` 512B blocks!).
                let pays = self.peel_pays(raw_bytes, &[
                    (
                        &gz.plaintext,
                        classify_payload(&gz.plaintext, ""),
                    ),
                    (&gz.recipe, StreamClass::ReplayResiduals),
                ], 90);
                if pays {
                    self.containers_peeled += 1;
                    let cls = classify_payload(&gz.plaintext, "");
                    let canonical_chunks = self.intern_fastcdc(&gz.plaintext, cls, None)?;
                    let recipe_chunk =
                        self.intern_atom(&gz.recipe, StreamClass::ReplayResiduals, None)?;
                    return Ok(FileFormula::PeeledDeflate {
                        canonical_chunks,
                        recipe_chunk,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::Zlib(zl) => {
                let pays = self.peel_pays(raw_bytes, &[
                    (
                        &zl.plaintext,
                        classify_payload(&zl.plaintext, ""),
                    ),
                    (&zl.recipe, StreamClass::ReplayResiduals),
                ], 90);
                if pays {
                    self.containers_peeled += 1;
                    let cls = classify_payload(&zl.plaintext, "");
                    let canonical_chunks = self.intern_fastcdc(&zl.plaintext, cls, None)?;
                    let recipe_chunk =
                        self.intern_atom(&zl.recipe, StreamClass::ReplayResiduals, None)?;
                    return Ok(FileFormula::PeeledDeflate {
                        canonical_chunks,
                        recipe_chunk,
                        original_len: raw_bytes.len() as u32,
                    });
                }
            }
            PrePeeledKind::Raw => {}
        }

        let cls = classify_payload(raw_bytes, hint_ext);
        let ids = self.intern_fastcdc(raw_bytes, cls, None)?;
        Ok(FileFormula::DirectChunks(ids))
    }

    fn ingest_bytes(
        &mut self,
        bytes: &[u8],
        hint_ext: &str,
        depth: usize,
    ) -> std::io::Result<FileFormula> {
        let peeled = if depth < 2 {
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
        let mut hasher = prism_isa::Sha256::new();
        let mut total_size: u64 = 0;
        let mut chunk_ids: Vec<u32> = Vec::new();
        let mut window = vec![0u8; 2 * 1024 * 1024];
        let mut cls_opt: Option<StreamClass> = None;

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
            let cls = *cls_opt.get_or_insert_with(|| classify_payload(slice, hint_ext));
            let ids = self.intern_fastcdc(slice, cls, None)?;
            chunk_ids.extend_from_slice(&ids);
        }

        Ok((
            total_size,
            hasher.finalize(),
            FileFormula::DirectChunks(chunk_ids),
        ))
    }

    fn finish(self, files: Vec<FileEntry>, raw_input_bytes: u64) -> std::io::Result<(W, PackStats)> {
        self.finish_with_ext(files, raw_input_bytes, None)
    }

    fn finish_with_ext(
        mut self,
        files: Vec<FileEntry>,
        raw_input_bytes: u64,
        ext_meta: Option<prism_vm::archive_reader::ExtMetadataTable>,
    ) -> std::io::Result<(W, PackStats)> {
        for c_id in 0..StreamClass::COUNT {
            self.seal_bucket(StreamClass::from_u8(c_id as u8))?;
        }
        self.flush_ready_jobs()?;

        // Emit optional Striped XOR Parity Self-Healing Record before Index Frame!
        if self.enable_parity {
            self.writer.write_all(&PZM_PARITY_MAGIC)?;
            let plen = self.parity_stripe.len() as u32;
            self.writer.write_all(&plen.to_le_bytes())?;
            self.writer.write_all(&self.parity_stripe)?;
            self.written_offset += 12 + (plen as u64);
            self.parity_stripe.clear();
        }

        let unique_chunks = self.chunk_descriptors.len();
        let clusters_created = self.cluster_descriptors.len();
        let files_packed = files.len();

        let index = ArchiveIndex {
            clusters: self.cluster_descriptors,
            chunks: self.chunk_descriptors,
            files,
            ext_meta,
        };
        let index_raw = index.encode();
        let index_plain_frame = encode_basic_frame(&index_raw, self.chain_limit.min(64));
        let index_disk_frame = if let Some(ref key) = self.aead_key {
            aead_seal_frame(key, INDEX_FRAME_ID, b"PZM1-INDEX", &index_plain_frame)
        } else {
            index_plain_frame
        };

        let idx_offset = self.written_offset;
        let idx_comp_len = index_disk_frame.len() as u64;
        let idx_raw_len = index_raw.len() as u32;
        let idx_crc = crc32_ieee(&index_disk_frame);

        self.writer.write_all(&index_disk_frame)?;
        self.written_offset += idx_comp_len;

        self.writer.write_all(&idx_offset.to_le_bytes())?;
        self.writer.write_all(&idx_comp_len.to_le_bytes())?;
        self.writer.write_all(&idx_raw_len.to_le_bytes())?;
        self.writer.write_all(&idx_crc.to_le_bytes())?;
        self.writer.write_all(&PZM_MAGIC_TAIL)?;
        self.written_offset += 28;
        self.writer.flush()?;

        let stats = PackStats {
            files_packed,
            containers_peeled: self.containers_peeled,
            pdf_streams_peeled: self.pdf_streams_peeled,
            jpegs_peeled: self.jpegs_peeled,
            raw_input_bytes,
            canonical_expanded_bytes: self.canonical_expanded_bytes,
            dedup_saved_bytes: self.dedup_saved_bytes,
            archive_bytes: self.written_offset,
            clusters_created,
            unique_chunks,
            encrypted: self.aead_key.is_some(),
            has_parity: self.enable_parity,
        };
        Ok((self.writer, stats))
    }
}

pub struct InputMemFile {
    pub path: String,
    pub bytes: Vec<u8>,
    pub mode: u32,
    pub mtime: u64,
}

pub fn pack_files_to_vec(
    files: &[InputMemFile],
    level: u8,
) -> Result<(Vec<u8>, PackStats), IsaError> {
    pack_files_to_vec_with_options(
        files,
        &PackOptions {
            level,
            ..PackOptions::default()
        },
    )
}

fn mem_files_have_ext_types(files: &[InputMemFile]) -> bool {
    files.iter().any(|f| {
        entry_is_symlink_mode(f.mode) || entry_is_dir_mode(f.mode) || f.path.ends_with('/')
    })
}

fn pack_files_inner(
    files: &[InputMemFile],
    opts: &PackOptions,
    force_raw: bool,
) -> Result<(Vec<u8>, PackStats), IsaError> {
    let cluster_target = if opts.level.clamp(1, 9) >= 6 {
        CLUSTER_TARGET_DEEP
    } else {
        CLUSTER_TARGET_FAST
    };
    pack_files_inner_with_target(files, opts, force_raw, cluster_target)
}

fn pack_files_inner_with_target(
    files: &[InputMemFile],
    opts: &PackOptions,
    force_raw: bool,
    cluster_target: usize,
) -> Result<(Vec<u8>, PackStats), IsaError> {
    let ext_fs = mem_files_have_ext_types(files);
    let mut engine = StreamingPackEngine::new_with_options_and_target(
        Vec::new(),
        opts,
        ext_fs,
        cluster_target,
    )
    .map_err(|_| IsaError::CorruptStream("io"))?;
    let mut entries = Vec::with_capacity(files.len());
    let mut raw_input_bytes: u64 = 0;

    for f in files {
        let is_dir = entry_is_dir_mode(f.mode) || f.path.ends_with('/');
        let is_link = entry_is_symlink_mode(f.mode);
        // Directories are zero-length entries (path stored without trailing slash, type in mode).
        // Symlink content is the target bytes, stored unpeeled as DirectChunks.
        let content: &[u8] = if is_dir { b"" } else { &f.bytes };
        raw_input_bytes += content.len() as u64;
        let ext = if is_dir || is_link {
            String::new()
        } else {
            Path::new(&f.path)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase()
        };
        let digest = sha256(content);
        let formula = if force_raw || is_dir || is_link {
            engine
                .ingest_pre_peeled(content, &ext, PrePeeledKind::Raw, 0)
                .map_err(|_| IsaError::CorruptStream("io"))?
        } else {
            engine
                .ingest_bytes(content, &ext, 0)
                .map_err(|_| IsaError::CorruptStream("io"))?
        };
        let stored_path = if is_dir {
            f.path.trim_end_matches('/').to_string()
        } else {
            f.path.clone()
        };
        let stored_mode = if is_dir {
            MODE_TYPE_DIR | (f.mode & 0o7777)
        } else if is_link {
            MODE_TYPE_SYMLINK | (f.mode & 0o777)
        } else {
            f.mode
        };
        entries.push(FileEntry {
            path: stored_path,
            original_size: content.len() as u64,
            mode: stored_mode,
            mtime: f.mtime,
            sha256: digest,
            formula,
        });
    }

    engine
        .finish(entries, raw_input_bytes)
        .map_err(|_| IsaError::CorruptStream("io"))
}

pub fn pack_files_to_vec_with_options(
    files: &[InputMemFile],
    opts: &PackOptions,
) -> Result<(Vec<u8>, PackStats), IsaError> {
    let (mut archive, mut stats) = pack_files_inner(files, opts, false)?;
    // Archive-level Never-Bloat is now only a last-resort safety net: per-file
    // decisions in `ingest_pre_peeled` already store losing containers Raw
    // individually, so this rebuild fires only if the finished archive still
    // EXPANDED past total raw input (heuristic estimates can collectively miss).
    // It no longer fires at >95% of raw — that treated one incompressible file
    // as a reason to discard profitable peeling/dedup of every other file.
    if stats.containers_peeled > 0
        && stats.raw_input_bytes > 0
        && stats.archive_bytes > stats.raw_input_bytes
    {
        let (cand, cand_stats) = pack_files_inner(files, opts, true)?;
        if (cand.len() as u64) < stats.archive_bytes {
            archive = cand;
            stats = cand_stats;
        }
    }
    verify_archive_bytes_with_passphrase(&archive, opts.passphrase.as_deref().map(|s| s.as_bytes()))?;
    Ok((archive, stats))
}

/// Pack in-memory files using a named [`PackProfile`]. `opts` supplies
/// `passphrase`, `parity`, and `verify_after`; `opts.level` is overridden by
/// `profile.default_level()`.
pub fn pack_files_to_vec_with_profile(
    files: &[InputMemFile],
    profile: PackProfile,
    opts: &PackOptions,
) -> Result<(Vec<u8>, PackStats), IsaError> {
    let eff_opts = profile.to_pack_options(opts.verify_after, opts.passphrase.clone(), opts.parity);
    let force_raw = !profile.allow_container_peel();
    let cluster_target = profile.cluster_target();
    let (mut archive, mut stats) =
        pack_files_inner_with_target(files, &eff_opts, force_raw, cluster_target)?;
    if !force_raw
        && stats.containers_peeled > 0
        && stats.raw_input_bytes > 0
        && stats.archive_bytes > stats.raw_input_bytes
    {
        let (cand, cand_stats) =
            pack_files_inner_with_target(files, &eff_opts, true, cluster_target)?;
        if (cand.len() as u64) < stats.archive_bytes {
            archive = cand;
            stats = cand_stats;
        }
    }
    verify_archive_bytes_with_passphrase(
        &archive,
        eff_opts.passphrase.as_deref().map(|s| s.as_bytes()),
    )?;
    Ok((archive, stats))
}

pub fn verify_archive_bytes(archive: &[u8]) -> Result<usize, IsaError> {
    verify_archive_bytes_with_passphrase(archive, None)
}

pub fn verify_archive_bytes_with_passphrase(
    archive: &[u8],
    passphrase: Option<&[u8]>,
) -> Result<usize, IsaError> {
    let reader = MemoryArchiveReader::open_with_passphrase(archive, passphrase)?;
    let mut cache: Vec<Option<Vec<u8>>> = vec![None; reader.index.clusters.len()];
    for entry in &reader.index.files {
        let extracted = reader.eval_formula(&entry.formula, &mut cache)?;
        if extracted.len() as u64 != entry.original_size || sha256(&extracted) != entry.sha256 {
            return Err(IsaError::ChecksumMismatch);
        }
    }
    Ok(reader.index.files.len())
}

// ---------------------------------------------------------------------------
// Seek-Based Bounded-RAM `StreamArchiveReader` (`O(1)` Footer Open + AEAD + Parity)
// ---------------------------------------------------------------------------

/// Filename lookup shared by the streaming and in-memory archive readers.
///
/// Duplicate paths resolve to the **first** matching entry, preserving the
/// semantics of a linear `.position(|f| f.path == target)` scan.
///
/// `StreamArchiveReader` (in this crate) builds a `HashMap<String, usize>`
/// once at open, so its inherent `file_index_by_path` is O(1) average.
/// `MemoryArchiveReader` is defined in the `prism-vm` crate, which is
/// outside this change's scope, so it cannot carry a cached map field;
/// its implementation of this trait is a linear first-match scan. Callers
/// who need cached lookups for in-memory archives can build the same map
/// once from `reader.index.files` with [`build_path_index`].
pub trait FilePathLookup {
    fn file_index_by_path(&self, path: &str) -> Option<usize>;
}

/// Build a first-match path → file index map from `files` in index order.
pub fn build_path_index(files: &[FileEntry]) -> HashMap<String, usize> {
    let mut map = HashMap::with_capacity(files.len());
    for (idx, f) in files.iter().enumerate() {
        map.entry(f.path.clone()).or_insert(idx);
    }
    map
}

impl FilePathLookup for MemoryArchiveReader<'_> {
    fn file_index_by_path(&self, path: &str) -> Option<usize> {
        self.index.files.iter().position(|f| f.path == path)
    }
}

pub struct StreamArchiveReader {
    file: File,
    pub archive_len: u64,
    pub flags: u32,
    aead_key: Option<[u8; 32]>,
    parity_offset_and_len: Option<(u64, u32)>,
    pub index: ArchiveIndex,
    /// First-match path → file index, built once at open (see [`build_path_index`]).
    path_index: HashMap<String, usize>,
    lru_order: VecDeque<usize>,
    lru_map: HashMap<usize, Vec<u8>>,
    max_cached_clusters: usize,
    /// Reused LZ predictor scratch. `replay_deflate_decode_with_scratch`
    /// resets it per stream (`predictor.reset(profile_id)`), so reuse
    /// across files is safe and avoids reallocating the ~400 KiB tables
    /// (two `[i32; 32768]` + `[u16; 32768]`) on every extraction.
    lz_pred: Box<ReferenceLzPredictor>,
    pub disk_bytes_read: u64,
    pub clusters_decoded: usize,
    pub clusters_healed: usize,
}

impl StreamArchiveReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_passphrase(path, None)
    }

    pub fn open_with_passphrase(path: &Path, passphrase: Option<&[u8]>) -> Result<Self, String> {
        Self::open_with_passphrase_and_limits(path, passphrase, ResourceLimits::default())
    }

    pub fn open_with_passphrase_and_limits(
        path: &Path,
        passphrase: Option<&[u8]>,
        limits: ResourceLimits,
    ) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let archive_len = file.metadata().map_err(|e| e.to_string())?.len();
        if archive_len < 36 {
            return Err("archive too small".into());
        }

        let mut head = [0u8; 36];
        let head_len = (archive_len as usize).min(36);
        file.read_exact(&mut head[..head_len]).map_err(|e| e.to_string())?;
        let header = parse_header_v1(&head[..head_len]).map_err(|e| match e {
            IsaError::InvalidMagic => "invalid PZM\\x01 header magic".to_string(),
            other => format!("archive header: {other:?}"),
        })?;
        let flags = header.flags;
        let mut disk_read: u64 = header.data_offset as u64;

        let aead_key = if header.is_encrypted() {
            let pass = passphrase.ok_or_else(|| {
                "archive is encrypted with ChaCha20-Poly1305 (--password required)".to_string()
            })?;
            header.derive_key(pass).map_err(|e| format!("archive key derivation: {e:?}"))?
        } else {
            None
        };

        file.seek(SeekFrom::End(-28)).map_err(|e| e.to_string())?;
        let mut footer = [0u8; 28];
        file.read_exact(&mut footer).map_err(|e| e.to_string())?;
        disk_read += 28;
        if footer[24..28] != PZM_MAGIC_TAIL {
            return Err("invalid MZP\\x01 footer magic".into());
        }

        let idx_offset = u64::from_le_bytes(footer[0..8].try_into().unwrap());
        let idx_comp_len = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let idx_raw_len = u32::from_le_bytes(footer[16..20].try_into().unwrap());
        let idx_crc = u32::from_le_bytes(footer[20..24].try_into().unwrap());

        limits.validate_index_frame_bounds(archive_len, idx_offset, idx_comp_len, idx_raw_len)?;

        file.seek(SeekFrom::Start(idx_offset))
            .map_err(|e| e.to_string())?;
        let mut idx_disk_frame = vec![0u8; idx_comp_len as usize];
        file.read_exact(&mut idx_disk_frame).map_err(|e| e.to_string())?;
        disk_read += idx_comp_len;
        if crc32_ieee(&idx_disk_frame) != idx_crc {
            return Err("index frame CRC32 mismatch".into());
        }

        let idx_raw = if let Some(ref key) = aead_key {
            let plain = aead_open_frame(key, INDEX_FRAME_ID, b"PZM1-INDEX", &idx_disk_frame)
                .map_err(|e| e.to_string())?;
            execute_cluster_frame(&plain).map_err(|e| e.to_string())?
        } else {
            execute_cluster_frame(&idx_disk_frame).map_err(|e| e.to_string())?
        };
        if (idx_raw.len() as u64) > limits.max_index_raw_bytes {
            return Err(format!(
                "resource limit: decoded index size {} B exceeds limit {} B",
                idx_raw.len(),
                limits.max_index_raw_bytes
            ));
        }
        if idx_raw.len() != idx_raw_len as usize {
            return Err(format!(
                "index decoded length mismatch: footer declared {} B, decoded {} B",
                idx_raw_len,
                idx_raw.len()
            ));
        }
        let index = ArchiveIndex::decode(&idx_raw).map_err(|e| e.to_string())?;
        limits.validate_index(&index, archive_len)?;

        let parity_offset_and_len = if (flags & PZM_FLAG_PARITY) != 0 {
            let last_end = index
                .clusters
                .last()
                .and_then(|c| c.file_offset.checked_add(c.compressed_len as u64))
                .unwrap_or(if aead_key.is_some() { 24 } else { 8 });
            if idx_offset >= last_end.saturating_add(12) {
                file.seek(SeekFrom::Start(last_end)).map_err(|e| e.to_string())?;
                let mut phdr = [0u8; 12];
                file.read_exact(&mut phdr).map_err(|e| e.to_string())?;
                disk_read += 12;
                if phdr[..8] == PZM_PARITY_MAGIC {
                    let plen = u32::from_le_bytes(phdr[8..12].try_into().unwrap());
                    if (plen as u64) <= limits.max_parity_stripe_bytes
                        && last_end
                            .checked_add(12)
                            .and_then(|x| x.checked_add(plen as u64))
                            == Some(idx_offset)
                    {
                        Some((last_end + 12, plen))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let path_index = build_path_index(&index.files);

        Ok(Self {
            file,
            archive_len,
            flags,
            aead_key,
            parity_offset_and_len,
            index,
            path_index,
            lru_order: VecDeque::with_capacity(STREAM_LRU_CLUSTERS),
            lru_map: HashMap::with_capacity(STREAM_LRU_CLUSTERS),
            max_cached_clusters: STREAM_LRU_CLUSTERS,
            lz_pred: Box::new(ReferenceLzPredictor::new(0)),
            disk_bytes_read: disk_read,
            clusters_decoded: 0,
            clusters_healed: 0,
        })
    }

    pub fn inspect_cluster_pipeline(&mut self, cluster_id: usize) -> Result<(usize, String), String> {
        let cd = *self
            .index
            .clusters
            .get(cluster_id)
            .ok_or_else(|| "cluster_id out of bounds".to_string())?;
        let head = if let Some(ref key) = self.aead_key {
            if (cd.compressed_len as u64) > MAX_CLUSTER_COMP_BYTES {
                return Err(format!(
                    "resource limit: cluster {} compressed size {} B exceeds limit {} B",
                    cluster_id, cd.compressed_len, MAX_CLUSTER_COMP_BYTES
                ));
            }
            self.file
                .seek(SeekFrom::Start(cd.file_offset))
                .map_err(|e| e.to_string())?;
            let mut full_buf = vec![0u8; cd.compressed_len as usize];
            self.file.read_exact(&mut full_buf).map_err(|e| e.to_string())?;
            self.disk_bytes_read += cd.compressed_len as u64;
            aead_open_frame(key, cluster_id as u32, b"PZM1-CLUSTER", &full_buf)
                .map_err(|e| e.to_string())?
        } else {
            let probe_len = (cd.compressed_len as usize).min(2048);
            self.file
                .seek(SeekFrom::Start(cd.file_offset))
                .map_err(|e| e.to_string())?;
            let mut hdr_buf = vec![0u8; probe_len];
            self.file.read_exact(&mut hdr_buf).map_err(|e| e.to_string())?;
            self.disk_bytes_read += probe_len as u64;
            hdr_buf
        };
        if head.starts_with(&xforms::PZX_MAGIC) {
            return Ok((1, xforms::describe_pzx(&head)));
        }
        if head.starts_with(&xforms::CMX_MAGIC) {
            return Ok((1, xforms::describe_cmx()));
        }
        if head.starts_with(&prism_lzx::v7::MAGIC) {
            let desc = match prism_lzx::v7::frame::parse_header(&head) {
                Ok(hdr) => {
                    let mut p = hdr.body_offset;
                    match prism_lzx::v7::frame::read_varint(&head, &mut p) {
                        Ok(bhdr) => match prism_lzx::v7::TransformId::from_u8((bhdr & 0x0F) as u8) {
                            Ok(tid) => format!("PzsV7({tid:?}, wlog={})", hdr.wlog),
                            Err(_) => format!("PzsV7(wlog={})", hdr.wlog),
                        },
                        Err(_) => format!("PzsV7(wlog={})", hdr.wlog),
                    }
                }
                Err(_) => "PzsV7".to_string(),
            };
            return Ok((1, desc));
        }
        let mut cur = 0usize;
        let recipe = DagRecipe::decode(&head, &mut cur).map_err(|e| e.to_string())?;
        Ok((recipe.nodes.len(), recipe.describe_pipeline()))
    }

    pub fn inspect_cluster_recipe(&mut self, cluster_id: usize) -> Result<DagRecipe, String> {
        let cd = *self
            .index
            .clusters
            .get(cluster_id)
            .ok_or_else(|| "cluster_id out of bounds".to_string())?;
        if let Some(ref key) = self.aead_key {
            if (cd.compressed_len as u64) > MAX_CLUSTER_COMP_BYTES {
                return Err(format!(
                    "resource limit: cluster {} compressed size {} B exceeds limit {} B",
                    cluster_id, cd.compressed_len, MAX_CLUSTER_COMP_BYTES
                ));
            }
            self.file
                .seek(SeekFrom::Start(cd.file_offset))
                .map_err(|e| e.to_string())?;
            let mut full_buf = vec![0u8; cd.compressed_len as usize];
            self.file.read_exact(&mut full_buf).map_err(|e| e.to_string())?;
            self.disk_bytes_read += cd.compressed_len as u64;
            let plain = aead_open_frame(key, cluster_id as u32, b"PZM1-CLUSTER", &full_buf)
                .map_err(|e| e.to_string())?;
            let mut cur = 0usize;
            DagRecipe::decode(&plain, &mut cur).map_err(|e| e.to_string())
        } else {
            let probe_len = (cd.compressed_len as usize).min(2048);
            self.file
                .seek(SeekFrom::Start(cd.file_offset))
                .map_err(|e| e.to_string())?;
            let mut hdr_buf = vec![0u8; probe_len];
            self.file.read_exact(&mut hdr_buf).map_err(|e| e.to_string())?;
            self.disk_bytes_read += probe_len as u64;
            let mut cur = 0usize;
            DagRecipe::decode(&hdr_buf, &mut cur).map_err(|e| e.to_string())
        }
    }

    /// First-match path lookup, O(1) average via the map built once at open.
    ///
    /// If `index.files` is mutated directly after open (it is a `pub`
    /// field) the cached hit is verified against the live entry and a
    /// miss falls back to a linear first-match scan, so results stay
    /// correct (and identical to `.position(...)` semantics) either way.
    pub fn file_index_by_path(&self, path: &str) -> Option<usize> {
        if let Some(&idx) = self.path_index.get(path) {
            if self.index.files.get(idx).map(|f| f.path.as_str()) == Some(path) {
                return Some(idx);
            }
        }
        self.index.files.iter().position(|f| f.path == path)
    }

    /// Borrow the entry's small scalar fields, then evaluate its formula
    /// against `&self.index` (no `ArchiveIndex` clone) using a split-borrow
    /// cluster source over the disjoint reader fields and the predictor
    /// scratch stored on `self`.
    fn eval_entry(&mut self, file_idx: usize) -> Result<(Vec<u8>, u64, [u8; 32], String), String> {
        let (original_size, expected_sha, path) = {
            let entry = self
                .index
                .files
                .get(file_idx)
                .ok_or_else(|| "file index out of bounds".to_string())?;
            (entry.original_size, entry.sha256, entry.path.clone())
        };
        let formula = &self.index.files[file_idx].formula;
        let is_heavy = matches!(
            formula,
            FileFormula::PeeledPdf { ref segments, .. } if segments.len() >= 8
        ) || matches!(
            formula,
            FileFormula::PeeledPdfNested { .. }
                | FileFormula::Spliced { .. }
                | FileFormula::PeeledDeflateNested { .. }
        ) || matches!(
            formula,
            FileFormula::PeeledZip { ref entries, .. } if entries.len() >= 4
        );
        let workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if workers > 1 {
            let mut ch_ids = Vec::new();
            formula.referenced_chunks(&mut ch_ids);
            let mut uniq_cids: Vec<usize> = ch_ids
                .into_iter()
                .filter_map(|chid| self.index.chunks.get(chid as usize).map(|c| c.cluster_id as usize))
                .collect();
            uniq_cids.sort_unstable();
            uniq_cids.dedup();
            let total_need: u64 = uniq_cids
                .iter()
                .filter_map(|&cid| self.index.clusters.get(cid).map(|c| c.uncompressed_len as u64))
                .sum();
            let n_uncached = uniq_cids.iter().filter(|cid| !self.lru_map.contains_key(cid)).count();
            if total_need <= 256 * 1024 * 1024 && (n_uncached >= 2 || is_heavy) {
                // Read raw needed frames sequentially (fast seek+read), then decode all uncached
                // referenced clusters in parallel and run recursive `eval_formula_par`!
                let mut raw_frames: Vec<(usize, Vec<u8>)> = Vec::with_capacity(n_uncached);
                let mut cached_only: Vec<usize> = Vec::new();
                for &cid in &uniq_cids {
                    if self.lru_map.contains_key(&cid) {
                        cached_only.push(cid);
                        continue;
                    }
                    let cd = *self
                        .index
                        .clusters
                        .get(cid)
                        .ok_or_else(|| "cluster_id out of bounds".to_string())?;
                    if (cd.compressed_len as u64) > MAX_CLUSTER_COMP_BYTES
                        || (cd.uncompressed_len as u64) > MAX_CLUSTER_UNCOMP_BYTES
                    {
                        return Err("cluster exceeds resource limits".to_string());
                    }
                    self.file
                        .seek(SeekFrom::Start(cd.file_offset))
                        .map_err(|e| e.to_string())?;
                    let mut disk_frame = vec![0u8; cd.compressed_len as usize];
                    self.file
                        .read_exact(&mut disk_frame)
                        .map_err(|e| e.to_string())?;
                    self.disk_bytes_read += cd.compressed_len as u64;
                    if crc32_ieee(&disk_frame) != cd.crc32 {
                        disk_frame = heal_cluster_from_disk(
                            &self.index,
                            &mut self.file,
                            self.parity_offset_and_len,
                            &mut self.disk_bytes_read,
                            &mut self.clusters_healed,
                            cid,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    raw_frames.push((cid, disk_frame));
                }
                raw_frames.sort_by_key(|(cid, _)| {
                    std::cmp::Reverse(self.index.clusters[*cid].uncompressed_len)
                });
                let decoded_slots: Vec<std::sync::Mutex<Option<Result<(usize, Vec<u8>), IsaError>>>> =
                    (0..raw_frames.len()).map(|_| std::sync::Mutex::new(None)).collect();
                let next_pos = std::sync::atomic::AtomicUsize::new(0);
                let n_rf = raw_frames.len();
                let n_cw = workers.min(n_rf.max(1));
                let aead_ref = &self.aead_key;
                let idx_ref = &self.index;
                let rf_ref = &raw_frames;
                let ds_ref = &decoded_slots;
                if n_rf > 0 {
                    thread::scope(|s| {
                        for _ in 0..n_cw {
                            let next_ref = &next_pos;
                            s.spawn(move || loop {
                                let p = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if p >= n_rf {
                                    break;
                                }
                                let (cid, ref frame) = rf_ref[p];
                                let ulen = idx_ref.clusters[cid].uncompressed_len;
                                let bwt_t = if n_rf <= 2 || ulen >= 16 * 1024 * 1024 {
                                    workers.min(8)
                                } else if ulen >= 4 * 1024 * 1024 {
                                    4
                                } else {
                                    1
                                };
                                let res = if let Some(ref key) = aead_ref {
                                    aead_open_frame(key, cid as u32, b"PZM1-CLUSTER", frame)
                                        .and_then(|plain| decode_cluster_frame_any_mt(&plain, bwt_t))
                                } else {
                                    decode_cluster_frame_any_mt(frame, bwt_t)
                                }
                                .map(|raw| (cid, raw));
                                *ds_ref[p].lock().unwrap() = Some(res);
                            });
                        }
                    });
                }
                let mut pre_clusters: Vec<Vec<u8>> = vec![Vec::new(); self.index.clusters.len()];
                for cid in cached_only {
                    if let Some(buf) = self.lru_map.get(&cid) {
                        pre_clusters[cid] = buf.clone();
                    }
                }
                for sl in decoded_slots {
                    let (cid, raw) = sl.into_inner().unwrap().unwrap().map_err(|e| e.to_string())?;
                    self.clusters_decoded += 1;
                    if self.max_cached_clusters > 0 && !self.lru_map.contains_key(&cid) {
                        while self.lru_order.len() >= self.max_cached_clusters {
                            if let Some(old) = self.lru_order.pop_front() {
                                self.lru_map.remove(&old);
                            } else {
                                break;
                            }
                        }
                        self.lru_order.push_back(cid);
                        self.lru_map.insert(cid, raw.clone());
                    }
                    pre_clusters[cid] = raw;
                }
                let bytes = eval_formula_par(
                    &self.index,
                    &self.index.files[file_idx].formula,
                    &pre_clusters,
                    workers.min(16),
                    0,
                    &mut self.lz_pred,
                )
                .map_err(|e| e.to_string())?;
                return Ok((bytes, original_size, expected_sha, path));
            }
        }
        let mut src = StreamClusterSource {
            index: &self.index,
            file: &mut self.file,
            aead_key: &self.aead_key,
            parity_offset_and_len: self.parity_offset_and_len,
            lru_order: &mut self.lru_order,
            lru_map: &mut self.lru_map,
            max_cached_clusters: self.max_cached_clusters,
            disk_bytes_read: &mut self.disk_bytes_read,
            clusters_decoded: &mut self.clusters_decoded,
            clusters_healed: &mut self.clusters_healed,
        };
        let bytes = eval_formula_with_scratch(
            &self.index,
            &self.index.files[file_idx].formula,
            &mut src,
            &mut self.lz_pred,
        )
        .map_err(|e| e.to_string())?;
        Ok((bytes, original_size, expected_sha, path))
    }

    pub fn extract_file_by_index(&mut self, file_idx: usize) -> Result<Vec<u8>, String> {
        if let Some(ef) = self.index.ext_meta.as_ref().and_then(|m| m.find_file(file_idx)) {
            if let Some(tgt) = ef.hardlink_target_idx {
                if (tgt as usize) >= file_idx {
                    return Err("invalid hardlink target index".to_string());
                }
                let data = self.extract_file_by_index(tgt as usize)?;
                let entry = &self.index.files[file_idx];
                if data.len() as u64 != entry.original_size || sha256(&data) != entry.sha256 {
                    return Err(format!("SHA-256 verification failed on hardlink {}", entry.path));
                }
                return Ok(data);
            }
            if let Some((logical_size, ref exts)) = ef.sparse {
                let exts_owned = exts.clone();
                let (packed, original_size, expected_sha, path) = self.eval_entry(file_idx)?;
                if logical_size != original_size {
                    return Err(format!("sparse logical size mismatch on {path}"));
                }
                let bytes = mac_meta::expand_sparse_bytes(logical_size, &exts_owned, &packed)?;
                if bytes.len() as u64 != original_size || sha256(&bytes) != expected_sha {
                    return Err(format!("SHA-256 verification failed on {path}"));
                }
                return Ok(bytes);
            }
        }
        let (bytes, original_size, expected_sha, path) = self.eval_entry(file_idx)?;
        if bytes.len() as u64 != original_size || sha256(&bytes) != expected_sha {
            return Err(format!("SHA-256 verification failed on {path}"));
        }
        Ok(bytes)
    }

    /// Extract file `idx` to `writer`, verifying SHA-256 incrementally.
    ///
    /// Returns `(bytes_written, sha256_digest)`.
    ///
    /// For `DirectChunks` files the payload is streamed chunk-by-chunk:
    /// only one cluster slice is live at a time (plus the bounded cluster
    /// LRU), the hasher is fed as bytes are written, and the whole file is
    /// never materialized. Because verification can only complete at EOF,
    /// on error the writer may already hold unverified bytes — callers
    /// must discard the output on `Err`.
    ///
    /// All other formulas inherently reconstruct through
    /// `eval_formula_with_scratch`, which returns a whole buffer; those
    /// are verified in memory *before* anything is written, then written
    /// out (still via a single incremental hasher pass over the buffer).
    pub fn extract_file_to_writer_by_index<W: Write>(
        &mut self,
        file_idx: usize,
        writer: &mut W,
    ) -> Result<(u64, [u8; 32]), String> {
        let (original_size, expected_sha, path) = {
            let entry = self
                .index
                .files
                .get(file_idx)
                .ok_or_else(|| "file index out of bounds".to_string())?;
            (entry.original_size, entry.sha256, entry.path.clone())
        };
        let is_direct = matches!(
            self.index.files[file_idx].formula,
            FileFormula::DirectChunks(_)
        );

        if is_direct {
            let chunk_ids: &[u32] = match &self.index.files[file_idx].formula {
                FileFormula::DirectChunks(ids) => ids.as_slice(),
                _ => unreachable!("is_direct checked above"),
            };
            let mut hasher = Sha256::new();
            let mut written: u64 = 0;
            let mut src = StreamClusterSource {
                index: &self.index,
                file: &mut self.file,
                aead_key: &self.aead_key,
                parity_offset_and_len: self.parity_offset_and_len,
                lru_order: &mut self.lru_order,
                lru_map: &mut self.lru_map,
                max_cached_clusters: self.max_cached_clusters,
                disk_bytes_read: &mut self.disk_bytes_read,
                clusters_decoded: &mut self.clusters_decoded,
                clusters_healed: &mut self.clusters_healed,
            };
            for &chunk_id in chunk_ids {
                let ch = *src
                    .index
                    .chunks
                    .get(chunk_id as usize)
                    .ok_or_else(|| "chunk_id out of bounds".to_string())?;
                // Slice is scoped so the mutable cluster-source borrow is
                // released before the next chunk fetch.
                let s = ch.offset_in_cluster as usize;
                let e = s + ch.len as usize;
                let slice_len = {
                    let cl = src
                        .get_cluster(ch.cluster_id as usize)
                        .map_err(|e| e.to_string())?;
                    if e > cl.len() {
                        return Err("chunk slice exceeds cluster".into());
                    }
                    let slice = &cl[s..e];
                    writer.write_all(slice).map_err(|e| e.to_string())?;
                    hasher.update(slice);
                    slice.len()
                };
                written += slice_len as u64;
            }
            let digest = hasher.finalize();
            if written != original_size || digest != expected_sha {
                return Err(format!("SHA-256 verification failed on {path}"));
            }
            return Ok((written, digest));
        }

        let (bytes, _, _, _) = self.eval_entry(file_idx)?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let digest = hasher.finalize();
        if bytes.len() as u64 != original_size || digest != expected_sha {
            return Err(format!("SHA-256 verification failed on {path}"));
        }
        writer.write_all(&bytes).map_err(|e| e.to_string())?;
        Ok((bytes.len() as u64, digest))
    }

    /// Path-based convenience wrapper over
    /// [`Self::extract_file_to_writer_by_index`]; resolves `path` with
    /// [`Self::file_index_by_path`] (first match on duplicates).
    pub fn extract_file_to_writer<W: Write>(
        &mut self,
        path: &str,
        writer: &mut W,
    ) -> Result<(u64, [u8; 32]), String> {
        let idx = self
            .file_index_by_path(path)
            .ok_or_else(|| format!("file not found: {path}"))?;
        self.extract_file_to_writer_by_index(idx, writer)
    }

    /// Alias for [`Self::extract_file_to_writer`] with an explicit name.
    pub fn extract_file_to_writer_by_path<W: Write>(
        &mut self,
        path: &str,
        writer: &mut W,
    ) -> Result<(u64, [u8; 32]), String> {
        self.extract_file_to_writer(path, writer)
    }

    pub fn read_raw_range(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        if offset.checked_add(len as u64).map_or(true, |e| e > self.archive_len) {
            return Err("range out of archive bounds".into());
        }
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; len];
        self.file.read_exact(&mut buf).map_err(|e| e.to_string())?;
        self.disk_bytes_read += len as u64;
        Ok(buf)
    }

}

/// Parity heal, factored over explicit field borrows so both
/// `StreamArchiveReader` and [`StreamClusterSource`] can share it.
/// Disk accounting: parity stripe prefix + every other cluster frame read.
#[allow(clippy::too_many_arguments)]
fn heal_cluster_from_disk(
    index: &ArchiveIndex,
    file: &mut File,
    parity_offset_and_len: Option<(u64, u32)>,
    disk_bytes_read: &mut u64,
    clusters_healed: &mut usize,
    broken_id: usize,
) -> Result<Vec<u8>, IsaError> {
    let (p_off, p_len) = parity_offset_and_len.ok_or(IsaError::ChecksumMismatch)?;
    let target_cd = index.clusters[broken_id];
    let target_len = target_cd.compressed_len as usize;
    if target_len > p_len as usize || (target_len as u64) > MAX_CLUSTER_COMP_BYTES {
        return Err(IsaError::ChecksumMismatch);
    }
    file.seek(SeekFrom::Start(p_off))
        .map_err(|_| IsaError::CorruptStream("parity seek failed"))?;
    let mut healed = vec![0u8; target_len];
    file.read_exact(&mut healed)
        .map_err(|_| IsaError::UnexpectedEof)?;
    *disk_bytes_read += target_len as u64;

    let n_cl = index.clusters.len();
    for cid in 0..n_cl {
        if cid == broken_id {
            continue;
        }
        let cd = index.clusters[cid];
        if (cd.compressed_len as u64) > MAX_CLUSTER_COMP_BYTES {
            return Err(IsaError::CorruptStream("cluster exceeds resource limits"));
        }
        file.seek(SeekFrom::Start(cd.file_offset))
            .map_err(|_| IsaError::CorruptStream("other cluster seek failed"))?;
        let mut other = vec![0u8; cd.compressed_len as usize];
        file.read_exact(&mut other)
            .map_err(|_| IsaError::UnexpectedEof)?;
        *disk_bytes_read += cd.compressed_len as u64;
        if crc32_ieee(&other) != cd.crc32 {
            return Err(IsaError::ChecksumMismatch);
        }
        let overlap = target_len.min(other.len());
        for i in 0..overlap {
            healed[i] ^= other[i];
        }
    }
    if crc32_ieee(&healed) != target_cd.crc32 {
        return Err(IsaError::ChecksumMismatch);
    }
    *clusters_healed += 1;
    Ok(healed)
}

/// Shared cluster fetch/decode/LRU logic over explicit field borrows.
/// Each cache miss reads exactly `compressed_len` bytes from disk.
fn decode_cluster_frame_no_pzx_mt(frame: &[u8], threads: usize) -> Result<Vec<u8>, IsaError> {
    if frame.starts_with(&prism_lzx::v7::MAGIC) {
        let res = if threads > 1 {
            prism_lzx::v7::decompress_mt(frame, MAX_CLUSTER_UNCOMP_BYTES as usize, threads)
        } else {
            prism_lzx::v7::decompress_limited(frame, MAX_CLUSTER_UNCOMP_BYTES as usize)
        };
        res.map_err(|_| IsaError::CorruptStream("corrupted PZS v7 cluster frame"))
    } else if frame.starts_with(&xforms::CMX_MAGIC) {
        xforms::decode_cmx(frame)
    } else {
        execute_cluster_frame(frame)
    }
}

/// Decode a v1 `DagRecipe`, a `PZS\x07` (`prism-lzx::v7`) frame, a `CMX1` frame, or a `PZX1` pre-transformed frame.
/// Nested `PZX1` envelopes are rejected.
pub fn decode_cluster_frame_any(frame: &[u8]) -> Result<Vec<u8>, IsaError> {
    decode_cluster_frame_any_mt(frame, 1)
}

/// Multi-threaded variant of [`decode_cluster_frame_any`] (uses `bwt_cm::decompress_mt` /
/// segmented `PZS\x07` worker threads when `threads > 1`).
pub fn decode_cluster_frame_any_mt(frame: &[u8], threads: usize) -> Result<Vec<u8>, IsaError> {
    if frame.starts_with(&xforms::PZX_MAGIC) {
        xforms::decode_pzx_with(frame, |inner| decode_cluster_frame_no_pzx_mt(inner, threads))
    } else {
        decode_cluster_frame_no_pzx_mt(frame, threads)
    }
}

#[allow(clippy::too_many_arguments)]
fn get_or_decode_cluster<'a>(
    index: &ArchiveIndex,
    file: &mut File,
    aead_key: &Option<[u8; 32]>,
    parity_offset_and_len: Option<(u64, u32)>,
    lru_order: &mut VecDeque<usize>,
    lru_map: &'a mut HashMap<usize, Vec<u8>>,
    max_cached_clusters: usize,
    disk_bytes_read: &mut u64,
    clusters_decoded: &mut usize,
    clusters_healed: &mut usize,
    cluster_id: usize,
) -> Result<&'a [u8], IsaError> {
    if !lru_map.contains_key(&cluster_id) {
        let cd = *index
            .clusters
            .get(cluster_id)
            .ok_or(IsaError::CorruptStream("cluster_id out of bounds"))?;
        if (cd.compressed_len as u64) > MAX_CLUSTER_COMP_BYTES
            || (cd.uncompressed_len as u64) > MAX_CLUSTER_UNCOMP_BYTES
        {
            return Err(IsaError::CorruptStream("cluster exceeds resource limits"));
        }
        file.seek(SeekFrom::Start(cd.file_offset))
            .map_err(|_| IsaError::CorruptStream("disk seek failed"))?;
        let mut disk_frame = vec![0u8; cd.compressed_len as usize];
        file.read_exact(&mut disk_frame)
            .map_err(|_| IsaError::UnexpectedEof)?;
        *disk_bytes_read += cd.compressed_len as u64;

        if crc32_ieee(&disk_frame) != cd.crc32 {
            disk_frame = heal_cluster_from_disk(
                index,
                file,
                parity_offset_and_len,
                disk_bytes_read,
                clusters_healed,
                cluster_id,
            )?;
        }

        let raw = if let Some(ref key) = aead_key {
            let plain = aead_open_frame(key, cluster_id as u32, b"PZM1-CLUSTER", &disk_frame)?;
            decode_cluster_frame_any_mt(&plain, 8)?
        } else {
            decode_cluster_frame_any_mt(&disk_frame, 8)?
        };
        if raw.len() != cd.uncompressed_len as usize {
            return Err(IsaError::CorruptStream("cluster length mismatch"));
        }
        *clusters_decoded += 1;

        if lru_order.len() >= max_cached_clusters {
            if let Some(evict) = lru_order.pop_front() {
                lru_map.remove(&evict);
            }
        }
        lru_order.push_back(cluster_id);
        lru_map.insert(cluster_id, raw);
    }
    Ok(lru_map.get(&cluster_id).unwrap())
}

/// Split-borrow cluster source: holds disjoint references to a
/// `StreamArchiveReader`'s fields so `eval_formula_with_scratch` can take
/// `&ArchiveIndex` and `&mut dyn ClusterSource` simultaneously — without
/// cloning the index and without a whole-`&mut self` borrow.
struct StreamClusterSource<'a> {
    index: &'a ArchiveIndex,
    file: &'a mut File,
    aead_key: &'a Option<[u8; 32]>,
    parity_offset_and_len: Option<(u64, u32)>,
    lru_order: &'a mut VecDeque<usize>,
    lru_map: &'a mut HashMap<usize, Vec<u8>>,
    max_cached_clusters: usize,
    disk_bytes_read: &'a mut u64,
    clusters_decoded: &'a mut usize,
    clusters_healed: &'a mut usize,
}

impl ClusterSource for StreamClusterSource<'_> {
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError> {
        get_or_decode_cluster(
            self.index,
            self.file,
            self.aead_key,
            self.parity_offset_and_len,
            self.lru_order,
            self.lru_map,
            self.max_cached_clusters,
            self.disk_bytes_read,
            self.clusters_decoded,
            self.clusters_healed,
            cluster_id,
        )
    }
}

impl ClusterSource for StreamArchiveReader {
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError> {
        get_or_decode_cluster(
            &self.index,
            &mut self.file,
            &self.aead_key,
            self.parity_offset_and_len,
            &mut self.lru_order,
            &mut self.lru_map,
            self.max_cached_clusters,
            &mut self.disk_bytes_read,
            &mut self.clusters_decoded,
            &mut self.clusters_healed,
            cluster_id,
        )
    }
}

impl FilePathLookup for StreamArchiveReader {
    fn file_index_by_path(&self, path: &str) -> Option<usize> {
        StreamArchiveReader::file_index_by_path(self, path)
    }
}

// ---------------------------------------------------------------------------
// Parallel Container Reconstruction Helper (Parallel Multi-Stream PDF Replay!)
// ---------------------------------------------------------------------------

struct PreloadedClusterSource<'a> {
    clusters: &'a [Vec<u8>],
}

impl<'a> ClusterSource for PreloadedClusterSource<'a> {
    #[inline]
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError> {
        self.clusters
            .get(cluster_id)
            .map(|v| v.as_slice())
            .ok_or(IsaError::CorruptStream("cluster_id out of bounds"))
    }
}

fn fetch_cluster_chunk<'a>(
    index: &ArchiveIndex,
    clusters: &'a [Vec<u8>],
    cid: u32,
) -> Result<&'a [u8], IsaError> {
    let ch = *index
        .chunks
        .get(cid as usize)
        .ok_or(IsaError::CorruptStream("chunk_id out of bounds"))?;
    let cl = clusters
        .get(ch.cluster_id as usize)
        .ok_or(IsaError::CorruptStream("cluster_id out of bounds"))?;
    let s = ch.offset_in_cluster as usize;
    let e = s
        .checked_add(ch.len as usize)
        .ok_or(IsaError::CorruptStream("chunk slice overflow"))?;
    if e > cl.len() {
        return Err(IsaError::CorruptStream("chunk slice overrun"));
    }
    Ok(&cl[s..e])
}

fn eval_formula_par(
    index: &ArchiveIndex,
    formula: &FileFormula,
    clusters: &[Vec<u8>],
    workers: usize,
    depth: usize,
    pred: &mut ReferenceLzPredictor,
) -> Result<Vec<u8>, IsaError> {
    if workers > 1 && depth < 16 {
        match formula {
            FileFormula::PeeledDeflateNested {
                inner_formula,
                recipe_chunk,
                original_len,
            } => {
                let canonical = eval_formula_par(index, inner_formula, clusters, workers, depth + 1, pred)?;
                let recipe = fetch_cluster_chunk(index, clusters, *recipe_chunk)?;
                return replay_deflate_decode_with_scratch(&canonical, recipe, *original_len as usize, pred);
            }
            FileFormula::Spliced {
                base,
                inserts,
                original_len,
            } => {
                let mut base_res: Result<Vec<u8>, IsaError> = Ok(Vec::new());
                let mut ins_res: Vec<Result<Vec<u8>, IsaError>> =
                    (0..inserts.len()).map(|_| Ok(Vec::new())).collect();
                let sub_w = (workers / (inserts.len() + 1)).max(1);
                let base_w = (workers.saturating_sub(inserts.len().min(workers / 2))).max(sub_w);
                thread::scope(|s| {
                    let bh = s.spawn(|| {
                        let mut lp = Box::new(ReferenceLzPredictor::new(0));
                        eval_formula_par(index, base, clusters, base_w, depth + 1, &mut lp)
                    });
                    for (ins, slot) in inserts.iter().zip(ins_res.iter_mut()) {
                        s.spawn(move || {
                            let mut lp = Box::new(ReferenceLzPredictor::new(0));
                            *slot = eval_formula_par(index, &ins.inner, clusters, sub_w, depth + 1, &mut lp);
                        });
                    }
                    base_res = bh.join().unwrap_or(Err(IsaError::CorruptStream("splice worker panicked")));
                });
                let base_bytes = base_res?;
                let mut out = Vec::with_capacity(*original_len as usize);
                let mut prev = 0usize;
                for (ins, data_r) in inserts.iter().zip(ins_res.into_iter()) {
                    let at = ins.at as usize;
                    if at < prev || at > base_bytes.len() {
                        return Err(IsaError::CorruptStream("Spliced offset out of bounds"));
                    }
                    let data = data_r?;
                    if data.len() != ins.expected_len as usize {
                        return Err(IsaError::CorruptStream("Spliced insert length mismatch"));
                    }
                    out.extend_from_slice(&base_bytes[prev..at]);
                    out.extend_from_slice(&data);
                    prev = at;
                }
                out.extend_from_slice(&base_bytes[prev..]);
                if out.len() != *original_len as usize {
                    return Err(IsaError::CorruptStream("Spliced total length mismatch"));
                }
                return Ok(out);
            }
            FileFormula::PeeledPdf {
                gap_blob_chunk,
                segments,
                suffix_offset,
                suffix_len,
                original_len,
            } if segments.len() >= 8 => {
                let gap_buf = fetch_cluster_chunk(index, clusters, *gap_blob_chunk)?;
                let mut replayed: Vec<Result<Vec<u8>, IsaError>> =
                    (0..segments.len()).map(|_| Ok(Vec::new())).collect();
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let w = workers.min(segments.len());
                let slots: Vec<std::sync::Mutex<Option<Result<Vec<u8>, IsaError>>>> =
                    (0..segments.len()).map(|_| std::sync::Mutex::new(None)).collect();
                thread::scope(|s| {
                    for _ in 0..w {
                        let next_ref = &next_idx;
                        let slots_ref = &slots;
                        s.spawn(move || {
                            let mut local_pred = Box::new(ReferenceLzPredictor::new(0));
                            loop {
                                let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= segments.len() {
                                    break;
                                }
                                let seg = &segments[i];
                                let res = (|| -> Result<Vec<u8>, IsaError> {
                                    let mut total = 0usize;
                                    for &id in &seg.canonical_chunks {
                                        total += fetch_cluster_chunk(index, clusters, id)?.len();
                                    }
                                    let mut canonical = Vec::with_capacity(total);
                                    for &id in &seg.canonical_chunks {
                                        canonical.extend_from_slice(fetch_cluster_chunk(index, clusters, id)?);
                                    }
                                    let recipe = fetch_cluster_chunk(index, clusters, seg.recipe_chunk)?;
                                    replay_deflate_decode_with_scratch(
                                        &canonical,
                                        recipe,
                                        seg.expected_compressed_len as usize,
                                        &mut local_pred,
                                    )
                                })();
                                *slots_ref[i].lock().unwrap() = Some(res);
                            }
                        });
                    }
                });
                for (i, sl) in slots.into_iter().enumerate() {
                    replayed[i] = sl.into_inner().unwrap().unwrap();
                }
                let mut out = Vec::with_capacity(*original_len as usize);
                for (seg, comp_res) in segments.iter().zip(replayed.into_iter()) {
                    let ps = seg.prefix_offset as usize;
                    let pe = ps.checked_add(seg.prefix_len as usize).ok_or(IsaError::CorruptStream("PDF gap slice overflow"))?;
                    if pe > gap_buf.len() {
                        return Err(IsaError::CorruptStream("PDF gap slice out of bounds"));
                    }
                    out.extend_from_slice(&gap_buf[ps..pe]);
                    out.extend_from_slice(&comp_res?);
                }
                let ss = *suffix_offset as usize;
                let se = ss.checked_add(*suffix_len as usize).ok_or(IsaError::CorruptStream("PDF suffix slice overflow"))?;
                if se > gap_buf.len() {
                    return Err(IsaError::CorruptStream("PDF suffix slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ss..se]);
                if out.len() != *original_len as usize {
                    return Err(IsaError::CorruptStream("PeeledPdf total length mismatch"));
                }
                return Ok(out);
            }
            FileFormula::PeeledPdfNested {
                gap_blob_chunk,
                segments,
                suffix_offset,
                suffix_len,
                original_len,
            } if !segments.is_empty() => {
                let gap_buf = fetch_cluster_chunk(index, clusters, *gap_blob_chunk)?;
                let w = workers.min(segments.len());
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let slots: Vec<std::sync::Mutex<Option<Result<Vec<u8>, IsaError>>>> =
                    (0..segments.len()).map(|_| std::sync::Mutex::new(None)).collect();
                let sub_w = if segments.len() == 1 { workers } else { 1 };
                thread::scope(|s| {
                    for _ in 0..w {
                        let next_ref = &next_idx;
                        let slots_ref = &slots;
                        s.spawn(move || {
                            let mut local_pred = Box::new(ReferenceLzPredictor::new(0));
                            loop {
                                let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= segments.len() {
                                    break;
                                }
                                let seg = &segments[i];
                                let res = (|| -> Result<Vec<u8>, IsaError> {
                                    let canonical = eval_formula_par(
                                        index,
                                        &seg.inner_formula,
                                        clusters,
                                        sub_w,
                                        depth + 1,
                                        &mut local_pred,
                                    )?;
                                    let recipe = fetch_cluster_chunk(index, clusters, seg.recipe_chunk)?;
                                    replay_deflate_decode_with_scratch(
                                        &canonical,
                                        recipe,
                                        seg.expected_compressed_len as usize,
                                        &mut local_pred,
                                    )
                                })();
                                *slots_ref[i].lock().unwrap() = Some(res);
                            }
                        });
                    }
                });
                let mut out = Vec::with_capacity(*original_len as usize);
                for (seg, sl) in segments.iter().zip(slots.into_iter()) {
                    let ps = seg.prefix_offset as usize;
                    let pe = ps.checked_add(seg.prefix_len as usize).ok_or(IsaError::CorruptStream("PDF gap slice overflow"))?;
                    if pe > gap_buf.len() {
                        return Err(IsaError::CorruptStream("PDF gap slice out of bounds"));
                    }
                    out.extend_from_slice(&gap_buf[ps..pe]);
                    out.extend_from_slice(&sl.into_inner().unwrap().unwrap()?);
                }
                let ss = *suffix_offset as usize;
                let se = ss.checked_add(*suffix_len as usize).ok_or(IsaError::CorruptStream("PDF suffix slice overflow"))?;
                if se > gap_buf.len() {
                    return Err(IsaError::CorruptStream("PDF suffix slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ss..se]);
                if out.len() != *original_len as usize {
                    return Err(IsaError::CorruptStream("PeeledPdfNested total length mismatch"));
                }
                return Ok(out);
            }
            FileFormula::PeeledZip {
                gap_blob_chunk,
                entries,
                suffix_offset,
                suffix_len,
                original_len,
            } if entries.len() >= 4 => {
                let gap_buf = fetch_cluster_chunk(index, clusters, *gap_blob_chunk)?;
                let w = workers.min(entries.len());
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let slots: Vec<std::sync::Mutex<Option<Result<Vec<u8>, IsaError>>>> =
                    (0..entries.len()).map(|_| std::sync::Mutex::new(None)).collect();
                thread::scope(|s| {
                    for _ in 0..w {
                        let next_ref = &next_idx;
                        let slots_ref = &slots;
                        s.spawn(move || {
                            let mut local_pred = Box::new(ReferenceLzPredictor::new(0));
                            loop {
                                let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= entries.len() {
                                    break;
                                }
                                let e = &entries[i];
                                let res = (|| -> Result<Vec<u8>, IsaError> {
                                    let inner = eval_formula_par(index, &e.inner_formula, clusters, 1, depth + 1, &mut local_pred)?;
                                    if e.is_deflated {
                                        let rcid = e.deflate_recipe_chunk.ok_or(IsaError::CorruptStream("ZIP missing recipe"))?;
                                        let recipe = fetch_cluster_chunk(index, clusters, rcid)?;
                                        replay_deflate_decode_with_scratch(&inner, recipe, e.expected_compressed_len as usize, &mut local_pred)
                                    } else {
                                        if inner.len() != e.expected_compressed_len as usize {
                                            return Err(IsaError::CorruptStream("ZIP stored len mismatch"));
                                        }
                                        Ok(inner)
                                    }
                                })();
                                *slots_ref[i].lock().unwrap() = Some(res);
                            }
                        });
                    }
                });
                let mut out = Vec::with_capacity(*original_len as usize);
                for (e, sl) in entries.iter().zip(slots.into_iter()) {
                    let ps = e.prefix_offset as usize;
                    let pe = ps.checked_add(e.prefix_len as usize).ok_or(IsaError::CorruptStream("ZIP gap slice overflow"))?;
                    if pe > gap_buf.len() {
                        return Err(IsaError::CorruptStream("ZIP gap slice out of bounds"));
                    }
                    out.extend_from_slice(&gap_buf[ps..pe]);
                    out.extend_from_slice(&sl.into_inner().unwrap().unwrap()?);
                }
                let ss = *suffix_offset as usize;
                let se = ss.checked_add(*suffix_len as usize).ok_or(IsaError::CorruptStream("ZIP suffix slice overflow"))?;
                if se > gap_buf.len() {
                    return Err(IsaError::CorruptStream("ZIP suffix slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ss..se]);
                if out.len() != *original_len as usize {
                    return Err(IsaError::CorruptStream("PeeledZip total length mismatch"));
                }
                return Ok(out);
            }
            _ => {}
        }
    }

    let mut src = PreloadedClusterSource { clusters };
    eval_formula_with_scratch(index, formula, &mut src, pred)
}

fn eval_file_parallel_aware(
    index: &ArchiveIndex,
    entry: &FileEntry,
    clusters: &[Vec<u8>],
    workers: usize,
    pred: &mut ReferenceLzPredictor,
) -> Result<Vec<u8>, IsaError> {
    eval_formula_par(index, &entry.formula, clusters, workers, 0, pred)
}

// ---------------------------------------------------------------------------
// Streaming Filesystem Directory Walk, Parallel Pack, Parallel Unpack & Verify
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectedKind {
    Regular,
    Symlink,
    EmptyDir,
}

#[derive(Debug, Clone)]
struct CollectedEntry {
    disk: PathBuf,
    rel: String,
    kind: CollectedKind,
}

fn rel_string(base: &Path, cur: &Path) -> String {
    if base == cur {
        cur.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string()
    } else {
        cur.strip_prefix(base)
            .unwrap_or(cur)
            .to_string_lossy()
            .replace('\\', "/")
    }
}

/// Filesystem walk that never follows symlinks. Represents: regular files, symlinks
/// (any target, incl. dangling/dir links — target read at pack time), and empty
/// directories (no directory entries; non-empty dirs are recreated as parents on
/// unpack). Special files (fifo/socket/device) are rejected with an error.
fn collect_paths_sorted(
    base: &Path,
    cur: &Path,
    out: &mut Vec<CollectedEntry>,
) -> std::io::Result<()> {
    let md = fs::symlink_metadata(cur)?;
    let ft = md.file_type();
    let rel = rel_string(base, cur);
    if ft.is_symlink() {
        out.push(CollectedEntry {
            disk: cur.to_path_buf(),
            rel,
            kind: CollectedKind::Symlink,
        });
        return Ok(());
    }
    if ft.is_file() {
        out.push(CollectedEntry {
            disk: cur.to_path_buf(),
            rel,
            kind: CollectedKind::Regular,
        });
        return Ok(());
    }
    if ft.is_dir() {
        let mut dir_entries: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(cur)? {
            dir_entries.push(entry?.path());
        }
        dir_entries.sort();
        if dir_entries.is_empty() {
            if cur != base {
                out.push(CollectedEntry {
                    disk: cur.to_path_buf(),
                    rel,
                    kind: CollectedKind::EmptyDir,
                });
            }
            return Ok(());
        }
        for p in dir_entries {
            collect_paths_sorted(base, &p, out)?;
        }
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("unsupported special file (FIFO/socket/device): {}", cur.display()),
    ))
}

fn symlink_target_bytes(disk: &Path) -> std::io::Result<Vec<u8>> {
    let target = fs::read_link(disk)?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Ok(target.as_os_str().as_bytes().to_vec())
    }
    #[cfg(not(unix))]
    {
        Ok(target.to_string_lossy().into_owned().into_bytes())
    }
}

pub fn pack_path(input: &Path, output_pzm: &Path, level: u8) -> Result<PackStats, String> {
    pack_path_full(
        input,
        output_pzm,
        &PackOptions {
            level,
            ..PackOptions::default()
        },
    )
}

pub fn pack_path_with_options(
    input: &Path,
    output_pzm: &Path,
    level: u8,
    verify_after: bool,
) -> Result<PackStats, String> {
    pack_path_full(
        input,
        output_pzm,
        &PackOptions {
            level,
            verify_after,
            ..PackOptions::default()
        },
    )
}

pub fn pack_path_full(
    input: &Path,
    output_pzm: &Path,
    opts: &PackOptions,
) -> Result<PackStats, String> {
    let cluster_target = if opts.level.clamp(1, 9) >= 6 {
        CLUSTER_TARGET_DEEP
    } else {
        CLUSTER_TARGET_FAST
    };
    pack_path_inner(input, output_pzm, opts, false, cluster_target)
}

/// Pack a file or directory using a named [`PackProfile`]. `opts` supplies
/// `passphrase`, `parity`, and `verify_after`; `opts.level` is overridden by
/// `profile.default_level()`.
pub fn pack_path_with_profile(
    input: &Path,
    output_pzm: &Path,
    profile: PackProfile,
    opts: &PackOptions,
) -> Result<PackStats, String> {
    if profile == PackProfile::Max {
        return pack_path_with_max_config(
            input,
            output_pzm,
            opts,
            &MaxPackConfig::default(),
            &MaxHooks::default(),
        );
    }
    let eff_opts = profile.to_pack_options(opts.verify_after, opts.passphrase.clone(), opts.parity);
    pack_path_inner(
        input,
        output_pzm,
        &eff_opts,
        !profile.allow_container_peel(),
        profile.cluster_target(),
    )
}

fn pack_path_inner(
    input: &Path,
    output_pzm: &Path,
    opts: &PackOptions,
    disable_peel: bool,
    cluster_target: usize,
) -> Result<PackStats, String> {
    let mut paths: Vec<CollectedEntry> = Vec::new();
    collect_paths_sorted(input, input, &mut paths).map_err(|e| e.to_string())?;
    let base_ext_col = mac_meta::ExtCollector::scan(input, false)?;
    let ext_fs = paths
        .iter()
        .any(|c| c.kind != CollectedKind::Regular)
        || base_ext_col.has_data()
        || !base_ext_col.xattr_map.is_empty();

    if let Some(parent) = output_pzm.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let pack_into = |out_path: &Path, force_raw: bool| -> Result<PackStats, String> {
        let mut ext_col = mac_meta::ExtCollector {
            xattr_map: base_ext_col.xattr_map.clone(),
            ext_dirs: base_ext_col.ext_dirs.clone(),
            seen_inodes: HashMap::new(),
            ext_files: Vec::new(),
        };
        let out_file = File::create(out_path).map_err(|e| e.to_string())?;
        let buf_writer = BufWriter::with_capacity(512 * 1024, out_file);
        let mut engine = StreamingPackEngine::new_with_options_and_target(
            buf_writer,
            opts,
            ext_fs,
            cluster_target,
        )
        .map_err(|e| e.to_string())?;
        let workers = engine.workers;
        let mut entries = Vec::with_capacity(paths.len());
        let mut raw_input_bytes: u64 = 0;

        // Process regular files in bounded `<= 24 MiB` batches so container peeling runs in
        // parallel across cores while keeping in-flight raw RAM bounded. Files over
        // STREAMING_INGEST_THRESHOLD (any extension) stream through a 2 MiB window as
        // DirectChunks and are never read whole — peel APIs need &[u8], so large containers
        // are stored unpeeled rather than breaking the bounded-RAM guarantee.
        let mut idx = 0usize;
        while idx < paths.len() {
            let item = paths[idx].clone();
            let meta0 = fs::symlink_metadata(&item.disk).map_err(|e| e.to_string())?;
            let (mode0, mtime0) = metadata_mode_mtime(&meta0);
            let (_, msec0, mnsec0) = mac_meta::metadata_mode_mtime_ns(&meta0);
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
                        path: item.rel.clone(),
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
                        path: item.rel.clone(),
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
                    path: item.rel.clone(),
                    original_size: meta0.len(),
                    mode: mode0,
                    mtime: mtime0,
                    sha256: canon_sha,
                    formula: FileFormula::DirectChunks(Vec::new()),
                });
                idx += 1;
                continue;
            }

            if mac_meta::is_likely_sparse(&meta0) {
                if let Some((exts, packed, logical_sha)) =
                    mac_meta::read_sparse_extents(&item.disk, meta0.len())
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
                        path: item.rel.clone(),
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
                    path: item.rel.clone(),
                    original_size: orig_sz,
                    mode: mode0,
                    mtime: mtime0,
                    sha256: digest,
                    formula,
                });
                idx += 1;
                continue;
            }

            // Bounded batch of small regular files, peeled in parallel.
            let mut batch_files: Vec<(String, String, Vec<u8>, u32, u64, i64, u32, fs::Metadata)> =
                Vec::new();
            let mut batch_bytes = 0usize;
            while idx < paths.len() {
                let it = &paths[idx];
                if it.kind != CollectedKind::Regular {
                    break;
                }
                let m = fs::symlink_metadata(&it.disk).map_err(|e| e.to_string())?;
                if (mac_meta::hardlink_key(&m).is_some() || mac_meta::is_likely_sparse(&m))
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
                let (_, md_sec, md_nsec) = mac_meta::metadata_mode_mtime_ns(&m);
                let ext = it
                    .disk
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let bytes = fs::read(&it.disk).map_err(|e| e.to_string())?;
                batch_bytes += bytes.len();
                let is_hl_cand = mac_meta::hardlink_key(&m).is_some();
                batch_files.push((it.rel.clone(), ext, bytes, md_mode, md_mtime, md_sec, md_nsec, m));
                idx += 1;
                if is_hl_cand {
                    break;
                }
            }

            let mut pre_results: Vec<PrePeeledKind> = Vec::with_capacity(batch_files.len());
            if batch_files.len() == 1 || workers == 1 {
                for (_, ext, bytes, _, _, _, _, _) in &batch_files {
                    let peeled = if force_raw {
                        PrePeeledKind::Raw
                    } else {
                        try_peel_top_level(bytes, ext)
                    };
                    pre_results.push(peeled);
                }
            } else {
                let mut slots: Vec<Option<PrePeeledKind>> =
                    (0..batch_files.len()).map(|_| None).collect();
                let chunk_sz = (batch_files.len() + workers - 1) / workers;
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
                                *out_slot = Some(if force_raw {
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
                let orig_sz = bytes.len() as u64;
                raw_input_bytes += orig_sz;
                let digest = sha256(&bytes);
                let formula = engine
                    .ingest_pre_peeled(&bytes, &ext, peeled, 0)
                    .map_err(|e| e.to_string())?;
                ext_col.register_inode(&md, cur_idx);
                ext_col.record_file(cur_idx, &rel_path, md_sec, md_nsec, false, None, None);
                entries.push(FileEntry {
                    path: rel_path,
                    original_size: orig_sz,
                    mode: md_mode,
                    mtime: md_mtime,
                    sha256: digest,
                    formula,
                });
            }
        }

        let (writer, stats) = engine
            .finish_with_ext(entries, raw_input_bytes, ext_col.into_table())
            .map_err(|e| e.to_string())?;
        writer
            .into_inner()
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;
        Ok(stats)
    };

    let tmp_path = sibling_temp_path(output_pzm, "tmp");
    let mut tmp_guard = TempFileGuard(Some(tmp_path.clone()));
    let mut stats = pack_into(&tmp_path, disable_peel)?;

    // Archive-level Never-Bloat safety net (see `pack_files_to_vec_with_options`):
    // per-file decisions already store losing containers Raw; rebuild all-Raw
    // (streamed to a sibling temp file) only if the archive still expanded past
    // total raw input, and keep the smaller result.
    let mut nb_guard = TempFileGuard(None);
    let mut active_tmp = tmp_path.clone();
    if !disable_peel
        && stats.containers_peeled > 0
        && stats.raw_input_bytes > 0
        && stats.archive_bytes > stats.raw_input_bytes
    {
        let nb_path = sibling_temp_path(output_pzm, "never-bloat.tmp");
        nb_guard.0 = Some(nb_path.clone());
        if let Ok(cand_stats) = pack_into(&nb_path, true) {
            if cand_stats.archive_bytes < stats.archive_bytes {
                active_tmp = nb_path;
                stats = cand_stats;
                drop(tmp_guard.0.take().map(fs::remove_file));
            } else {
                drop(nb_guard.0.take().map(fs::remove_file));
            }
        } else {
            drop(nb_guard.0.take().map(fs::remove_file));
        }
    }

    if opts.verify_after {
        verify_path_with_passphrase(&active_tmp, opts.passphrase.as_deref().map(|s| s.as_bytes()))?;
    }
    fs::rename(&active_tmp, output_pzm).map_err(|e| e.to_string())?;
    tmp_guard.0 = None;
    nb_guard.0 = None;
    Ok(stats)
}

static TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn sibling_temp_path(target: &Path, tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut os = target.as_os_str().to_os_string();
    os.push(format!(".{}.{}.{}", tag, std::process::id(), seq));
    PathBuf::from(os)
}

struct TempFileGuard(Option<PathBuf>);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

struct StagingGuard {
    staging_dir: Option<PathBuf>,
    created_dirs: Vec<PathBuf>,
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.staging_dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
        for dir in self.created_dirs.drain(..).rev() {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn create_dir_all_tracked(path: &Path, created: &mut Vec<PathBuf>) -> Result<(), String> {
    if path.as_os_str().is_empty() || path.exists() {
        return Ok(());
    }
    let mut missing = Vec::new();
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.as_os_str().is_empty() || p.exists() {
            break;
        }
        missing.push(p.to_path_buf());
        cur = p.parent();
    }
    for dir in missing.into_iter().rev() {
        match fs::create_dir(&dir) {
            Ok(()) => created.push(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(())
}

fn ensure_real_dir_tracked(
    root: &Path,
    rel_dir: &Path,
    created: &mut Vec<PathBuf>,
) -> Result<PathBuf, String> {
    let mut cur = root.to_path_buf();
    for comp in rel_dir.components() {
        let std::path::Component::Normal(os) = comp else {
            return Err(format!("unsafe directory component in {:?}", rel_dir));
        };
        cur.push(os);
        match fs::symlink_metadata(&cur) {
            Ok(md) => {
                if md.file_type().is_symlink() {
                    return Err(format!(
                        "refusing to traverse symlink in destination path: {}",
                        cur.display()
                    ));
                }
                if !md.is_dir() {
                    return Err(format!(
                        "destination path component is not a directory: {}",
                        cur.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&cur).map_err(|e| e.to_string())?;
                created.push(cur.clone());
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(cur)
}

fn preflight_parent_dirs(output_dir: &Path, rel: &Path) -> Result<(), String> {
    let Some(parent) = rel.parent() else {
        return Ok(());
    };
    if parent.as_os_str().is_empty() {
        return Ok(());
    }
    let mut cur = output_dir.to_path_buf();
    for comp in parent.components() {
        let std::path::Component::Normal(os) = comp else {
            return Err(format!("unsafe directory component in {:?}", rel));
        };
        cur.push(os);
        match fs::symlink_metadata(&cur) {
            Ok(md) => {
                if md.file_type().is_symlink() {
                    return Err(format!(
                        "refusing to traverse symlink in destination path: {}",
                        cur.display()
                    ));
                }
                if !md.is_dir() {
                    return Err(format!(
                        "destination path component is not a directory: {}",
                        cur.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(())
}

pub fn unpack_path(input_pzm: &Path, output_dir: &Path) -> Result<usize, String> {
    unpack_path_with_passphrase(input_pzm, output_dir, None)
}

/// Fast Multi-Core Parallel Extraction (uses parallel cluster decode + parallel multi-stream PDF replay
/// on archives `<= 64 MiB` uncompressed cluster working set, and bounded `<= 32 MiB` LRU streaming on huge multi-GB archives!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    Regular,
    Symlink,
    Dir,
}

fn classify_entry(path: &str, mode: u32) -> EntryKind {
    if entry_is_symlink_mode(mode) {
        EntryKind::Symlink
    } else if entry_is_dir_mode(mode) || path.ends_with('/') {
        EntryKind::Dir
    } else {
        EntryKind::Regular
    }
}

/// Validate + normalize an archive entry path to a relative path under the destination.
/// Rejects absolute paths, `..` traversal, empty paths. Trailing `/` (legacy dir spelling)
/// is stripped. This check runs for every entry before anything is written.
fn validated_rel_path(entry_path: &str) -> Result<PathBuf, String> {
    if entry_path.is_empty() || entry_path.contains('\0') {
        return Err(format!("rejected empty/invalid archive path: {:?}", entry_path));
    }
    let trimmed = entry_path.trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(format!("rejected empty archive path: {:?}", entry_path));
    }
    let rel = Path::new(trimmed);
    if rel.is_absolute() {
        return Err(format!("rejected absolute archive path: {}", entry_path));
    }
    let mut clean = PathBuf::new();
    for comp in rel.components() {
        match comp {
            std::path::Component::Normal(os) => clean.push(os),
            std::path::Component::CurDir => {}
            other => {
                return Err(format!(
                    "rejected unsafe archive path {:?} (component {:?})",
                    entry_path, other
                ))
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("rejected empty archive path: {}", entry_path));
    }
    Ok(clean)
}

/// Create `rel_dir` under `output_dir` component by component, refusing to traverse any
/// pre-existing symlink (or non-directory) — the classic unpack symlink-slip vector.
fn ensure_real_dir(output_dir: &Path, rel_dir: &Path) -> Result<PathBuf, String> {
    let mut cur = output_dir.to_path_buf();
    for comp in rel_dir.components() {
        let std::path::Component::Normal(os) = comp else {
            return Err(format!("unsafe directory component in {:?}", rel_dir));
        };
        cur.push(os);
        match fs::symlink_metadata(&cur) {
            Ok(md) => {
                if md.file_type().is_symlink() {
                    return Err(format!(
                        "refusing to traverse symlink in destination path: {}",
                        cur.display()
                    ));
                }
                if !md.is_dir() {
                    return Err(format!(
                        "destination path component is not a directory: {}",
                        cur.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&cur).map_err(|e| e.to_string())?;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(cur)
}

fn ensure_parent_dir(output_dir: &Path, rel: &Path) -> Result<(), String> {
    if let Some(parent) = rel.parent() {
        if !parent.as_os_str().is_empty() {
            ensure_real_dir(output_dir, parent)?;
        }
    }
    Ok(())
}

/// Before writing a regular file: when `overwrite == false`, refuse to clobber
/// any pre-existing file or symlink. When `overwrite == true`, an existing
/// symlink at the destination is unlinked (never followed); an existing directory
/// is always an error.
fn prepare_file_dest(dest: &Path, overwrite: bool) -> Result<(), String> {
    match fs::symlink_metadata(dest) {
        Ok(md) => {
            if md.is_dir() && !md.file_type().is_symlink() {
                return Err(format!("destination is a directory: {}", dest.display()));
            }
            if !overwrite {
                return Err(format!(
                    "refusing to overwrite existing destination (pass --overwrite): {}",
                    dest.display()
                ));
            }
            if md.file_type().is_symlink() {
                fs::remove_file(dest).map_err(|e| e.to_string())?;
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    Ok(())
}

/// Best-effort metadata restore. `mtime == 0` is legacy/unknown and is left alone;
/// permission bits `0` likewise. On Unix, mode `& 0o7777` is applied. Failures are
/// ignored by design (read-only media, filesystems without times) — content and
/// SHA-256 verification are never affected.
/// Write `bytes` and apply `mtime` + Unix permissions on the **same open file descriptor**
/// before closing (eliminates macOS's ~1.38s XProtect/EDR stall when re-opening a closed `.js`
/// file with `O_RDWR` just to call `set_times`).
fn write_file_with_metadata_ns(
    path: &Path,
    bytes: &[u8],
    mode: u32,
    mtime_sec: i64,
    mtime_nsec: u32,
) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    mac_meta::stamp_open_file(&f, mode, mtime_sec, mtime_nsec);
    Ok(())
}

fn write_ext_file_single_fd(
    dest: &Path,
    bytes: &[u8],
    mode: u32,
    mtime: u64,
    ef: Option<&prism_vm::archive_reader::ExtFileMeta>,
) -> Result<(), String> {
    let (msec, mnsec) = ef
        .and_then(|e| e.mtime_ns)
        .unwrap_or((mtime as i64, 0));
    let xattrs = ef.map(|e| e.xattrs.as_slice()).unwrap_or(&[]);
    if let Some((logical_size, ref exts)) = ef.and_then(|e| e.sparse.as_ref()) {
        mac_meta::write_sparse_file_with_metadata(
            dest,
            *logical_size,
            exts,
            bytes,
            mode,
            msec,
            mnsec,
            xattrs,
        )?;
    } else if xattrs.is_empty() {
        write_file_with_metadata_ns(dest, bytes, mode, msec, mnsec).map_err(|e| e.to_string())?;
    } else {
        let mut f = File::create(dest).map_err(|e| e.to_string())?;
        f.write_all(bytes).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
        mac_meta::write_xattrs(dest, xattrs, false)?;
        // Stamp after writing ResourceFork/xattrs on the same open fd so mtime_ns stays exact.
        mac_meta::stamp_open_file(&f, mode, msec, mnsec);
    }
    Ok(())
}

fn restore_ext_dirs(
    output_dir: &Path,
    ext_dirs: &[prism_vm::archive_reader::ExtDirMeta],
) -> Result<(), String> {
    'dirs: for ed in ext_dirs {
        let rel = validated_rel_path(&ed.path)?;
        // Never follow leaf or ancestor symlinks when applying directory metadata.
        let mut dir_path = output_dir.to_path_buf();
        for comp in rel.components() {
            dir_path.push(comp);
            if !fs::symlink_metadata(&dir_path).is_ok_and(|m| m.file_type().is_dir()) {
                continue 'dirs;
            }
        }
        // Write xattrs BEFORE applying read-only mode (e.g. 0555) so APFS allows setting them.
        if !ed.xattrs.is_empty() {
            mac_meta::write_xattrs(&dir_path, &ed.xattrs, false)?;
        }
        if let Ok(f) = File::open(&dir_path) {
            mac_meta::stamp_open_file(&f, ed.mode, ed.mtime_sec, ed.mtime_nsec);
        } else {
            let perms = ed.mode & 0o7777;
            if perms != 0 {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&dir_path, fs::Permissions::from_mode(perms));
                }
            }
        }
    }
    Ok(())
}

fn create_symlink_dest(
    output_dir: &Path,
    rel: &Path,
    target: &[u8],
    overwrite: bool,
) -> Result<(), String> {
    ensure_parent_dir(output_dir, rel)?;
    let dest = output_dir.join(rel);
    match fs::symlink_metadata(&dest) {
        Ok(md) => {
            if !overwrite {
                return Err(format!(
                    "refusing to overwrite existing destination (pass --overwrite): {}",
                    dest.display()
                ));
            }
            if md.is_dir() && !md.file_type().is_symlink() {
                // Empty dir only; a dir populated by a slipped-in file errors here.
                fs::remove_dir(&dest).map_err(|e| e.to_string())?;
            } else {
                fs::remove_file(&dest).map_err(|e| e.to_string())?;
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    if target.is_empty() {
        return Err(format!("empty symlink target for {}", rel.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        std::os::unix::fs::symlink(std::ffi::OsStr::from_bytes(target), &dest)
            .map_err(|e| e.to_string())
    }
    #[cfg(not(unix))]
    {
        // No symlink support: degrade to a regular file holding the target text.
        fs::write(&dest, target).map_err(|e| e.to_string())
    }
}

pub fn unpack_path_with_passphrase(
    input_pzm: &Path,
    output_dir: &Path,
    passphrase: Option<&[u8]>,
) -> Result<usize, String> {
    unpack_path_with_options(input_pzm, output_dir, passphrase, UnpackOptions::default())
        .map(|r| r.files_unpacked)
}

/// Hardened unpack returning file count plus case-insensitive and Unicode
/// path-collision fidelity diagnostics.
pub fn unpack_path_with_options(
    input_pzm: &Path,
    output_dir: &Path,
    passphrase: Option<&[u8]>,
    opts: UnpackOptions,
) -> Result<UnpackReport, String> {
    let mut limits = ResourceLimits::default();
    if opts.allow_high_expansion {
        limits.max_expansion_ratio = 0;
    }
    let mut reader = StreamArchiveReader::open_with_passphrase_and_limits(input_pzm, passphrase, limits)?;
    let total_cluster_raw: u64 = reader
        .index
        .clusters
        .iter()
        .map(|c| c.uncompressed_len as u64)
        .sum();
    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .max(1);

    // Validate every entry path, duplicate/case/Unicode collision rule, and destination
    // constraint BEFORE creating any directory or touching any file in `output_dir`.
    let file_count = reader.index.files.len();
    let mut clean_rels: Vec<PathBuf> = Vec::with_capacity(file_count);
    let mut norm_paths: Vec<String> = Vec::with_capacity(file_count);
    let mut kinds: Vec<EntryKind> = Vec::with_capacity(file_count);
    let mut dir_metas: Vec<(PathBuf, u32, i64, u32, usize)> = Vec::new();
    for (f_idx, entry) in reader.index.files.iter().enumerate() {
        let rel = validated_rel_path(&entry.path)?;
        let kind = classify_entry(&entry.path, entry.mode);
        if kind == EntryKind::Dir {
            let (ms, mn) = reader
                .index
                .ext_meta
                .as_ref()
                .and_then(|m| m.find_file(f_idx))
                .and_then(|e| e.mtime_ns)
                .unwrap_or((entry.mtime as i64, 0));
            dir_metas.push((rel.clone(), entry.mode, ms, mn, f_idx));
        }
        norm_paths.push(rel.to_string_lossy().replace('\\', "/"));
        clean_rels.push(rel);
        kinds.push(kind);
    }
    let exact_dups = find_exact_duplicate_paths(&norm_paths);
    let (case_collisions, unicode_collisions) = detect_path_collisions(&norm_paths);
    let has_collisions =
        !exact_dups.is_empty() || !case_collisions.is_empty() || !unicode_collisions.is_empty();
    if has_collisions && !opts.allow_collisions {
        let mut details = Vec::new();
        if !exact_dups.is_empty() {
            details.push(format!("{} duplicate path(s) (e.g. {:?})", exact_dups.len(), exact_dups[0]));
        }
        if !case_collisions.is_empty() {
            details.push(format!(
                "{} case collision(s) (e.g. {:?} <-> {:?})",
                case_collisions.len(),
                case_collisions[0].0,
                case_collisions[0].1
            ));
        }
        if !unicode_collisions.is_empty() {
            details.push(format!(
                "{} Unicode collision(s) (e.g. {:?} <-> {:?})",
                unicode_collisions.len(),
                unicode_collisions[0].0,
                unicode_collisions[0].1
            ));
        }
        return Err(format!(
            "refusing to unpack colliding archive member paths: {} (pass --allow-collisions to override)",
            details.join(", ")
        ));
    }

    let out_existed = match fs::metadata(output_dir) {
        Ok(md) => {
            if !md.is_dir() {
                return Err(format!("destination is not a directory: {}", output_dir.display()));
            }
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(e.to_string()),
    };
    if out_existed {
        for (idx, rel) in clean_rels.iter().enumerate() {
            let dest = output_dir.join(rel);
            match kinds[idx] {
                EntryKind::Dir => {
                    preflight_parent_dirs(output_dir, rel)?;
                    if let Ok(md) = fs::symlink_metadata(&dest) {
                        if md.file_type().is_symlink() {
                            return Err(format!(
                                "refusing to traverse symlink in destination path: {}",
                                dest.display()
                            ));
                        }
                        if !md.is_dir() {
                            return Err(format!(
                                "destination path component is not a directory: {}",
                                dest.display()
                            ));
                        }
                    }
                }
                EntryKind::Regular => {
                    preflight_parent_dirs(output_dir, rel)?;
                    match fs::symlink_metadata(&dest) {
                        Ok(md) => {
                            if md.is_dir() && !md.file_type().is_symlink() {
                                return Err(format!("destination is a directory: {}", dest.display()));
                            }
                            if !opts.overwrite {
                                return Err(format!(
                                    "refusing to overwrite existing destination (pass --overwrite): {}",
                                    dest.display()
                                ));
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e.to_string()),
                    }
                }
                EntryKind::Symlink => {
                    preflight_parent_dirs(output_dir, rel)?;
                    if !opts.overwrite && fs::symlink_metadata(&dest).is_ok() {
                        return Err(format!(
                            "refusing to overwrite existing destination (pass --overwrite): {}",
                            dest.display()
                        ));
                    }
                }
            }
        }
    }

    // Extract & SHA-256 verify 100% of entries into a private staging directory BEFORE
    // touching `output_dir`. Any CRC/SHA/decode error drops `guard`, removing all staged
    // data and newly created ancestor directories while leaving `output_dir` untouched.
    let mut guard = StagingGuard {
        staging_dir: None,
        created_dirs: Vec::new(),
    };
    let seq = TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let staging_dir = if out_existed {
        output_dir.join(format!(".prism-unpack-tmp.{}.{}", std::process::id(), seq))
    } else {
        let parent = match output_dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        create_dir_all_tracked(parent, &mut guard.created_dirs)?;
        let fname = output_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        parent.join(format!(".{}.prism-tmp.{}.{}", fname, std::process::id(), seq))
    };
    fs::create_dir(&staging_dir).map_err(|e| e.to_string())?;
    guard.staging_dir = Some(staging_dir.clone());

    let mut staged_dirs_created: Vec<PathBuf> = Vec::new();
    for (idx, rel) in clean_rels.iter().enumerate() {
        match kinds[idx] {
            EntryKind::Dir => {
                ensure_real_dir_tracked(&staging_dir, rel, &mut staged_dirs_created)?;
            }
            EntryKind::Regular => {
                if let Some(parent) = rel.parent() {
                    if !parent.as_os_str().is_empty() {
                        ensure_real_dir_tracked(&staging_dir, parent, &mut staged_dirs_created)?;
                    }
                }
            }
            EntryKind::Symlink => {}
        }
    }

    let mut deferred_links: Vec<(PathBuf, Vec<u8>, Option<(i64, u32)>, Vec<prism_vm::archive_reader::ExtXattr>)> =
        Vec::new();
    let mut deferred_hardlinks: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut staged_files: Vec<PathBuf> = Vec::new();
    let ext_meta_owned = reader.index.ext_meta.clone();

    if total_cluster_raw <= 384 * 1024 * 1024 && reader.archive_len <= 256 * 1024 * 1024 && !has_collisions {
        // Fast multi-core work-stealing cluster decode (`<= 384 MiB` raw, well under `1 GiB` RSS)
        // + multi-core `bwt_cm::decompress_mt` + recursive parallel file/PDF/ZIP replay!
        let archive_bytes = fs::read(input_pzm).map_err(|e| e.to_string())?;
        let mem_reader = MemoryArchiveReader::open_with_passphrase(&archive_bytes, passphrase)
            .map_err(|e| e.to_string())?;
        let n_cl = mem_reader.index.clusters.len();
        let mut order: Vec<usize> = (0..n_cl).collect();
        order.sort_by_key(|&cid| std::cmp::Reverse(mem_reader.index.clusters[cid].uncompressed_len));
        let slots: Vec<std::sync::Mutex<Option<Result<Vec<u8>, IsaError>>>> =
            (0..n_cl).map(|_| std::sync::Mutex::new(None)).collect();

        if n_cl <= 1 || workers == 1 {
            let bwt_t = if workers > 1 { workers.min(8) } else { 1 };
            for cid in order {
                let res = mem_reader.decode_cluster_with(cid, |f| decode_cluster_frame_any_mt(f, bwt_t));
                *slots[cid].lock().unwrap() = Some(res);
            }
        } else {
            let next_pos = std::sync::atomic::AtomicUsize::new(0);
            let n_workers = workers.min(n_cl);
            thread::scope(|s| {
                for _ in 0..n_workers {
                    let mr = &mem_reader;
                    let ord_ref = &order;
                    let next_ref = &next_pos;
                    let slots_ref = &slots;
                    s.spawn(move || loop {
                        let p = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if p >= n_cl {
                            break;
                        }
                        let cid = ord_ref[p];
                        let ulen = mr.index.clusters[cid].uncompressed_len;
                        let bwt_t = if n_cl <= 2 || ulen >= 16 * 1024 * 1024 {
                            workers.min(8)
                        } else if ulen >= 4 * 1024 * 1024 {
                            4
                        } else if n_cl < workers && ulen >= 512 * 1024 {
                            2
                        } else {
                            1
                        };
                        let res = mr.decode_cluster_with(cid, |f| decode_cluster_frame_any_mt(f, bwt_t));
                        *slots_ref[cid].lock().unwrap() = Some(res);
                    });
                }
            });
        }

        let mut clusters = Vec::with_capacity(n_cl);
        for sl in slots {
            clusters.push(sl.into_inner().unwrap().unwrap().map_err(|e| e.to_string())?);
        }

        let files = &mem_reader.index.files;
        let mut scratch_pred = Box::new(ReferenceLzPredictor::new(0));
        let mut reg_order: Vec<(bool, u64, usize)> = Vec::new();
        let mut n_heavy = 0usize;

        for (f_idx, entry) in files.iter().enumerate() {
            if kinds[f_idx] != EntryKind::Regular {
                continue;
            }
            if let Some(tgt) = mem_reader
                .index
                .ext_meta
                .as_ref()
                .and_then(|m| m.find_file(f_idx))
                .and_then(|e| e.hardlink_target_idx)
            {
                let ti = tgt as usize;
                if ti >= f_idx || kinds[ti] != EntryKind::Regular {
                    return Err(format!("invalid hardlink target for {}", entry.path));
                }
                deferred_hardlinks.push((clean_rels[f_idx].clone(), clean_rels[ti].clone()));
                continue;
            }
            let is_heavy = matches!(
                entry.formula,
                FileFormula::PeeledPdf { ref segments, .. } if segments.len() >= 8
            ) || matches!(
                entry.formula,
                FileFormula::PeeledPdfNested { .. }
                    | FileFormula::Spliced { .. }
                    | FileFormula::PeeledDeflateNested { .. }
            ) || matches!(
                entry.formula,
                FileFormula::PeeledZip { ref entries, .. } if entries.len() >= 4
            );
            if is_heavy {
                n_heavy += 1;
            }
            reg_order.push((is_heavy, entry.original_size, f_idx));
        }

        // Largest heavy files start first; idle threads steal remaining heavy & normal files.
        reg_order.sort_by_key(|&(is_heavy, sz, _)| (std::cmp::Reverse(is_heavy), std::cmp::Reverse(sz)));

        if !reg_order.is_empty() {
            let n_files = reg_order.len();
            let n_fw = workers.min(n_files);
            let next_pos = std::sync::atomic::AtomicUsize::new(0);
            let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            let order_ref = &reg_order;
            let idx_ref = &mem_reader.index;
            let cl_ref = &clusters;
            let clean_ref = &clean_rels;
            let stage_ref = &staging_dir;
            let err_ref = &first_err;
            thread::scope(|s| {
                for _ in 0..n_fw {
                    let next_ref = &next_pos;
                    s.spawn(move || {
                        let mut local_pred = Box::new(ReferenceLzPredictor::new(0));
                        loop {
                            let p = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if p >= n_files || err_ref.lock().unwrap().is_some() {
                                break;
                            }
                            let (is_heavy, _, f_idx) = order_ref[p];
                            let entry = &idx_ref.files[f_idx];
                            let sub_w = if is_heavy && n_heavy == 1 {
                                workers
                            } else if is_heavy && n_heavy * 2 <= workers {
                                (workers / n_heavy).clamp(2, 4)
                            } else {
                                1
                            };
                            let res = (|| -> Result<(), String> {
                                let bytes = eval_file_parallel_aware(
                                    idx_ref,
                                    entry,
                                    cl_ref,
                                    sub_w,
                                    &mut local_pred,
                                )
                                .map_err(|e| e.to_string())?;
                                let ef = idx_ref.ext_meta.as_ref().and_then(|m| m.find_file(f_idx));
                                if let Some((logical_size, ref exts)) =
                                    ef.and_then(|e| e.sparse.as_ref())
                                {
                                    if *logical_size != entry.original_size {
                                        return Err(format!(
                                            "sparse logical size mismatch on {}",
                                            entry.path
                                        ));
                                    }
                                    mac_meta::verify_sparse_sha256(
                                        *logical_size,
                                        exts,
                                        &bytes,
                                        &entry.sha256,
                                    )?;
                                } else if bytes.len() as u64 != entry.original_size
                                    || sha256(&bytes) != entry.sha256
                                {
                                    return Err(format!(
                                        "SHA-256 verification failed on {}",
                                        entry.path
                                    ));
                                }
                                let dest = stage_ref.join(&clean_ref[f_idx]);
                                write_ext_file_single_fd(&dest, &bytes, entry.mode, entry.mtime, ef)
                            })();
                            if let Err(e) = res {
                                let mut slot = err_ref.lock().unwrap();
                                if slot.is_none() {
                                    *slot = Some(e);
                                }
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            for &(_, _, f_idx) in &reg_order {
                staged_files.push(clean_rels[f_idx].clone());
            }
        }

        for (f_idx, entry) in files.iter().enumerate() {
            if kinds[f_idx] != EntryKind::Symlink {
                continue;
            }
            let bytes = eval_file_parallel_aware(
                &mem_reader.index,
                entry,
                &clusters,
                1,
                &mut scratch_pred,
            )
            .map_err(|e| e.to_string())?;
            if bytes.len() as u64 != entry.original_size || sha256(&bytes) != entry.sha256 {
                return Err(format!("SHA-256 verification failed on {}", entry.path));
            }
            let ef = mem_reader.index.ext_meta.as_ref().and_then(|m| m.find_file(f_idx));
            deferred_links.push((
                clean_rels[f_idx].clone(),
                bytes,
                ef.and_then(|e| e.mtime_ns),
                ef.map(|e| e.xattrs.clone()).unwrap_or_default(),
            ));
        }
    } else {
        // Sequential / bounded-RAM streaming unpack into staging (also used when
        // `allow_collisions: true` so duplicate member paths resolve deterministically
        // in archive order instead of racing across worker threads).
        let file_order: Vec<usize> = if has_collisions {
            (0..file_count).collect()
        } else {
            let mut order: Vec<(u32, usize)> = reader
                .index
                .files
                .iter()
                .enumerate()
                .map(|(f_idx, f)| {
                    let mut cids = Vec::new();
                    f.formula.referenced_chunks(&mut cids);
                    let primary_cl = cids
                        .first()
                        .and_then(|&chid| reader.index.chunks.get(chid as usize))
                        .map(|c| c.cluster_id)
                        .unwrap_or(0);
                    (primary_cl, f_idx)
                })
                .collect();
            order.sort_unstable();
            order.into_iter().map(|(_, f_idx)| f_idx).collect()
        };
        let mut seen_staged = HashSet::new();
        for f_idx in file_order {
            if kinds[f_idx] == EntryKind::Dir {
                continue;
            }
            if kinds[f_idx] == EntryKind::Regular {
                if let Some(tgt) = reader
                    .index
                    .ext_meta
                    .as_ref()
                    .and_then(|m| m.find_file(f_idx))
                    .and_then(|e| e.hardlink_target_idx)
                {
                    let ti = tgt as usize;
                    if ti >= f_idx || kinds[ti] != EntryKind::Regular {
                        return Err("invalid hardlink target".to_string());
                    }
                    deferred_hardlinks.push((clean_rels[f_idx].clone(), clean_rels[ti].clone()));
                    continue;
                }
            }
            let (mode, mtime, orig_sz, exp_sha, epath) = {
                let e = &reader.index.files[f_idx];
                (e.mode, e.mtime, e.original_size, e.sha256, e.path.clone())
            };
            let ef = reader
                .index
                .ext_meta
                .as_ref()
                .and_then(|m| m.find_file(f_idx))
                .cloned();
            if kinds[f_idx] == EntryKind::Symlink {
                let bytes = reader.extract_file_by_index(f_idx)?;
                deferred_links.push((
                    clean_rels[f_idx].clone(),
                    bytes,
                    ef.as_ref().and_then(|e| e.mtime_ns),
                    ef.map(|e| e.xattrs).unwrap_or_default(),
                ));
                continue;
            }
            let dest = staging_dir.join(&clean_rels[f_idx]);
            if let Some((logical_size, ref exts)) = ef.as_ref().and_then(|e| e.sparse.as_ref()) {
                let (packed, _, _, _) = reader.eval_entry(f_idx)?;
                if *logical_size != orig_sz {
                    return Err(format!("sparse logical size mismatch on {epath}"));
                }
                mac_meta::verify_sparse_sha256(*logical_size, exts, &packed, &exp_sha)?;
                write_ext_file_single_fd(&dest, &packed, mode, mtime, ef.as_ref())?;
            } else {
                let bytes = reader.extract_file_by_index(f_idx)?;
                write_ext_file_single_fd(&dest, &bytes, mode, mtime, ef.as_ref())?;
            }
            if seen_staged.insert(clean_rels[f_idx].clone()) {
                staged_files.push(clean_rels[f_idx].clone());
            }
        }
    }

    // Commit phase: every entry passed full size + SHA-256 verification.
    let apply_links_and_dirs = |base_dir: &Path| -> Result<(), String> {
        for (link_rel, target_rel) in &deferred_hardlinks {
            if let Some(parent) = link_rel.parent() {
                if !parent.as_os_str().is_empty() {
                    ensure_real_dir(base_dir, parent)?;
                }
            }
            let link_dest = base_dir.join(link_rel);
            prepare_file_dest(&link_dest, opts.overwrite)?;
            let target_path = base_dir.join(target_rel);
            fs::hard_link(&target_path, &link_dest).map_err(|e| e.to_string())?;
        }
        for (rel, target, mtime_ns, xattrs) in &deferred_links {
            create_symlink_dest(base_dir, rel, target, opts.overwrite)?;
            let sym_path = base_dir.join(rel);
            if !xattrs.is_empty() {
                mac_meta::write_xattrs(&sym_path, xattrs, true)?;
            }
            if let Some((sec, nsec)) = *mtime_ns {
                mac_meta::set_symlink_mtime(&sym_path, sec, nsec);
            }
        }
        let mut ordered: Vec<&(PathBuf, u32, i64, u32, usize)> = dir_metas.iter().collect();
        ordered.sort_by_key(|(rel, _, _, _, _)| std::cmp::Reverse(rel.components().count()));
        for (rel, mode, msec, mnsec, f_idx) in ordered {
            let dp = base_dir.join(rel);
            if let Some(xa) = ext_meta_owned
                .as_ref()
                .and_then(|m| m.find_file(*f_idx))
                .map(|e| &e.xattrs)
                .filter(|v| !v.is_empty())
            {
                mac_meta::write_xattrs(&dp, xa, false)?;
            }
            if let Ok(f) = File::open(&dp) {
                mac_meta::stamp_open_file(&f, *mode, *msec, *mnsec);
            }
        }
        if let Some(ref ext) = ext_meta_owned {
            if !ext.dirs.is_empty() {
                restore_ext_dirs(base_dir, &ext.dirs)?;
            }
        }
        Ok(())
    };

    if !out_existed {
        apply_links_and_dirs(&staging_dir)?;
        fs::rename(&staging_dir, output_dir).map_err(|e| e.to_string())?;
        guard.staging_dir = None;
        guard.created_dirs.clear();
    } else {
        for (idx, rel) in clean_rels.iter().enumerate() {
            if kinds[idx] == EntryKind::Dir {
                ensure_real_dir_tracked(output_dir, rel, &mut guard.created_dirs)?;
            }
        }
        let commit_iter: Box<dyn Iterator<Item = &PathBuf>> = if has_collisions {
            // Reverse order so on case/Unicode-normalizing filesystems (APFS/HFS+), the last
            // colliding entry's spelling wins without ENOENT when two names share one inode.
            Box::new(staged_files.iter().rev())
        } else {
            Box::new(staged_files.iter())
        };
        for rel in commit_iter {
            let src = staging_dir.join(rel);
            if has_collisions && fs::symlink_metadata(&src).is_err() {
                continue;
            }
            if let Some(parent) = rel.parent() {
                if !parent.as_os_str().is_empty() {
                    ensure_real_dir_tracked(output_dir, parent, &mut guard.created_dirs)?;
                }
            }
            let dest = output_dir.join(rel);
            prepare_file_dest(&dest, opts.overwrite)?;
            fs::rename(&src, &dest).map_err(|e| e.to_string())?;
        }
        apply_links_and_dirs(output_dir)?;
        guard.created_dirs.clear();
    }

    Ok(UnpackReport {
        files_unpacked: file_count,
        case_collisions,
        unicode_collisions,
    })
}

pub fn verify_path_streaming(input_pzm: &Path) -> Result<usize, String> {
    verify_path_with_passphrase(input_pzm, None).map(|(n, _)| n)
}

/// Returns `(verified_file_count, healed_cluster_count)`.
pub fn verify_path_with_passphrase(
    input_pzm: &Path,
    passphrase: Option<&[u8]>,
) -> Result<(usize, usize), String> {
    verify_path_with_limits(input_pzm, passphrase, ResourceLimits::default())
}

/// Verify an archive with explicit [`ResourceLimits`]. Returns
/// `(verified_file_count, healed_cluster_count)`.
pub fn verify_path_with_limits(
    input_pzm: &Path,
    passphrase: Option<&[u8]>,
    limits: ResourceLimits,
) -> Result<(usize, usize), String> {
    let mut reader = StreamArchiveReader::open_with_passphrase_and_limits(input_pzm, passphrase, limits)?;
    let file_order: Vec<usize> = {
        let mut order: Vec<(u32, usize)> = reader
            .index
            .files
            .iter()
            .enumerate()
            .map(|(f_idx, f)| {
                let mut cids = Vec::new();
                f.formula.referenced_chunks(&mut cids);
                let primary_cl = cids
                    .first()
                    .and_then(|&chid| reader.index.chunks.get(chid as usize))
                    .map(|c| c.cluster_id)
                    .unwrap_or(0);
                (primary_cl, f_idx)
            })
            .collect();
        order.sort_unstable();
        order.into_iter().map(|(_, f_idx)| f_idx).collect()
    };
    let file_count = reader.index.files.len();

    for f_idx in file_order {
        // Borrows the index, reuses stored predictor scratch, verifies SHA-256.
        reader.extract_file_by_index(f_idx)?;
    }
    Ok((file_count, reader.clusters_healed))
}

pub fn inspect_path_json(input_pzm: &Path) -> Result<String, String> {
    inspect_path_json_with_passphrase(input_pzm, None)
}

pub fn inspect_path_json_with_passphrase(
    input_pzm: &Path,
    passphrase: Option<&[u8]>,
) -> Result<String, String> {
    let mut reader = StreamArchiveReader::open_with_passphrase(input_pzm, passphrase)?;
    let total_orig: u64 = reader.index.files.iter().map(|f| f.original_size).sum();
    let total_cluster_uncomp: u64 = reader
        .index
        .clusters
        .iter()
        .map(|c| c.uncompressed_len as u64)
        .sum();
    let total_cluster_comp: u64 = reader
        .index
        .clusters
        .iter()
        .map(|c| c.compressed_len as u64)
        .sum();

    let mut s = String::with_capacity(4096);
    s.push_str("{\"archive_bytes\":");
    s.push_str(&reader.archive_len.to_string());
    s.push_str(",\"flags\":");
    s.push_str(&reader.flags.to_string());
    s.push_str(",\"encrypted\":");
    s.push_str(if (reader.flags & PZM_FLAG_ENCRYPTED) != 0 { "true" } else { "false" });
    s.push_str(",\"has_parity\":");
    s.push_str(if (reader.flags & PZM_FLAG_PARITY) != 0 { "true" } else { "false" });
    s.push_str(",\"original_bytes\":");
    s.push_str(&total_orig.to_string());
    s.push_str(",\"unique_cluster_raw_bytes\":");
    s.push_str(&total_cluster_uncomp.to_string());
    s.push_str(",\"cluster_compressed_bytes\":");
    s.push_str(&total_cluster_comp.to_string());
    s.push_str(",\"file_count\":");
    s.push_str(&reader.index.files.len().to_string());
    s.push_str(",\"chunk_count\":");
    s.push_str(&reader.index.chunks.len().to_string());
    s.push_str(",\"clusters\":[");

    let n_cl = reader.index.clusters.len();
    for cid in 0..n_cl {
        if cid > 0 {
            s.push(',');
        }
        let cd = reader.index.clusters[cid];
        let (node_count, pipeline) = reader.inspect_cluster_pipeline(cid)?;
        let cls = StreamClass::from_u8(cd.stream_class);
        s.push_str("{\"id\":");
        s.push_str(&cid.to_string());
        s.push_str(",\"class\":\"");
        s.push_str(cls.name());
        s.push_str("\",\"raw_bytes\":");
        s.push_str(&cd.uncompressed_len.to_string());
        s.push_str(",\"comp_bytes\":");
        s.push_str(&cd.compressed_len.to_string());
        s.push_str(",\"node_count\":");
        s.push_str(&node_count.to_string());
        s.push_str(",\"pipeline\":\"");
        s.push_str(&pipeline);
        s.push_str("\"}");
    }

    s.push_str("],\"files\":[");
    for (fid, f) in reader.index.files.iter().enumerate() {
        if fid > 0 {
            s.push(',');
        }
        let mut cids = Vec::new();
        f.formula.referenced_chunks(&mut cids);
        let mut touched_clusters: Vec<u32> = cids
            .iter()
            .filter_map(|&chid| reader.index.chunks.get(chid as usize).map(|c| c.cluster_id))
            .collect();
        touched_clusters.sort_unstable();
        touched_clusters.dedup();

        s.push_str("{\"index\":");
        s.push_str(&fid.to_string());
        s.push_str(",\"path\":\"");
        for ch in f.path.chars() {
            match ch {
                '"' => s.push_str("\\\""),
                '\\' => s.push_str("\\\\"),
                _ => s.push(ch),
            }
        }
        s.push_str("\",\"size\":");
        s.push_str(&f.original_size.to_string());
        s.push_str(",\"formula\":\"");
        s.push_str(f.formula.label());
        s.push_str("\",\"sha256\":\"");
        s.push_str(&hex_sha256(&f.sha256));
        s.push_str("\",\"clusters_touched\":");
        s.push_str(&touched_clusters.len().to_string());
        s.push('}');
    }
    s.push_str("]}");
    Ok(s)
}

#[cfg(test)]
mod dct_adaptive_tests {
    use super::*;

    fn smooth_grid(bw: usize, bh: usize) -> Vec<u8> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as i64
        };
        let mut grid = Vec::with_capacity(bw * bh * 128);
        for by in 0..bh {
            for bx in 0..bw {
                for k in 0..64usize {
                    let v: i64 = if k == 0 {
                        (bx as i64 * 3 + by as i64 * 2) % 200 - 100 + next() % 3
                    } else if k < 10 && next() % (k as i64 + 1) == 0 {
                        next() % 7 - 3
                    } else {
                        0
                    };
                    grid.extend_from_slice(&(v as i16).to_le_bytes());
                }
            }
        }
        grid
    }

    fn frame_opcodes(frame: &[u8]) -> Vec<Opcode> {
        let mut cur = 0usize;
        let recipe = prism_isa::DagRecipe::decode(frame, &mut cur).unwrap();
        recipe.nodes.iter().map(|n| n.op).collect()
    }

    #[test]
    fn dct_cluster_frame_uses_adaptive_when_quant_known_and_roundtrips() {
        // Large enough to skip the DctSpatial size trial.
        let (bw, bh) = (64usize, 40usize);
        let grid = smooth_grid(bw, bh);
        let mut quant = [0u16; 64];
        for (k, q) in quant.iter_mut().enumerate() {
            *q = 2 + k as u16;
        }
        let hint = DctHint { blocks_w: bw as u16, blocks_h: bh as u16, quant: Some(quant) };
        let frame = build_dct_cluster_frame(&grid, &[grid.len()], &[Some(hint)]).unwrap();
        assert!(frame_opcodes(&frame).contains(&Opcode::DctAdaptive));
        assert_eq!(prism_vm::execute_cluster_frame(&frame).unwrap(), grid);

        // Without quantization tables the archive keeps the older DctSpatial path.
        let hint = DctHint { blocks_w: bw as u16, blocks_h: bh as u16, quant: None };
        let frame = build_dct_cluster_frame(&grid, &[grid.len()], &[Some(hint)]).unwrap();
        let ops = frame_opcodes(&frame);
        assert!(!ops.contains(&Opcode::DctAdaptive));
        assert!(ops.contains(&Opcode::DctSpatial));
        assert_eq!(prism_vm::execute_cluster_frame(&frame).unwrap(), grid);
    }

    #[test]
    fn dct_cluster_frame_with_several_bands_roundtrips() {
        let quant = [1u16; 64];
        let a = smooth_grid(16, 8);
        let b = smooth_grid(16, 3);
        let mut raw = a.clone();
        raw.extend_from_slice(&b);
        let hints = [
            Some(DctHint { blocks_w: 16, blocks_h: 8, quant: Some(quant) }),
            Some(DctHint { blocks_w: 16, blocks_h: 3, quant: Some(quant) }),
        ];
        let frame = build_dct_cluster_frame(&raw, &[a.len(), b.len()], &hints).unwrap();
        assert_eq!(prism_vm::execute_cluster_frame(&frame).unwrap(), raw);
    }

    #[cfg(unix)]
    #[test]
    fn restore_ext_dirs_blocks_symlinks_and_writes_xattrs_before_0555() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        use prism_vm::archive_reader::{ExtDirMeta, ExtXattr};

        let root = std::env::temp_dir().join(format!("prism_ext_dir_sec_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let out_dir = root.join("out");
        let outside = root.join("outside");
        let outside_sub = outside.join("sub");
        let ro_dir = out_dir.join("ro_dir");
        fs::create_dir_all(&outside_sub).unwrap();
        fs::create_dir_all(&ro_dir).unwrap();
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o755)).unwrap();
        symlink(&outside, out_dir.join("escape_link")).unwrap();

        let ext_dirs = vec![
            // Direct leaf symlink attack: must NOT chmod outside to 0700 or stamp xattrs.
            ExtDirMeta {
                path: "escape_link".to_string(),
                mode: 0o700,
                mtime_sec: 1_000_000,
                mtime_nsec: 0,
                xattrs: vec![ExtXattr {
                    name: "user.pwn".to_string(),
                    value: b"nope".to_vec(),
                }],
            },
            // Ancestor symlink attack: must NOT traverse escape_link/sub.
            ExtDirMeta {
                path: "escape_link/sub".to_string(),
                mode: 0o700,
                mtime_sec: 1_000_000,
                mtime_nsec: 0,
                xattrs: vec![],
            },
            // Read-only 0555 directory carrying xattr: must write xattr BEFORE chmod 0555.
            ExtDirMeta {
                path: "ro_dir".to_string(),
                mode: 0o555,
                mtime_sec: 1_700_000_000,
                mtime_nsec: 123_456_789,
                xattrs: vec![ExtXattr {
                    name: "com.example.prism".to_string(),
                    value: b"ok0555".to_vec(),
                }],
            },
        ];

        restore_ext_dirs(&out_dir, &ext_dirs).expect("restore_ext_dirs succeeds");
        assert_eq!(fs::metadata(&outside).unwrap().permissions().mode() & 0o777, 0o755);
        assert_eq!(fs::metadata(&outside_sub).unwrap().permissions().mode() & 0o777, 0o755);
        assert_eq!(fs::metadata(&ro_dir).unwrap().permissions().mode() & 0o777, 0o555);
        #[cfg(target_os = "macos")]
        {
            let got = mac_meta::read_tree_xattrs(&out_dir, true).expect("read ro_dir xattrs");
            let xa = got.get("ro_dir").expect("ro_dir xattr restored");
            assert!(xa.iter().any(|e| e.name == "com.example.prism" && e.value == b"ok0555"));
            let out_xa = mac_meta::read_tree_xattrs(&outside, true).expect("read outside xattrs");
            assert!(out_xa.is_empty());
        }

        // Restore write permission so cleanup succeeds cleanly.
        let _ = fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&root);
    }
}
