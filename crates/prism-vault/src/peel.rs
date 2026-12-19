#![forbid(unsafe_code)]

//! Post-peel canonical decomposition and bit-exact replay (`PVCR\x01`).
//!
//! Supported container formats (via `prism-peel` and `prism-vm`):
//! - `.zip`, `.docx`, `.xlsx` (DEFLATE/stored multi-member archives)
//! - `.tar` (POSIX `ustar` / GNU archives)
//! - `.pdf` (multi-stream zlib `/FlateDecode` documents)
//! - `.gz` (gzip DEFLATE streams)
//! - `.zlib` / `.zz` (zlib DEFLATE streams)
//! - `.png` (scanline-filtered YCoCg-R / raw pixel streams)
//! - `.jpg` / `.jpeg` (baseline SOF0, extended SOF1, multi-scan progressive SOF2)
//!
//! Every peel is verified by reconstructing the exact original container bytes
//! BEFORE being accepted, and guarded by a Never-Bloat estimator comparing
//! only *new* (unseen) peeled chunk cost against *new* raw CDC chunk cost.

use prism_isa::{read_varint, sha256, write_varint};
use prism_peel::{
    peel_gzip_verified, peel_jpeg_v2_verified, peel_pdf_verified, peel_png_verified,
    peel_tar_verified, peel_zip_verified, peel_zlib_verified,
};
use prism_vm::deflate_replay::{replay_deflate_decode_with_scratch, ReferenceLzPredictor};
use prism_vm::jpeg_replay::replay_jpeg_v2_multiscan;
use prism_vm::transforms::{png_apply_filters, ycocg8_decode};

use crate::cdc::{fastcdc_ranges, CdcConfig};
use crate::manifest::ChunkRef;
use crate::{Result, VaultError};

const RECIPE_MAGIC: &[u8; 5] = b"PVCR\x01";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum ContainerKind {
    Zip = 1,
    Tar = 2,
    Pdf = 3,
    Gzip = 4,
    Zlib = 5,
    Png = 6,
    JpegV2 = 7,
}

impl ContainerKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Zip),
            2 => Some(Self::Tar),
            3 => Some(Self::Pdf),
            4 => Some(Self::Gzip),
            5 => Some(Self::Zlib),
            6 => Some(Self::Png),
            7 => Some(Self::JpegV2),
            _ => None,
        }
    }

    /// Never-Bloat margin (percent of raw cost) when no canonical payload
    /// chunk is already present in the chunk store.
    fn first_seen_margin_pct(self) -> u64 {
        match self {
            Self::Zip | Self::Pdf | Self::Tar => 125,
            Self::Png | Self::JpegV2 => 110,
            Self::Gzip | Self::Zlib => 105,
        }
    }
}

/// One canonical stream slice inside a peeled file's flat `chunks` vector.
#[derive(Debug, Clone, Copy)]
struct StreamSpan {
    start: usize,
    count: usize,
    byte_len: u64,
}

impl StreamSpan {
    fn encode(&self, out: &mut Vec<u8>) {
        write_varint(self.start as u64, out);
        write_varint(self.count as u64, out);
        write_varint(self.byte_len, out);
    }

    fn decode(buf: &[u8], cur: &mut usize, total_chunks: usize) -> Result<Self> {
        let bad = |m: &str| VaultError::InvalidManifest(format!("bad PVCR span: {m}"));
        let start_u64 = read_varint(buf, cur).map_err(|e| bad(&e.to_string()))?;
        let count_u64 = read_varint(buf, cur).map_err(|e| bad(&e.to_string()))?;
        let byte_len = read_varint(buf, cur).map_err(|e| bad(&e.to_string()))?;
        let start = usize::try_from(start_u64).map_err(|_| bad("start overflow"))?;
        let count = usize::try_from(count_u64).map_err(|_| bad("count overflow"))?;
        let end = start.checked_add(count).ok_or_else(|| bad("range overflow"))?;
        if end > total_chunks {
            return Err(bad("span exceeds manifest chunk list"));
        }
        Ok(Self {
            start,
            count,
            byte_len,
        })
    }
}

/// Output of a verified, accepted container peel ready to store in the chunk store.
pub(crate) struct PeeledPlan {
    /// Content-addressed `PVCR\x01` replay recipe blob.
    pub recipe_bytes: Vec<u8>,
    pub recipe_sha256: [u8; 32],
    /// Ordered unique/non-unique chunk occurrences referenced by the recipe.
    /// Every element corresponds to `chunks[i]` in the manifest `F` entry.
    pub chunk_bytes: Vec<([u8; 32], Vec<u8>)>,
}

/// Return true if extension or leading magic suggests a peelable container.
pub(crate) fn looks_peelable_candidate(ext: &str) -> bool {
    matches!(
        ext,
        "pdf" | "ai" | "zip" | "docx" | "xlsx" | "pptx" | "odt" | "ods" | "tar" | "gz" | "tgz"
            | "zlib" | "zz" | "png" | "jpg" | "jpeg"
    )
}

struct StreamChunkerPlan {
    chunks: Vec<([u8; 32], Vec<u8>)>,
    /// Indices in `chunks` belonging to primary payload streams (used to detect
    /// cross-revision reuse independently of container headers/recipes).
    payload_hashes: Vec<[u8; 32]>,
}

impl StreamChunkerPlan {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            payload_hashes: Vec::new(),
        }
    }

    fn push_stream(&mut self, bytes: &[u8], cfg: CdcConfig, is_payload: bool) -> StreamSpan {
        let start = self.chunks.len();
        let ranges = fastcdc_ranges(bytes, cfg);
        for (s, e) in ranges {
            let slice = &bytes[s..e];
            let digest = sha256(slice);
            if is_payload {
                self.payload_hashes.push(digest);
            }
            self.chunks.push((digest, slice.to_vec()));
        }
        let count = self.chunks.len() - start;
        StreamSpan {
            start,
            count,
            byte_len: bytes.len() as u64,
        }
    }
}

/// Bytes above which [`trial_cost`] samples evenly spaced windows instead of
/// compressing everything (keeps the guard O(1 MiB) per file).
const TRIAL_FULL_LIMIT: usize = 4 * 1024 * 1024;
const TRIAL_WINDOW: usize = 256 * 1024;

/// LZ-aware compressed-size estimate for a set of chunks as they would sit
/// together in a pack: concatenate and run Prism's fast LZ + rANS frame
/// encoder. Large inputs are estimated from evenly spaced 256 KiB windows and
/// scaled, which keeps the guard cheap for files up to `max_peel_bytes`.
fn trial_cost(parts: &[&[u8]]) -> u64 {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    if total == 0 {
        return 0;
    }
    if total < 64 {
        return total as u64;
    }
    let mut buf = Vec::with_capacity(total.min(TRIAL_FULL_LIMIT));
    if total <= TRIAL_FULL_LIMIT {
        for p in parts {
            buf.extend_from_slice(p);
        }
        return (prism_vm::encode_basic_frame(&buf, 32).len() as u64).min(total as u64 + 16);
    }
    let windows = TRIAL_FULL_LIMIT / TRIAL_WINDOW;
    let stride = total / windows;
    let mut concat_pos = 0usize;
    let mut next_take = 0usize;
    for p in parts {
        let p_end = concat_pos + p.len();
        while next_take < p_end && buf.len() < TRIAL_FULL_LIMIT {
            let off = next_take - concat_pos;
            let take = TRIAL_WINDOW.min(p.len() - off);
            buf.extend_from_slice(&p[off..off + take]);
            next_take += stride.max(take);
        }
        concat_pos = p_end;
    }
    let sampled = buf.len().max(1) as u64;
    let est = prism_vm::encode_basic_frame(&buf, 32).len() as u64;
    (est.saturating_mul(total as u64) / sampled).min(total as u64 + 16)
}


/// Attempt to peel `raw` as a known container, verify 100% bit-exact replay,
/// chunk canonical streams with FastCDC, and apply the Never-Bloat guard.
pub(crate) fn try_peel_and_chunk(
    raw: &[u8],
    ext: &str,
    cfg: CdcConfig,
    is_known_chunk: &impl Fn(&[u8; 32]) -> bool,
    delta_for: &impl Fn(&[u8]) -> Option<Vec<u8>>,
) -> Option<PeeledPlan> {
    if raw.is_empty() || raw.len() > u32::MAX as usize {
        return None;
    }

    let (kind, recipe_bytes, plan) = peel_to_recipe(raw, ext, cfg)?;
    let recipe_sha256 = sha256(&recipe_bytes);

    // Double-check end-to-end replay directly from the serialized PVCR recipe
    // and chunk slices before accepting the peel.
    let chunk_refs: Vec<ChunkRef> = plan
        .chunks
        .iter()
        .map(|(d, b)| ChunkRef {
            sha256: *d,
            len: b.len() as u64,
        })
        .collect();
    let replayed = reconstruct_from_recipe(&recipe_bytes, &chunk_refs, raw.len() as u64, |i| {
        Ok(plan.chunks[i].1.clone())
    })
    .ok()?;
    if replayed != raw {
        return None;
    }

    // Never-Bloat check: compare the LZ-aware trial-compressed cost of *new*
    // unique chunks in the peeled plan (+ recipe) against *new* unique raw CDC
    // chunks. An order-0 entropy estimate is not enough here: peeled payloads
    // are text-like and highly repetitive, so order-0 overstates their cost by
    // 5-15x and rejected every first-seen container (0 of 555 files peeled in
    // the Dec 2026 history benchmark).
    let has_reused_payload = plan.payload_hashes.iter().any(|h| is_known_chunk(h));

    // New chunks that will be stored as deltas against the parent revision
    // are costed as their delta blobs.
    let mut seen_peel = std::collections::HashSet::new();
    let mut deltas: Vec<Vec<u8>> = Vec::new();
    let mut peel_new: Vec<&[u8]> = Vec::new();
    let mut whole: Vec<&[u8]> = Vec::new();
    for (d, b) in &plan.chunks {
        if !is_known_chunk(d) && seen_peel.insert(*d) {
            match delta_for(b) {
                Some(blob) => deltas.push(blob),
                None => whole.push(b),
            }
        }
    }
    if !is_known_chunk(&recipe_sha256) && seen_peel.insert(recipe_sha256) {
        match delta_for(&recipe_bytes) {
            Some(blob) => deltas.push(blob),
            None => whole.push(&recipe_bytes),
        }
    }
    peel_new.extend(whole);
    peel_new.extend(deltas.iter().map(|v| v.as_slice()));
    let peel_new_est = trial_cost(&peel_new);

    let raw_ranges = fastcdc_ranges(raw, cfg);
    let mut seen_raw = std::collections::HashSet::new();
    let mut raw_new: Vec<&[u8]> = Vec::new();
    for (s, e) in raw_ranges {
        let slice = &raw[s..e];
        let d = sha256(slice);
        if !is_known_chunk(&d) && seen_raw.insert(d) {
            raw_new.push(slice);
        }
    }
    let raw_deltas: Vec<Option<Vec<u8>>> = raw_new.iter().map(|b| delta_for(b)).collect();
    let raw_parts: Vec<&[u8]> = raw_new
        .iter()
        .zip(&raw_deltas)
        .map(|(b, d)| d.as_deref().unwrap_or(b))
        .collect();
    let raw_new_est = trial_cost(&raw_parts);

    let pays = if has_reused_payload {
        // Cross-revision or intra-snapshot reuse of canonical payload chunks:
        // accept whenever new bytes do not exceed raw plus tiny framing slack.
        peel_new_est <= raw_new_est.saturating_add(512)
    } else {
        peel_new_est.saturating_mul(100)
            <= raw_new_est
                .saturating_mul(kind.first_seen_margin_pct())
                .saturating_add(25_600)
    };
    if !pays {
        return None;
    }

    Some(PeeledPlan {
        recipe_bytes,
        recipe_sha256,
        chunk_bytes: plan.chunks,
    })
}

fn peel_to_recipe(
    raw: &[u8],
    ext: &str,
    cfg: CdcConfig,
) -> Option<(ContainerKind, Vec<u8>, StreamChunkerPlan)> {
    // 1. PNG
    if raw.starts_with(b"\x89PNG\r\n\x1a\n") {
        if let Some(png) = peel_png_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let px_span = plan.push_stream(&png.pixels, cfg, true);
            let flt_span = plan.push_stream(&png.filters, cfg, false);
            let rc_span = plan.push_stream(&png.recipe, cfg, false);

            let mut out = Vec::with_capacity(64);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::Png as u8);
            write_varint(raw.len() as u64, &mut out);
            out.push(png.bpp);
            write_varint(png.stride_bytes as u64, &mut out);
            out.push(u8::from(png.ycocg));
            px_span.encode(&mut out);
            flt_span.encode(&mut out);
            rc_span.encode(&mut out);
            return Some((ContainerKind::Png, out, plan));
        }
    }

    // 2. JPEG (baseline SOF0, extended SOF1, multi-scan progressive SOF2)
    if raw.len() >= 64 && raw[0] == 0xFF && raw[1] == 0xD8 {
        if let Some(jpg) = peel_jpeg_v2_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let mut comp_spans = Vec::with_capacity(jpg.components.len());
            for comp in &jpg.components {
                comp_spans.push(plan.push_stream(&comp.grid_le, cfg, true));
            }
            let rc_span = plan.push_stream(&jpg.recipe, cfg, false);

            let mut out = Vec::with_capacity(64);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::JpegV2 as u8);
            write_varint(raw.len() as u64, &mut out);
            write_varint(comp_spans.len() as u64, &mut out);
            for sp in &comp_spans {
                sp.encode(&mut out);
            }
            rc_span.encode(&mut out);
            return Some((ContainerKind::JpegV2, out, plan));
        }
    }

    // 3. ZIP / DOCX / XLSX / PPTX / ODT / ODS
    if raw.starts_with(b"PK\x03\x04") {
        if let Some(zip) = peel_zip_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let gap_span = plan.push_stream(&zip.gap_blob, cfg, false);
            let mut out = Vec::with_capacity(64 + zip.entries.len() * 24);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::Zip as u8);
            write_varint(raw.len() as u64, &mut out);
            gap_span.encode(&mut out);
            write_varint(zip.suffix_offset as u64, &mut out);
            write_varint(zip.suffix_len as u64, &mut out);
            write_varint(zip.entries.len() as u64, &mut out);
            for e in &zip.entries {
                write_varint(e.prefix_offset as u64, &mut out);
                write_varint(e.prefix_len as u64, &mut out);
                out.push(u8::from(e.is_deflated));
                write_varint(e.compressed_len as u64, &mut out);
                let inner_span = plan.push_stream(&e.inner_bytes, cfg, true);
                inner_span.encode(&mut out);
                if let Some(rc) = &e.deflate_recipe {
                    let rc_span = plan.push_stream(rc, cfg, false);
                    rc_span.encode(&mut out);
                } else {
                    StreamSpan {
                        start: 0,
                        count: 0,
                        byte_len: 0,
                    }
                    .encode(&mut out);
                }
            }
            return Some((ContainerKind::Zip, out, plan));
        }
    }

    // 4. PDF
    if matches!(ext, "pdf" | "ai")
        || (raw.len() >= 16 && raw[..raw.len().min(512)].windows(5).any(|w| w == b"%PDF-"))
    {
        if let Some(pdf) = peel_pdf_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let gap_span = plan.push_stream(&pdf.gap_blob, cfg, false);
            let mut out = Vec::with_capacity(64 + pdf.segments.len() * 24);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::Pdf as u8);
            write_varint(raw.len() as u64, &mut out);
            gap_span.encode(&mut out);
            write_varint(pdf.suffix_offset as u64, &mut out);
            write_varint(pdf.suffix_len as u64, &mut out);
            write_varint(pdf.segments.len() as u64, &mut out);
            for seg in &pdf.segments {
                write_varint(seg.prefix_offset as u64, &mut out);
                write_varint(seg.prefix_len as u64, &mut out);
                write_varint(seg.compressed_len as u64, &mut out);
                let pt_span = plan.push_stream(&seg.peeled.plaintext, cfg, true);
                let rc_span = plan.push_stream(&seg.peeled.recipe, cfg, false);
                pt_span.encode(&mut out);
                rc_span.encode(&mut out);
            }
            return Some((ContainerKind::Pdf, out, plan));
        }
    }

    // 5. GZIP
    if raw.starts_with(&[0x1F, 0x8B, 0x08]) {
        if let Some(gz) = peel_gzip_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let pt_span = plan.push_stream(&gz.plaintext, cfg, true);
            let rc_span = plan.push_stream(&gz.recipe, cfg, false);
            let mut out = Vec::with_capacity(48);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::Gzip as u8);
            write_varint(raw.len() as u64, &mut out);
            pt_span.encode(&mut out);
            rc_span.encode(&mut out);
            return Some((ContainerKind::Gzip, out, plan));
        }
    }

    // 6. TAR
    if matches!(ext, "tar")
        || (raw.len() >= 1024 && raw.len() % 512 == 0 && &raw[257..262] == b"ustar")
    {
        if let Some(tar) = peel_tar_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let gap_span = plan.push_stream(&tar.gap_blob, cfg, false);
            let mut out = Vec::with_capacity(64 + tar.entries.len() * 16);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::Tar as u8);
            write_varint(raw.len() as u64, &mut out);
            gap_span.encode(&mut out);
            write_varint(tar.suffix_offset as u64, &mut out);
            write_varint(tar.suffix_len as u64, &mut out);
            write_varint(tar.entries.len() as u64, &mut out);
            for e in &tar.entries {
                write_varint(e.prefix_offset as u64, &mut out);
                write_varint(e.prefix_len as u64, &mut out);
                let inner_span = plan.push_stream(&e.inner_bytes, cfg, true);
                inner_span.encode(&mut out);
            }
            return Some((ContainerKind::Tar, out, plan));
        }
    }

    // 7. ZLIB
    if matches!(ext, "zlib" | "zz") || (raw.len() >= 16 && raw[0] == 0x78) {
        if let Some(zl) = peel_zlib_verified(raw) {
            let mut plan = StreamChunkerPlan::new();
            let pt_span = plan.push_stream(&zl.plaintext, cfg, true);
            let rc_span = plan.push_stream(&zl.recipe, cfg, false);
            let mut out = Vec::with_capacity(48);
            out.extend_from_slice(RECIPE_MAGIC);
            out.push(ContainerKind::Zlib as u8);
            write_varint(raw.len() as u64, &mut out);
            pt_span.encode(&mut out);
            rc_span.encode(&mut out);
            return Some((ContainerKind::Zlib, out, plan));
        }
    }

    None
}

fn read_span_bytes(
    span: StreamSpan,
    chunks: &[ChunkRef],
    load_chunk: &mut impl FnMut(usize) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let cap = usize::try_from(span.byte_len)
        .map_err(|_| VaultError::InvalidManifest("PVCR span length exceeds usize".to_string()))?;
    let mut out = Vec::with_capacity(cap.min(64 * 1024 * 1024));
    for i in span.start..span.start + span.count {
        let b = load_chunk(i)?;
        if b.len() as u64 != chunks[i].len {
            return Err(VaultError::ChecksumMismatch(format!(
                "chunk {i} length {} != manifest {}",
                b.len(),
                chunks[i].len
            )));
        }
        out.extend_from_slice(&b);
    }
    if out.len() as u64 != span.byte_len {
        return Err(VaultError::InvalidManifest(format!(
            "PVCR stream length {} != expected {}",
            out.len(),
            span.byte_len
        )));
    }
    Ok(out)
}

fn slice_checked<'a>(buf: &'a [u8], offset: u64, len: u64) -> Result<&'a [u8]> {
    let bad = || VaultError::InvalidManifest("PVCR gap slice out of bounds".to_string());
    let off = usize::try_from(offset).map_err(|_| bad())?;
    let ln = usize::try_from(len).map_err(|_| bad())?;
    let end = off.checked_add(ln).ok_or_else(bad)?;
    if end > buf.len() {
        return Err(bad());
    }
    Ok(&buf[off..end])
}

/// Reconstruct original container bytes from a `PVCR\x01` recipe and chunk list.
/// `load_chunk(i)` must return verified bytes for `chunks[i]`.
pub(crate) fn reconstruct_from_recipe(
    recipe: &[u8],
    chunks: &[ChunkRef],
    expected_file_size: u64,
    mut load_chunk: impl FnMut(usize) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let bad = |m: &str| VaultError::InvalidManifest(format!("invalid PVCR recipe: {m}"));
    if recipe.len() < 7 || &recipe[..5] != RECIPE_MAGIC {
        return Err(bad("missing PVCR\\x01 magic"));
    }
    let kind = ContainerKind::from_u8(recipe[5]).ok_or_else(|| bad("unknown container kind"))?;
    let mut cur = 6usize;
    let orig_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
    if orig_len != expected_file_size {
        return Err(bad("original_len does not match manifest file size"));
    }
    let out_len = usize::try_from(orig_len).map_err(|_| bad("original_len exceeds usize"))?;

    let mut pred = Box::new(ReferenceLzPredictor::new(3));

    let out = match kind {
        ContainerKind::Gzip | ContainerKind::Zlib => {
            let pt_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let rc_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let plaintext = read_span_bytes(pt_span, chunks, &mut load_chunk)?;
            let rc = read_span_bytes(rc_span, chunks, &mut load_chunk)?;
            replay_deflate_decode_with_scratch(&plaintext, &rc, out_len, &mut pred)
                .map_err(|e| VaultError::Pack(format!("deflate replay failed: {e}")))?
        }
        ContainerKind::Png => {
            if cur >= recipe.len() {
                return Err(bad("truncated PNG header"));
            }
            let bpp = recipe[cur];
            cur += 1;
            let stride = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            if cur >= recipe.len() {
                return Err(bad("truncated PNG ycocg flag"));
            }
            let ycocg = match recipe[cur] {
                0 => false,
                1 => true,
                _ => return Err(bad("invalid PNG ycocg flag")),
            };
            cur += 1;
            let px_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let flt_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let rc_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let pixels = read_span_bytes(px_span, chunks, &mut load_chunk)?;
            let filters = read_span_bytes(flt_span, chunks, &mut load_chunk)?;
            let rc = read_span_bytes(rc_span, chunks, &mut load_chunk)?;
            let raw_pixels = if ycocg {
                ycocg8_decode(&pixels, bpp as usize)
            } else {
                pixels
            };
            let scanlines = png_apply_filters(&filters, &raw_pixels, bpp as usize, stride as usize)
                .map_err(|e| VaultError::Pack(format!("PNG refilter failed: {e}")))?;
            replay_deflate_decode_with_scratch(&scanlines, &rc, out_len, &mut pred)
                .map_err(|e| VaultError::Pack(format!("PNG replay failed: {e}")))?
        }
        ContainerKind::JpegV2 => {
            let ncomp_u64 = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let ncomp = usize::try_from(ncomp_u64).map_err(|_| bad("ncomp overflow"))?;
            if ncomp == 0 || ncomp > 16 {
                return Err(bad("invalid JPEG component count"));
            }
            let mut grids = Vec::with_capacity(ncomp);
            for _ in 0..ncomp {
                let sp = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
                grids.push(read_span_bytes(sp, chunks, &mut load_chunk)?);
            }
            let rc_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let rc = read_span_bytes(rc_span, chunks, &mut load_chunk)?;
            let refs: Vec<&[u8]> = grids.iter().map(|g| g.as_slice()).collect();
            replay_jpeg_v2_multiscan(&refs, &rc, out_len)
                .map_err(|e| VaultError::Pack(format!("JPEG replay failed: {e}")))?
        }
        ContainerKind::Tar => {
            let gap_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let suffix_off = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let suffix_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let count_u64 = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let count = usize::try_from(count_u64).map_err(|_| bad("tar entry count overflow"))?;
            let gap = read_span_bytes(gap_span, chunks, &mut load_chunk)?;
            let mut out = Vec::with_capacity(out_len);
            for _ in 0..count {
                let pre_off = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let pre_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let inner_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
                out.extend_from_slice(slice_checked(&gap, pre_off, pre_len)?);
                out.extend_from_slice(&read_span_bytes(inner_span, chunks, &mut load_chunk)?);
            }
            out.extend_from_slice(slice_checked(&gap, suffix_off, suffix_len)?);
            out
        }
        ContainerKind::Zip => {
            let gap_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let suffix_off = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let suffix_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let count_u64 = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let count = usize::try_from(count_u64).map_err(|_| bad("zip entry count overflow"))?;
            let gap = read_span_bytes(gap_span, chunks, &mut load_chunk)?;
            let mut out = Vec::with_capacity(out_len);
            for _ in 0..count {
                let pre_off = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let pre_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                if cur >= recipe.len() {
                    return Err(bad("truncated zip entry flag"));
                }
                let is_deflated = match recipe[cur] {
                    0 => false,
                    1 => true,
                    _ => return Err(bad("invalid zip is_deflated flag")),
                };
                cur += 1;
                let comp_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let inner_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
                let rc_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
                out.extend_from_slice(slice_checked(&gap, pre_off, pre_len)?);
                let inner = read_span_bytes(inner_span, chunks, &mut load_chunk)?;
                if is_deflated {
                    let rc = read_span_bytes(rc_span, chunks, &mut load_chunk)?;
                    let comp_usize = usize::try_from(comp_len)
                        .map_err(|_| bad("zip compressed_len overflow"))?;
                    let rebuilt =
                        replay_deflate_decode_with_scratch(&inner, &rc, comp_usize, &mut pred)
                            .map_err(|e| VaultError::Pack(format!("ZIP deflate replay failed: {e}")))?;
                    out.extend_from_slice(&rebuilt);
                } else {
                    out.extend_from_slice(&inner);
                }
            }
            out.extend_from_slice(slice_checked(&gap, suffix_off, suffix_len)?);
            out
        }
        ContainerKind::Pdf => {
            let gap_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
            let suffix_off = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let suffix_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let count_u64 = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
            let count = usize::try_from(count_u64).map_err(|_| bad("pdf segment count overflow"))?;
            let gap = read_span_bytes(gap_span, chunks, &mut load_chunk)?;
            let mut out = Vec::with_capacity(out_len);
            for _ in 0..count {
                let pre_off = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let pre_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let comp_len = read_varint(recipe, &mut cur).map_err(|e| bad(&e.to_string()))?;
                let pt_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
                let rc_span = StreamSpan::decode(recipe, &mut cur, chunks.len())?;
                out.extend_from_slice(slice_checked(&gap, pre_off, pre_len)?);
                let plaintext = read_span_bytes(pt_span, chunks, &mut load_chunk)?;
                let rc = read_span_bytes(rc_span, chunks, &mut load_chunk)?;
                let comp_usize = usize::try_from(comp_len)
                    .map_err(|_| bad("pdf compressed_len overflow"))?;
                let rebuilt =
                    replay_deflate_decode_with_scratch(&plaintext, &rc, comp_usize, &mut pred)
                        .map_err(|e| VaultError::Pack(format!("PDF stream replay failed: {e}")))?;
                out.extend_from_slice(&rebuilt);
            }
            out.extend_from_slice(slice_checked(&gap, suffix_off, suffix_len)?);
            out
        }
    };

    if cur != recipe.len() {
        return Err(bad("trailing bytes in PVCR recipe"));
    }
    if out.len() as u64 != expected_file_size {
        return Err(VaultError::ChecksumMismatch(format!(
            "reconstructed container size {} != expected {}",
            out.len(),
            expected_file_size
        )));
    }
    Ok(out)
}
