//! O(1) feature-sampling router (zero user hints) and top-level `PZS\x07`
//! compress/decompress dispatch across all domain codecs (`TransformId` 0..=9, 15).
//!
//! Every top-level frame emitted by `compress` / `compress_with_mode` carries an
//! outer Castagnoli CRC32C checksum covering the decoded output of every transform.

use super::checksum::{crc32c, crc32c_update};
use super::dense::{DenseDecoder, DenseEncoder};
use super::entropy::{byte_hist, estimate_o0_bytes};
use super::fast::{FastDecoder, FastEncoder};
use super::frame::{
    decompress_inner_lz, decompress_limited, decompress_segment, is_uniform, parse_header,
    parse_segment_table, read_varint, write_footer, write_header, write_raw_block,
    write_rle_block, write_varint, FrameFlags, TransformId, V7Options, DEFAULT_MAX_OUTPUT,
    MAX_SEGMENTS, RAW_BLOCK_MAX,
};
use super::match_finder::quick_match_permille;
use super::{audio, bcj, bwt_cm, numeric_vec, raster_v2, records, table_v2, text_v2};
use std::sync::atomic::{AtomicUsize, Ordering};

/// High-level encoding preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Automatic general-purpose mode targeting joint size + encode + decode beat over Zstd 3.
    FastAuto,
    /// High-density mode targeting Brotli 11 / Zstd 19-22 size beat at much higher speed.
    DenseUltra,
    /// Explicit level 1..=22 (`1..=6` Fast/Auto, `7..=22` Dense/Ultra).
    Level(u8),
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteDecision {
    Raw,
    Rle,
    LzFast,
    LzDense,
    TableV2,
    Records,
    NumericVec,
    RasterV2,
    Audio,
    BcjLz,
    TextV2Lz,
    BwtCm,
}

/// Summary features computed in a single stack-only pass over <= 4 KiB.
#[allow(dead_code)]
#[derive(Debug, Default)]
pub struct SampleFeatures {
    pub entropy_mb: u32,
    pub unique_bytes: u16,
    pub repeat4_hits: u16,
    pub printable_pct: u8,
    pub digit_pct: u8,
    pub newline_count: u16,
}

/// O(1) strided sampler inspecting at most `8 * 512 = 4096` bytes with zero heap allocation.
pub fn extract_features(input: &[u8]) -> SampleFeatures {
    if input.is_empty() {
        return SampleFeatures::default();
    }
    let mut hist = [0u32; 256];
    let mut ht = [0u16; 256];
    let mut sampled = 0usize;
    let mut printable = 0usize;
    let mut digits = 0usize;
    let mut newlines = 0usize;
    let mut hits = 0usize;

    let mut scan_chunk = |chunk: &[u8]| {
        for (i, &b) in chunk.iter().enumerate() {
            hist[b as usize] += 1;
            if (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t') {
                printable += 1;
            }
            if b.is_ascii_digit() {
                digits += 1;
            } else if b == b'\n' {
                newlines += 1;
            }
            if i + 4 <= chunk.len() {
                let w = u32::from_le_bytes(chunk[i..i + 4].try_into().unwrap());
                let h = (w.wrapping_mul(0x9E37_79B1) >> 24) as usize;
                let tag = ((w >> 16) as u16) | 1;
                if ht[h] == tag {
                    hits += 1;
                }
                ht[h] = tag;
            }
        }
        sampled += chunk.len();
    };

    if input.len() <= 4096 {
        scan_chunk(input);
    } else {
        let win = 512usize;
        let stride = (input.len() - win) / 7;
        for k in 0..8 {
            let off = (k * stride).min(input.len() - win);
            scan_chunk(&input[off..off + win]);
        }
    }

    let unique = hist.iter().filter(|&&c| c > 0).count() as u16;
    let est_b = estimate_o0_bytes(&hist, sampled);
    let entropy_mb = ((est_b as u64 * 8000) / sampled.max(1) as u64) as u32;
    SampleFeatures {
        entropy_mb,
        unique_bytes: unique,
        repeat4_hits: hits as u16,
        printable_pct: (printable * 100 / sampled.max(1)) as u8,
        digit_pct: (digits * 100 / sampled.max(1)) as u8,
        newline_count: newlines as u16,
    }
}

/// Fast O(1) check for already-compressed container/media magics.
#[inline]
fn has_compressed_magic(input: &[u8]) -> bool {
    input.starts_with(b"\x89PNG\r\n\x1a\n")
        || input.starts_with(&[0xFF, 0xD8, 0xFF])
        || input.starts_with(b"PK\x03\x04")
        || input.starts_with(&[0x1F, 0x8B])
        || input.starts_with(&[0x28, 0xB5, 0x2F, 0xFD])
        || input.starts_with(&[0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C])
        || input.starts_with(&[0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00])
        || input.starts_with(b"OggS")
        || input.starts_with(b"fLaC")
}

/// Decides the route with zero user hints:
/// 1. Tiny / uniform -> `Raw` / `Rle`.
/// 2. Already-compressed magic + high entropy -> `Raw` (instant bail-out).
/// 3. Magic-header domains (`raster_v2`, `audio`, `bcj`).
/// 4. Structured domains (`table_v2` before `records`).
/// 5. `text_v2` (Dense/Ultra level >= 7).
/// 6. `numeric_vec` (after magic & text checks, before raw bail-out for noisy float arrays).
/// 7. High-entropy incompressible bail-out -> `Raw`.
/// 8. Default: `LzFast` (level <= 6) / `LzDense` (level >= 7).
pub fn route(input: &[u8], opts: V7Options) -> RouteDecision {
    let ul = if opts.level >= 19 { 9 } else { opts.level };
    route_for_level(input, opts, ul)
}

fn has_sparse_cross_repeat(input: &[u8]) -> bool {
    if input.len() < 4096 {
        return false;
    }
    // Phase-invariant sparse check across up to the first 16 MiB (covers all 128 phases mod 128
    // for any unaligned >= 128 KiB repeat within a 2 MiB window; catches smaller repeats too).
    let scan_len = input.len().min(16 * 1024 * 1024);
    let end_p = scan_len.saturating_sub(8);
    let max_dist = 2 * 1024 * 1024usize;
    const STRIDE: usize = 127; // prime coprime to DFast2 step 1..=16
    const SPAN: usize = 128;
    const TAB_BITS: u32 = 14;
    const TAB_LEN: usize = 1 << TAB_BITS;
    struct ProbeTab {
        stamp: u32,
        slots: Vec<u64>,
    }
    thread_local! {
        static SPARSE_PROBE_TAB: std::cell::RefCell<ProbeTab> = std::cell::RefCell::new(ProbeTab {
            stamp: 0,
            slots: Vec::new(),
        });
    }
    let check_with = |pt: &mut ProbeTab| -> bool {
        if pt.slots.len() != TAB_LEN {
            pt.slots.resize(TAB_LEN, 0);
            pt.stamp = 0;
        }
        pt.stamp = pt.stamp.wrapping_add(1);
        if pt.stamp == 0 {
            pt.slots.fill(0);
            pt.stamp = 1;
        }
        let stamp_hi = (pt.stamp as u64) << 32;
        let tab = &mut pt.slots;
        let mut hits = 0usize;
        // Pass 1: index every `STRIDE`th byte (with opportunistic hit check on aligned repeats).
        let mut p = 0usize;
        while p < end_p {
            let w = u64::from_le_bytes(input[p..p + 8].try_into().unwrap());
            let h = (w.wrapping_mul(0xCF1B_BCDC_BBA5_AA63) >> (64 - TAB_BITS)) as usize;
            let prev = tab[h];
            if (prev >> 32) as u32 == pt.stamp {
                let pp = (prev & 0xFFFF_FFFF) as usize;
                if p - pp <= max_dist && u64::from_le_bytes(input[pp..pp + 8].try_into().unwrap()) == w {
                    hits += 1;
                    if hits >= 2 {
                        return true;
                    }
                }
            }
            tab[h] = stamp_hi | (p as u64);
            p += STRIDE;
        }
        // Pass 2: probe evenly spaced contiguous `SPAN`-byte windows (all phases mod `STRIDE`).
        let n_win = (scan_len / (128 * 1024)).clamp(4, 32);
        let step_w = end_p.saturating_sub(SPAN) / n_win.max(1);
        if step_w > 0 {
            for k in 0..n_win {
                let start = k * step_w;
                let w_end = (start + SPAN).min(end_p);
                for q in start..w_end {
                    let w = u64::from_le_bytes(input[q..q + 8].try_into().unwrap());
                    let h = (w.wrapping_mul(0xCF1B_BCDC_BBA5_AA63) >> (64 - TAB_BITS)) as usize;
                    let prev = tab[h];
                    if (prev >> 32) as u32 == pt.stamp {
                        let pp = (prev & 0xFFFF_FFFF) as usize;
                        if pp != q
                            && q.abs_diff(pp) <= max_dist
                            && u64::from_le_bytes(input[pp..pp + 8].try_into().unwrap()) == w
                        {
                            hits += 1;
                            if hits >= 2 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    };
    SPARSE_PROBE_TAB
        .try_with(|c| check_with(&mut c.borrow_mut()))
        .unwrap_or_else(|_| {
            let mut tmp = ProbeTab { stamp: 0, slots: Vec::new() };
            check_with(&mut tmp)
        })
}

fn route_for_level(input: &[u8], opts: V7Options, user_level: u8) -> RouteDecision {
    if input.len() < 32 {
        return RouteDecision::Raw;
    }
    if input.len() <= 4096 && is_uniform(input).is_some() {
        return RouteDecision::Rle;
    }
    if has_compressed_magic(input) {
        let f = extract_features(input);
        if f.entropy_mb > 7920 && f.repeat4_hits < 10 {
            let bail = if input.len() >= 128 * 1024 {
                let q1 = (input.len() / 4).min(input.len() - 16 * 1024);
                let q2 = (input.len() / 2).min(input.len() - 16 * 1024);
                let q3 = (input.len() * 3 / 4).min(input.len() - 16 * 1024);
                quick_match_permille(&input[q1..q1 + 16 * 1024]) < 10
                    && quick_match_permille(&input[q2..q2 + 16 * 1024]) < 10
                    && quick_match_permille(&input[q3..q3 + 16 * 1024]) < 10
            } else {
                let mid = input.len().saturating_sub(16 * 1024) / 2;
                let end = (mid + 16 * 1024).min(input.len());
                quick_match_permille(&input[mid..end]) < 10
            };
            if bail && !has_sparse_cross_repeat(input) {
                return RouteDecision::Raw;
            }
        }
    }
    if raster_v2::probe(input) {
        return RouteDecision::RasterV2;
    }
    if audio::probe(input) {
        return RouteDecision::Audio;
    }
    if let Some(m) = bcj::probe(input) {
        if m != 5 || user_level >= 6 {
            return RouteDecision::BcjLz;
        }
    }
    if table_v2::probe(input) {
        return RouteDecision::TableV2;
    }
    if records::probe(input) {
        return RouteDecision::Records;
    }
    if opts.dense && user_level < 9 && text_v2::probe(input).is_some() {
        return RouteDecision::TextV2Lz;
    }
    if numeric_vec::probe(input) {
        return RouteDecision::NumericVec;
    }
    if user_level >= 9 && bwt_cm::probe(input) {
        return RouteDecision::BwtCm;
    }
    if opts.dense && text_v2::probe(input).is_some() {
        return RouteDecision::TextV2Lz;
    }
    if is_incompressible_random(input) {
        return RouteDecision::Raw;
    }
    if opts.dense {
        RouteDecision::LzDense
    } else {
        RouteDecision::LzFast
    }
}

/// Fast verified-random detector (zero heap allocation for non-candidates):
/// rejects known compressible magics and checks O(0) entropy, 4-byte repeats,
/// quick LZ match ratio, and phase-invariant sparse cross-repeats.
pub fn is_incompressible_random(input: &[u8]) -> bool {
    if input.len() < 4096 || has_compressed_magic(input) {
        return false;
    }
    let f = extract_features(input);
    if f.entropy_mb <= 7800 || f.unique_bytes < 245 || f.repeat4_hits >= 12 {
        return false;
    }
    let mid = input.len().saturating_sub(16 * 1024) / 2;
    let end = (mid + 16 * 1024).min(input.len());
    let mut h = [0u32; 256];
    byte_hist(&input[mid..end], &mut h);
    let est = estimate_o0_bytes(&h, end - mid);
    est * 100 >= (end - mid) * 98
        && quick_match_permille(&input[mid..end]) < 25
        && !has_sparse_cross_repeat(input)
}

/// Expose the router's automatic decision for callers running codec tournaments.
pub fn probe_route(input: &[u8], user_level: u8) -> RouteDecision {
    let ul = user_level.clamp(1, 22);
    let opts = V7Options::for_level(ul, input.len());
    route_for_level(input, opts, ul)
}

/// Encode `input` with an explicit `PZS\x07` transform choice, returning `None`
/// if that transform declines or fails to shrink the input.
pub fn compress_with_route(
    input: &[u8],
    user_level: u8,
    decision: RouteDecision,
    checksum: bool,
) -> Option<Vec<u8>> {
    let ul = user_level.clamp(1, 22);
    let mut opts = V7Options::for_level(ul, input.len());
    opts.checksum = checksum;
    if matches!(decision, RouteDecision::LzDense) {
        opts.dense = true;
        if opts.level < 15 {
            opts.level = 19;
        }
    }
    let mut flags = if opts.checksum { FrameFlags::HAS_CHECKSUM } else { 0 };
    if opts.dense {
        flags |= FrameFlags::DENSE_HINT;
    }
    let mut out = Vec::with_capacity(64);
    write_header(&mut out, flags, opts.window_log, Some(input.len() as u64));
    let handled = match decision {
        RouteDecision::Raw => {
            let crc = emit_raw_blocks_crc(input, opts.checksum, &mut out);
            if opts.checksum {
                write_footer(&mut out, true, crc);
            }
            return Some(out);
        }
        RouteDecision::Rle => {
            if let Some(b) = is_uniform(input) {
                write_rle_block(&mut out, input.len(), b, true);
                true
            } else {
                false
            }
        }
        RouteDecision::RasterV2 => raster_v2::compress(input, ul)
            .is_some_and(|p| emit_standalone(TransformId::RasterV2, input.len(), &p, &mut out)),
        RouteDecision::Audio => audio::compress(input, ul)
            .is_some_and(|p| emit_standalone(TransformId::Audio, input.len(), &p, &mut out)),
        RouteDecision::TableV2 => table_v2::compress(input, ul)
            .is_some_and(|p| emit_standalone(TransformId::TableV2, input.len(), &p, &mut out)),
        RouteDecision::Records => records::compress(input, ul)
            .is_some_and(|p| emit_standalone(TransformId::Records, input.len(), &p, &mut out)),
        RouteDecision::NumericVec => numeric_vec::compress(input, ul)
            .is_some_and(|p| emit_standalone(TransformId::NumericVec, input.len(), &p, &mut out)),
        RouteDecision::BwtCm => bwt_cm::compress(input, ul)
            .is_some_and(|p| emit_standalone(TransformId::BwtCm, input.len(), &p, &mut out)),
        RouteDecision::BcjLz => {
            if let Some(m) = bcj::probe(input) {
                let fwd = if ul <= 5 && m != 5 {
                    bcj::forward_fast(input, m)
                } else {
                    bcj::forward(input, m)
                };
                if let Some((transformed, meta)) = fwd {
                    emit_wrapped_or_raw(TransformId::BcjLz, m, input, &transformed, &meta, opts, ul, &mut out);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
        RouteDecision::TextV2Lz => {
            if let Some(m) = text_v2::probe(input) {
                if let Some((transformed, meta)) = text_v2::forward(input, m) {
                    emit_wrapped_or_raw(TransformId::TextV2Lz, m, input, &transformed, &meta, opts, ul, &mut out);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
        RouteDecision::LzDense => {
            let mut enc = DenseEncoder::new(opts);
            enc.encode_all(input, &mut out);
            true
        }
        RouteDecision::LzFast => {
            let mut enc = FastEncoder::new(opts);
            enc.encode_all(input, &mut out);
            true
        }
    };
    if !handled {
        return None;
    }
    if opts.checksum {
        write_footer(&mut out, true, crc32c(input));
    }
    Some(out)
}

/// Top-level `PZS\x07` compress API (`level` 1..=22; `1..=6` Fast/Auto, `7..=22` Dense/Ultra).
pub fn compress(input: &[u8], level: u8) -> Vec<u8> {
    compress_with_mode(input, Mode::Level(level.clamp(1, 22)))
}

/// Top-level `PZS\x07` decompress API enforcing `max_output` and verifying the CRC32C checksum.
pub fn decompress(frame: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    decompress_limited(frame, max_output)
}

/// Compresses `input` into a complete self-describing checksummed `PZS\x07` frame.
pub fn compress_with_mode(input: &[u8], mode: Mode) -> Vec<u8> {
    let user_level = match mode {
        Mode::FastAuto => 3,
        Mode::DenseUltra => 9,
        Mode::Level(l) => l.clamp(1, 22),
    };
    compress_inner(input, user_level, true)
}

/// Multi-threaded deterministic `PZS\x07` compression using `FrameFlags::SEGMENTED` when
/// `threads > 1` and `input` spans at least two segments (`4 MiB` fast / `2 MiB` dense).
/// Falls back to single-threaded `compress` with zero framing overhead otherwise.
pub fn compress_mt(input: &[u8], level: u8, threads: usize) -> Vec<u8> {
    let user_level = level.clamp(1, 22);
    let base_seg = if user_level >= 7 { 2 * 1024 * 1024 } else { 4 * 1024 * 1024 };
    if threads <= 1 || input.len() < base_seg * 2 {
        return compress(input, user_level);
    }
    let seg_size = if input.len().div_ceil(base_seg) > MAX_SEGMENTS {
        input.len().div_ceil(MAX_SEGMENTS)
    } else {
        base_seg
    };
    let chunks: Vec<&[u8]> = input.chunks(seg_size).collect();
    let n_segs = chunks.len();
    let workers = threads.min(n_segs);
    let next = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
        (0..n_segs).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            let next_ref = &next;
            let chunks_ref = &chunks;
            let results_ref = &results;
            s.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= n_segs {
                    break;
                }
                let seg = compress_inner(chunks_ref[i], user_level, false);
                *results_ref[i].lock().unwrap() = Some(seg);
            });
        }
    });
    let seg_frames: Vec<Vec<u8>> = results
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("segment encoded"))
        .collect();
    let opts = V7Options::for_level(user_level, input.len());
    let mut flags = FrameFlags::SEGMENTED | FrameFlags::HAS_CHECKSUM;
    if opts.dense {
        flags |= FrameFlags::DENSE_HINT;
    }
    let total_comp: usize = seg_frames.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total_comp + n_segs * 12 + 32);
    write_header(&mut out, flags, opts.window_log, Some(input.len() as u64));
    write_varint(&mut out, n_segs as u64);
    for (ch, sf) in chunks.iter().zip(seg_frames.iter()) {
        write_varint(&mut out, ch.len() as u64);
        write_varint(&mut out, sf.len() as u64);
    }
    for sf in &seg_frames {
        out.extend_from_slice(sf);
    }
    write_footer(&mut out, true, super::checksum::crc32c(input));
    out
}

/// Multi-threaded `PZS\x07` decompression for `FrameFlags::SEGMENTED` frames (verifies outer CRC32C).
/// Delegates transparently to `decompress_limited` for single-segment or `threads <= 1`.
pub fn decompress_mt(frame: &[u8], max_output: usize, threads: usize) -> Result<Vec<u8>, String> {
    if threads <= 1 {
        return decompress_limited(frame, max_output);
    }
    let hdr = parse_header(frame)?;
    let has_crc = hdr.flags & FrameFlags::HAS_CHECKSUM != 0;
    let body_limit = if has_crc {
        frame
            .len()
            .checked_sub(4)
            .filter(|&e| e >= hdr.body_offset)
            .ok_or_else(|| "truncated PZS v7 checksum footer".to_string())?
    } else {
        frame.len()
    };
    if hdr.flags & FrameFlags::SEGMENTED == 0 {
        // Fast multi-core path for single-block `TransformId::BwtCm` frames (e.g. multi-block
        // `bwt_cm` streams or single >=128 KiB blocks with 32 independent inverse-BWT chains).
        let mut pos = hdr.body_offset;
        if let Ok(bhdr) = read_varint(frame, &mut pos) {
            let tid_u8 = (bhdr & 0x0F) as u8;
            let last = (bhdr & 0x10) != 0;
            let csize_u64 = bhdr >> 5;
            if tid_u8 == TransformId::BwtCm as u8 && last {
                if let Ok(csize) = usize::try_from(csize_u64) {
                    if pos.checked_add(csize) == Some(body_limit) {
                        let body = &frame[pos..body_limit];
                        let mut bp = 0usize;
                        if let Ok(raw_len_u64) = read_varint(body, &mut bp) {
                            if let Ok(raw_len) = usize::try_from(raw_len_u64) {
                                if raw_len <= max_output {
                                    if let Some(cs) = hdr.content_size {
                                        if cs != raw_len as u64 {
                                            return Err("PZS v7 content_size mismatch".to_string());
                                        }
                                    }
                                    let decoded = bwt_cm::decompress_mt(&body[bp..], raw_len, threads)?;
                                    if decoded.len() != raw_len {
                                        return Err("transform decoded length mismatch".to_string());
                                    }
                                    if has_crc {
                                        let want = u32::from_le_bytes(
                                            frame[body_limit..body_limit + 4].try_into().unwrap(),
                                        );
                                        let got = crc32c(&decoded);
                                        if got != want {
                                            return Err(format!(
                                                "PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"
                                            ));
                                        }
                                    }
                                    return Ok(decoded);
                                }
                            }
                        }
                    }
                }
            }
        }
        return decompress_limited(frame, max_output);
    }
    let known_total = hdr
        .content_size
        .map(|cs| {
            let t = usize::try_from(cs).map_err(|_| "content_size exceeds usize".to_string())?;
            if t > max_output {
                return Err("PZS v7 content_size exceeds output limit".to_string());
            }
            Ok(t)
        })
        .transpose()?;
    let mut pos = hdr.body_offset;
    let segs = parse_segment_table(frame, &mut pos, body_limit, max_output, known_total)?;
    if segs.len() < 2 {
        return decompress_limited(frame, max_output);
    }
    let mut slices = Vec::with_capacity(segs.len());
    for (rl, cl) in &segs {
        slices.push((*rl, &frame[pos..pos + *cl]));
        pos += *cl;
    }
    let n_segs = slices.len();
    let workers = threads.min(n_segs);
    let next = AtomicUsize::new(0);
    let out_slots: Vec<std::sync::Mutex<Option<Result<Vec<u8>, String>>>> =
        (0..n_segs).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..workers {
            let next_ref = &next;
            let slices_ref = &slices;
            let slots_ref = &out_slots;
            s.spawn(move || loop {
                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                if i >= n_segs {
                    break;
                }
                let (rl, bytes) = slices_ref[i];
                let res = decompress_segment(bytes, rl);
                *slots_ref[i].lock().unwrap() = Some(res);
            });
        }
    });
    let total_raw: usize = segs.iter().map(|&(rl, _)| rl).sum();
    let mut out = Vec::with_capacity(total_raw);
    let mut hasher = super::checksum::Crc32cHasher::new();
    for slot in out_slots {
        let dec = slot.into_inner().unwrap().expect("segment decoded")?;
        if has_crc {
            hasher.update(&dec);
        }
        out.extend_from_slice(&dec);
    }
    if has_crc {
        let want = u32::from_le_bytes(frame[body_limit..body_limit + 4].try_into().unwrap());
        let got = hasher.finish();
        if got != want {
            return Err(format!("PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"));
        }
    }
    Ok(out)
}

/// Decision returned by `route_streaming_chunk` for bounded-memory `V7Encoder`.
pub enum StreamChunkAction {
    Raw,
    Lz,
    Block(TransformId, Vec<u8>),
}

/// Routes one bounded streaming chunk (512 KiB fast / 1 MiB dense, newline-aligned when text)
/// through the same domain transforms and raw bail-out as file mode.
pub fn route_streaming_chunk(
    chunk: &[u8],
    opts: V7Options,
    bcj_mode: &mut Option<u8>,
) -> StreamChunkAction {
    if chunk.len() < 32 {
        return StreamChunkAction::Lz;
    }
    if has_compressed_magic(chunk) {
        let f = extract_features(chunk);
        if f.entropy_mb > 7920 && f.repeat4_hits < 10 {
            let bail = if chunk.len() >= 128 * 1024 {
                let q1 = (chunk.len() / 4).min(chunk.len() - 16 * 1024);
                let q2 = (chunk.len() / 2).min(chunk.len() - 16 * 1024);
                let q3 = (chunk.len() * 3 / 4).min(chunk.len() - 16 * 1024);
                quick_match_permille(&chunk[q1..q1 + 16 * 1024]) < 10
                    && quick_match_permille(&chunk[q2..q2 + 16 * 1024]) < 10
                    && quick_match_permille(&chunk[q3..q3 + 16 * 1024]) < 10
            } else {
                let mid = chunk.len().saturating_sub(16 * 1024) / 2;
                let end = (mid + 16 * 1024).min(chunk.len());
                quick_match_permille(&chunk[mid..end]) < 10
            };
            if bail {
                return StreamChunkAction::Raw;
            }
        }
    }
    let user_level = match opts.level {
        15 => 7,
        17 => 8,
        19 => 9,
        l => l,
    };
    if raster_v2::probe(chunk) {
        if let Some(p) = raster_v2::compress(chunk, user_level) {
            if let Some(b) = pack_standalone(chunk.len(), &p) {
                return StreamChunkAction::Block(TransformId::RasterV2, b);
            }
        }
    }
    if audio::probe(chunk) {
        if let Some(p) = audio::compress(chunk, user_level) {
            if let Some(b) = pack_standalone(chunk.len(), &p) {
                return StreamChunkAction::Block(TransformId::Audio, b);
            }
        }
    }
    if let Some(m) = bcj::probe(chunk) {
        if m != 5 || user_level >= 6 {
            *bcj_mode = Some(m);
        }
    }
    if let Some(m) = *bcj_mode {
        if extract_features(chunk).printable_pct >= 92 {
            *bcj_mode = None;
        } else {
            let fwd = if user_level <= 5 && m != 5 {
                bcj::forward_fast(chunk, m)
            } else {
                bcj::forward(chunk, m)
            };
            if let Some((transformed, meta)) = fwd {
                if let Some(wrapped) = wrap_inner_block(TransformId::BcjLz, m, chunk, &transformed, &meta, opts, user_level) {
                    return StreamChunkAction::Block(TransformId::BcjLz, wrapped);
                }
            }
        }
    }
    if table_v2::probe(chunk) {
        if let Some(p) = table_v2::compress(chunk, user_level) {
            if let Some(b) = pack_standalone(chunk.len(), &p) {
                return StreamChunkAction::Block(TransformId::TableV2, b);
            }
        }
    }
    if records::probe(chunk) {
        if let Some(p) = records::compress(chunk, user_level) {
            if let Some(b) = pack_standalone(chunk.len(), &p) {
                return StreamChunkAction::Block(TransformId::Records, b);
            }
        }
    }
    if opts.dense && opts.level < 19 {
        if let Some(m) = text_v2::probe(chunk) {
            if let Some((transformed, meta)) = text_v2::forward(chunk, m) {
                if transformed.len() <= chunk.len() {
                    if let Some(wrapped) = wrap_inner_block(TransformId::TextV2Lz, m, chunk, &transformed, &meta, opts, user_level) {
                        return StreamChunkAction::Block(TransformId::TextV2Lz, wrapped);
                    }
                }
            }
        }
    }
    if numeric_vec::probe(chunk) {
        if let Some(p) = numeric_vec::compress(chunk, user_level) {
            if let Some(b) = pack_standalone(chunk.len(), &p) {
                // Only pay an LZ-history barrier flush when NumericVec saves >= 12%.
                if b.len() * 100 < chunk.len() * 88 {
                    return StreamChunkAction::Block(TransformId::NumericVec, b);
                }
            }
        }
    }
    if opts.dense && opts.level >= 19 && bwt_cm::probe(chunk) {
        if let Some(p) = bwt_cm::compress(chunk, user_level) {
            if let Some(b) = pack_standalone(chunk.len(), &p) {
                return StreamChunkAction::Block(TransformId::BwtCm, b);
            }
        }
    }
    if opts.dense && opts.level >= 19 {
        if let Some(m) = text_v2::probe(chunk) {
            if let Some((transformed, meta)) = text_v2::forward(chunk, m) {
                if transformed.len() <= chunk.len() {
                    if let Some(wrapped) = wrap_inner_block(TransformId::TextV2Lz, m, chunk, &transformed, &meta, opts, user_level) {
                        return StreamChunkAction::Block(TransformId::TextV2Lz, wrapped);
                    }
                }
            }
        }
    }
    let f = extract_features(chunk);
    if f.entropy_mb > 7800 && f.unique_bytes >= 245 && f.repeat4_hits < 12 {
        let mid = chunk.len().saturating_sub(16 * 1024) / 2;
        let end = (mid + 16 * 1024).min(chunk.len());
        let mut h = [0u32; 256];
        byte_hist(&chunk[mid..end], &mut h);
        let est = estimate_o0_bytes(&h, end - mid);
        if est * 100 >= (end - mid) * 98 && quick_match_permille(&chunk[mid..end]) < 25 {
            return StreamChunkAction::Raw;
        }
    }
    StreamChunkAction::Lz
}

fn pack_standalone(raw_len: usize, payload: &[u8]) -> Option<Vec<u8>> {
    let mut body = Vec::with_capacity(payload.len() + 10);
    write_varint(&mut body, raw_len as u64);
    body.extend_from_slice(payload);
    if body.len() < raw_len { Some(body) } else { None }
}

const INNER_BWT_FLAG: u8 = 0x80;
const BCJ_MODE_WASM_V2: u8 = 5;

fn wrap_inner_block(
    tid: TransformId,
    mode: u8,
    raw: &[u8],
    transformed: &[u8],
    meta: &[u8],
    opts: V7Options,
    user_level: u8,
) -> Option<Vec<u8>> {
    let (inner_mode, inner_t) = encode_transform_inner(tid, mode, transformed, opts, user_level);
    let mut wrapped = Vec::with_capacity(inner_t.len() + meta.len() + 24);
    write_varint(&mut wrapped, raw.len() as u64);
    wrapped.push(inner_mode);
    write_varint(&mut wrapped, meta.len() as u64);
    wrapped.extend_from_slice(meta);
    write_varint(&mut wrapped, inner_t.len() as u64);
    wrapped.extend_from_slice(&inner_t);
    if wrapped.len() + 2 < raw.len() { Some(wrapped) } else { None }
}

fn encode_transform_inner(
    tid: TransformId,
    mode: u8,
    transformed: &[u8],
    opts: V7Options,
    user_level: u8,
) -> (u8, Vec<u8>) {
    if tid == TransformId::BcjLz && mode == BCJ_MODE_WASM_V2 && opts.dense && user_level >= 9 {
        if let Some(bwt_bytes) = bwt_cm::compress(transformed, user_level) {
            let mut bwt_wrapped = Vec::with_capacity(bwt_bytes.len() + 10);
            write_varint(&mut bwt_wrapped, transformed.len() as u64);
            bwt_wrapped.extend_from_slice(&bwt_bytes);
            if bwt_wrapped.len() < transformed.len() {
                let inner_lz = encode_inner_lz(transformed, opts);
                if bwt_wrapped.len() < inner_lz.len() {
                    return (mode | INNER_BWT_FLAG, bwt_wrapped);
                }
                return (mode, inner_lz);
            }
        }
    }
    (mode, encode_inner_lz(transformed, opts))
}

fn compress_inner(input: &[u8], user_level: u8, checksum: bool) -> Vec<u8> {
    let mut opts = V7Options::for_level(user_level, input.len());
    opts.checksum = checksum;
    let mut flags = if opts.checksum { FrameFlags::HAS_CHECKSUM } else { 0 };
    if opts.dense {
        flags |= FrameFlags::DENSE_HINT;
    }

    let decision = route_for_level(input, opts, user_level);
    if decision == RouteDecision::Raw {
        // Single-allocation fused copy + CRC32C (eliminates reallocs and second DRAM pass).
        let n_blocks = input.len().div_ceil(RAW_BLOCK_MAX).max(1);
        let mut raw_out = Vec::with_capacity(input.len() + n_blocks * 8 + 32);
        write_header(&mut raw_out, flags, opts.window_log, Some(input.len() as u64));
        let crc = emit_raw_blocks_crc(input, opts.checksum, &mut raw_out);
        if opts.checksum {
            write_footer(&mut raw_out, true, crc);
        }
        return raw_out;
    }

    let out_cap = if matches!(
        decision,
        RouteDecision::BcjLz
            | RouteDecision::NumericVec
            | RouteDecision::Audio
            | RouteDecision::RasterV2
            | RouteDecision::TableV2
            | RouteDecision::Records
            | RouteDecision::BwtCm
    ) {
        64
    } else {
        input.len().div_ceil(4).min(64 * 1024 * 1024) + 64
    };
    let mut out = Vec::with_capacity(out_cap);
    write_header(&mut out, flags, opts.window_log, Some(input.len() as u64));
    let mut handled = false;

    match decision {
        RouteDecision::Raw => unreachable!(),
        RouteDecision::Rle => {
            if let Some(b) = is_uniform(input) {
                write_rle_block(&mut out, input.len(), b, true);
                handled = true;
            }
        }
        RouteDecision::RasterV2 => {
            if let Some(p) = raster_v2::compress(input, user_level) {
                handled = emit_standalone(TransformId::RasterV2, input.len(), &p, &mut out);
            }
        }
        RouteDecision::Audio => {
            if let Some(p) = audio::compress(input, user_level) {
                handled = emit_standalone(TransformId::Audio, input.len(), &p, &mut out);
            }
        }
        RouteDecision::TableV2 => {
            if let Some(p) = table_v2::compress(input, user_level) {
                if user_level >= 9
                    && input.len() <= 8 * 1024 * 1024
                    && p.len() * 7 >= input.len()
                    && bwt_cm::probe(input)
                {
                    if let Some(bp) = bwt_cm::compress(input, user_level) {
                        if bp.len() < p.len() {
                            handled = emit_standalone(TransformId::BwtCm, input.len(), &bp, &mut out);
                        }
                    }
                }
                if !handled {
                    handled = emit_standalone(TransformId::TableV2, input.len(), &p, &mut out);
                }
            }
        }
        RouteDecision::Records => {
            if let Some(p) = records::compress(input, user_level) {
                handled = emit_standalone(TransformId::Records, input.len(), &p, &mut out);
            }
        }
        RouteDecision::NumericVec => {
            if let Some(p) = numeric_vec::compress(input, user_level) {
                handled = emit_standalone(TransformId::NumericVec, input.len(), &p, &mut out);
            }
        }
        RouteDecision::BcjLz => {
            if let Some(m) = bcj::probe(input) {
                let fwd = if user_level <= 5 && m != 5 {
                    bcj::forward_fast(input, m)
                } else {
                    bcj::forward(input, m)
                };
                if let Some((transformed, meta)) = fwd {
                    emit_wrapped_or_raw(TransformId::BcjLz, m, input, &transformed, &meta, opts, user_level, &mut out);
                    handled = true;
                }
            }
        }
        RouteDecision::TextV2Lz => {
            if let Some(m) = text_v2::probe(input) {
                if let Some((transformed, meta)) = text_v2::forward(input, m) {
                    emit_wrapped_or_raw(TransformId::TextV2Lz, m, input, &transformed, &meta, opts, user_level, &mut out);
                    handled = true;
                }
            }
        }
        RouteDecision::BwtCm => {
            if let Some(p) = bwt_cm::compress(input, user_level) {
                handled = emit_standalone(TransformId::BwtCm, input.len(), &p, &mut out);
            }
        }
        RouteDecision::LzFast | RouteDecision::LzDense => {}
    }

    if !handled {
        if opts.dense {
            // Fall through to BwtCm when table_v2 declined a small/prose CSV (`user_level >= 9`).
            if decision == RouteDecision::TableV2 && user_level >= 9 && bwt_cm::probe(input) {
                if let Some(p) = bwt_cm::compress(input, user_level) {
                    handled = emit_standalone(TransformId::BwtCm, input.len(), &p, &mut out);
                }
            }
            // Check text_v2 if table_v2/records/bwt_cm declined, else raw LzDense.
            if !handled && matches!(decision, RouteDecision::TableV2 | RouteDecision::Records | RouteDecision::BwtCm) {
                if let Some(m) = text_v2::probe(input) {
                    if let Some((transformed, meta)) = text_v2::forward(input, m) {
                        emit_wrapped_or_raw(
                            TransformId::TextV2Lz,
                            m,
                            input,
                            &transformed,
                            &meta,
                            opts,
                            user_level,
                            &mut out,
                        );
                        handled = true;
                    }
                }
            }
            if !handled {
                let mut enc = DenseEncoder::new(opts);
                enc.encode_all(input, &mut out);
            }
        } else {
            let mut enc = FastEncoder::new(opts);
            enc.encode_all(input, &mut out);
        }
    }

    if opts.checksum {
        write_footer(&mut out, true, crc32c(input));
    }
    out
}

fn emit_standalone(tid: TransformId, raw_len: usize, payload: &[u8], out: &mut Vec<u8>) -> bool {
    let mut len_buf = [0u8; 10];
    let mut lp = 0usize;
    let mut v = raw_len as u64;
    while v >= 0x80 {
        len_buf[lp] = (v as u8) | 0x80;
        v >>= 7;
        lp += 1;
    }
    len_buf[lp] = v as u8;
    lp += 1;
    let body_len = lp + payload.len();
    if body_len < raw_len {
        let hdr = ((body_len as u64) << 5) | (1u64 << 4) | (tid as u64);
        out.reserve(body_len + 16);
        write_varint(out, hdr);
        out.extend_from_slice(&len_buf[..lp]);
        out.extend_from_slice(payload);
        true
    } else {
        false
    }
}

fn encode_inner_lz(data: &[u8], opts: V7Options) -> Vec<u8> {
    let inner_opts = V7Options {
        level: opts.level,
        window_log: V7Options::for_level(opts.level, data.len()).window_log.min(opts.window_log),
        checksum: false,
        dense: opts.dense,
    };
    let init_cap = if opts.dense {
        data.len().min(64 * 1024) + 32
    } else {
        data.len().div_ceil(2).min(128 * 1024 * 1024) + 64
    };
    let mut frame = Vec::with_capacity(init_cap);
    write_header(&mut frame, 0, inner_opts.window_log, Some(data.len() as u64));
    encode_lz_blocks(data, inner_opts, &mut frame);
    frame
}

fn encode_lz_blocks(data: &[u8], opts: V7Options, out: &mut Vec<u8>) {
    if opts.dense {
        let mut enc = DenseEncoder::new(opts);
        enc.encode_all(data, out);
    } else {
        let mut enc = FastEncoder::new(opts);
        enc.encode_all(data, out);
    }
}

/// Emits a `BcjLz` / `TextV2Lz` block without double-encoding on verified realworld domains.
/// For large `bcj`/`text_v2` hits (`>= 128 KiB` for text, always for PE/ELF/Mach-O `bcj`),
/// commits in a single pass (falling back to raw blocks only if expansion occurs).
/// For smaller text inputs, compares against raw LZ so tiny repetitive inputs never regress.
fn emit_wrapped_or_raw(
    tid: TransformId,
    mode: u8,
    raw: &[u8],
    transformed: &[u8],
    meta: &[u8],
    opts: V7Options,
    user_level: u8,
    out: &mut Vec<u8>,
) {
    let (inner_mode, inner_t) = encode_transform_inner(tid, mode, transformed, opts, user_level);
    let mut hdr_prefix = Vec::with_capacity(meta.len() + 32);
    write_varint(&mut hdr_prefix, raw.len() as u64);
    hdr_prefix.push(inner_mode);
    write_varint(&mut hdr_prefix, meta.len() as u64);
    hdr_prefix.extend_from_slice(meta);
    write_varint(&mut hdr_prefix, inner_t.len() as u64);
    let body_len = hdr_prefix.len() + inner_t.len();

    let single_pass = matches!(tid, TransformId::BcjLz)
        || (matches!(tid, TransformId::TextV2Lz) && raw.len() >= 128 * 1024 && transformed.len() <= raw.len());
    if single_pass {
        if body_len + 2 < raw.len() {
            let hdr = ((body_len as u64) << 5) | (1u64 << 4) | (tid as u64);
            out.reserve(body_len + 16);
            write_varint(out, hdr);
            out.extend_from_slice(&hdr_prefix);
            out.extend_from_slice(&inner_t);
        } else {
            emit_raw_blocks(raw, out);
        }
        return;
    }

    let mut raw_blocks = Vec::with_capacity(body_len);
    encode_lz_blocks(raw, opts, &mut raw_blocks);

    if body_len + 2 < raw_blocks.len() {
        let hdr = ((body_len as u64) << 5) | (1u64 << 4) | (tid as u64);
        out.reserve(body_len + 16);
        write_varint(out, hdr);
        out.extend_from_slice(&hdr_prefix);
        out.extend_from_slice(&inner_t);
    } else {
        out.extend_from_slice(&raw_blocks);
    }
}

fn emit_raw_blocks(input: &[u8], out: &mut Vec<u8>) {
    let _ = emit_raw_blocks_crc(input, false, out);
}

fn emit_raw_blocks_crc(input: &[u8], with_crc: bool, out: &mut Vec<u8>) -> u32 {
    if input.is_empty() {
        write_raw_block(out, &[], true);
        return 0;
    }
    let mut crc = 0u32;
    let mut off = 0usize;
    while off < input.len() {
        let end = (off + RAW_BLOCK_MAX).min(input.len());
        let slice = &input[off..end];
        let hdr = ((slice.len() as u64) << 5) | if end == input.len() { 0x10 } else { 0 };
        write_varint(out, hdr);
        if with_crc {
            for tile in slice.chunks(64 * 1024) {
                crc = crc32c_update(crc, tile);
                out.extend_from_slice(tile);
            }
        } else {
            out.extend_from_slice(slice);
        }
        off = end;
    }
    crc
}

/// Decodes domain transform blocks (`TransformId` 3..=10) with strict budget & overflow checks.
pub fn decode_transform_block(
    tid: TransformId,
    body: &[u8],
    out: &mut Vec<u8>,
    window: usize,
    budget: usize,
    _fast_dec: &mut FastDecoder,
    _dense_dec: &mut DenseDecoder,
) -> Result<(), String> {
    decode_transform_block_inner(tid, body, out, window, budget)
}

pub(crate) fn decode_transform_block_inner(
    tid: TransformId,
    body: &[u8],
    out: &mut Vec<u8>,
    _window: usize,
    budget: usize,
) -> Result<(), String> {
    let mut bp = 0usize;
    let raw_len = usize::try_from(read_varint(body, &mut bp)?)
        .map_err(|_| "transform raw_len overflow".to_string())?;
    if raw_len > budget {
        return Err("transform block exceeds output budget".to_string());
    }
    let decoded = match tid {
        TransformId::TableV2 => table_v2::decompress(&body[bp..], raw_len)?,
        TransformId::Records => records::decompress(&body[bp..], raw_len)?,
        TransformId::NumericVec => numeric_vec::decompress(&body[bp..], raw_len)?,
        TransformId::RasterV2 => raster_v2::decompress(&body[bp..], raw_len)?,
        TransformId::Audio => audio::decompress(&body[bp..], raw_len)?,
        TransformId::BcjLz | TransformId::TextV2Lz => {
            let mode = *body.get(bp).ok_or_else(|| "truncated transform mode".to_string())?;
            bp += 1;
            let meta_len = usize::try_from(read_varint(body, &mut bp)?)
                .map_err(|_| "transform meta_len overflow".to_string())?;
            let meta_end = bp
                .checked_add(meta_len)
                .filter(|&e| e <= body.len())
                .ok_or_else(|| "truncated transform meta".to_string())?;
            let meta = &body[bp..meta_end];
            bp = meta_end;
            let inner_len = usize::try_from(read_varint(body, &mut bp)?)
                .map_err(|_| "transform inner_len overflow".to_string())?;
            let inner_end = bp
                .checked_add(inner_len)
                .filter(|&e| e == body.len())
                .ok_or_else(|| "truncated transform inner frame".to_string())?;
            let inner = &body[bp..inner_end];
            let inner_cap = raw_len.saturating_mul(2).saturating_add(4096).min(DEFAULT_MAX_OUTPUT);
            let mut transformed = if (mode & INNER_BWT_FLAG) != 0 {
                if tid != TransformId::BcjLz || (mode & !INNER_BWT_FLAG) != BCJ_MODE_WASM_V2 {
                    return Err(format!("invalid bwt-wrapped transform mode {mode:#x}"));
                }
                let mut ip = 0usize;
                let t_len = usize::try_from(read_varint(inner, &mut ip)?)
                    .map_err(|_| "transform bwt len overflow".to_string())?;
                if t_len > inner_cap {
                    return Err("transform bwt len exceeds budget".to_string());
                }
                bwt_cm::decompress(&inner[ip..], t_len)?
            } else {
                decompress_inner_lz(inner, inner_cap)?
            };
            match tid {
                TransformId::BcjLz => {
                    if matches!(mode, 1 | 2 | 4) {
                        if transformed.len() != raw_len {
                            return Err("bcj in-place length mismatch".to_string());
                        }
                        bcj::inverse_in_place(&mut transformed, meta)?;
                        transformed
                    } else {
                        bcj::inverse(&transformed, meta, raw_len)?
                    }
                }
                TransformId::TextV2Lz => text_v2::inverse(&transformed, meta, raw_len)?,
                _ => unreachable!(),
            }
        }
        TransformId::BwtCm => bwt_cm::decompress(&body[bp..], raw_len)?,
        _ => return Err(format!("unexpected transform block {tid:?}")),
    };
    if decoded.len() != raw_len {
        return Err("transform decoded length mismatch".to_string());
    }
    if out.is_empty() {
        *out = decoded;
    } else {
        out.extend_from_slice(&decoded);
    }
    Ok(())
}
