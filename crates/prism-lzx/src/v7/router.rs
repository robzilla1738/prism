//! O(1) feature-sampling router (zero user hints) and top-level `PZS\x07`
//! compress/decompress dispatch across all domain codecs (`TransformId` 0..=9, 15).
//!
//! Every top-level frame emitted by `compress` / `compress_with_mode` carries an
//! outer Castagnoli CRC32C checksum covering the decoded output of every transform.

use super::checksum::crc32c;
use super::dense::{DenseDecoder, DenseEncoder};
use super::entropy::{byte_hist, estimate_o0_bytes};
use super::fast::{FastDecoder, FastEncoder};
use super::frame::{
    decompress_inner_lz, decompress_limited, is_uniform, read_varint, write_block, write_footer,
    write_header, write_raw_block, write_rle_block, write_varint, FrameFlags, DEFAULT_MAX_OUTPUT,
    RAW_BLOCK_MAX, TransformId, V7Options,
};
use super::match_finder::quick_match_permille;
use super::{audio, bcj, numeric_vec, raster_v2, records, table_v2, text_v2};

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
    if input.len() < 32 {
        return RouteDecision::Raw;
    }
    if input.len() <= 4096 && is_uniform(input).is_some() {
        return RouteDecision::Rle;
    }
    if has_compressed_magic(input) {
        let f = extract_features(input);
        if f.entropy_mb > 7600 && f.repeat4_hits < 24 {
            let mid = input.len().saturating_sub(16 * 1024) / 2;
            let end = (mid + 16 * 1024).min(input.len());
            if quick_match_permille(&input[mid..end]) < 40 {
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
    if bcj::probe(input).is_some() {
        return RouteDecision::BcjLz;
    }
    if table_v2::probe(input) {
        return RouteDecision::TableV2;
    }
    if records::probe(input) {
        return RouteDecision::Records;
    }
    if opts.dense && text_v2::probe(input).is_some() {
        return RouteDecision::TextV2Lz;
    }
    if numeric_vec::probe(input) {
        return RouteDecision::NumericVec;
    }
    let f = extract_features(input);
    if f.entropy_mb > 7800 && f.unique_bytes >= 245 && f.repeat4_hits < 12 {
        let mid = input.len().saturating_sub(16 * 1024) / 2;
        let end = (mid + 16 * 1024).min(input.len());
        let mut h = [0u32; 256];
        byte_hist(&input[mid..end], &mut h);
        let est = estimate_o0_bytes(&h, end - mid);
        if est * 100 >= (end - mid) * 98 && quick_match_permille(&input[mid..end]) < 25 {
            return RouteDecision::Raw;
        }
    }
    if opts.dense {
        RouteDecision::LzDense
    } else {
        RouteDecision::LzFast
    }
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
    let opts = V7Options::for_level(user_level, input.len());
    let mut flags = if opts.checksum { FrameFlags::HAS_CHECKSUM } else { 0 };
    if opts.dense {
        flags |= FrameFlags::DENSE_HINT;
    }

    let mut out = Vec::with_capacity(input.len().min(64 * 1024) + 64);
    write_header(&mut out, flags, opts.window_log, Some(input.len() as u64));

    let decision = route(input, opts);
    let mut handled = false;

    match decision {
        RouteDecision::Raw => {
            emit_raw_blocks(input, &mut out);
            handled = true;
        }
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
                handled = emit_standalone(TransformId::TableV2, input.len(), &p, &mut out);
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
                if let Some((transformed, meta)) = bcj::forward(input, m) {
                    emit_wrapped_or_raw(TransformId::BcjLz, m, input, &transformed, &meta, opts, &mut out);
                    handled = true;
                }
            }
        }
        RouteDecision::TextV2Lz => {
            if let Some(m) = text_v2::probe(input) {
                if let Some((transformed, meta)) = text_v2::forward(input, m) {
                    emit_wrapped_or_raw(TransformId::TextV2Lz, m, input, &transformed, &meta, opts, &mut out);
                    handled = true;
                }
            }
        }
        RouteDecision::LzFast | RouteDecision::LzDense => {}
    }

    if !handled {
        if opts.dense {
            // Check text_v2 if table_v2/records declined, else raw LzDense.
            if matches!(decision, RouteDecision::TableV2 | RouteDecision::Records) {
                if let Some(m) = text_v2::probe(input) {
                    if let Some((transformed, meta)) = text_v2::forward(input, m) {
                        emit_wrapped_or_raw(
                            TransformId::TextV2Lz,
                            m,
                            input,
                            &transformed,
                            &meta,
                            opts,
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
    let mut body = Vec::with_capacity(payload.len() + 10);
    write_varint(&mut body, raw_len as u64);
    body.extend_from_slice(payload);
    if body.len() < raw_len {
        write_block(out, tid, true, &body);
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
    let mut frame = Vec::with_capacity(data.len().min(64 * 1024) + 32);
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
    out: &mut Vec<u8>,
) {
    let inner_t = encode_inner_lz(transformed, opts);
    let mut wrapped = Vec::with_capacity(inner_t.len() + meta.len() + 24);
    write_varint(&mut wrapped, raw.len() as u64);
    wrapped.push(mode);
    write_varint(&mut wrapped, meta.len() as u64);
    wrapped.extend_from_slice(meta);
    write_varint(&mut wrapped, inner_t.len() as u64);
    wrapped.extend_from_slice(&inner_t);

    let single_pass = matches!(tid, TransformId::BcjLz)
        || (matches!(tid, TransformId::TextV2Lz) && raw.len() >= 128 * 1024 && transformed.len() <= raw.len());
    if single_pass {
        if wrapped.len() + 2 < raw.len() {
            write_block(out, tid, true, &wrapped);
        } else {
            emit_raw_blocks(raw, out);
        }
        return;
    }

    let mut raw_blocks = Vec::with_capacity(wrapped.len());
    encode_lz_blocks(raw, opts, &mut raw_blocks);

    if wrapped.len() + 2 < raw_blocks.len() {
        write_block(out, tid, true, &wrapped);
    } else {
        out.extend_from_slice(&raw_blocks);
    }
}

fn emit_raw_blocks(input: &[u8], out: &mut Vec<u8>) {
    if input.is_empty() {
        write_raw_block(out, &[], true);
        return;
    }
    let mut off = 0usize;
    while off < input.len() {
        let end = (off + RAW_BLOCK_MAX).min(input.len());
        write_raw_block(out, &input[off..end], end == input.len());
        off = end;
    }
}

/// Decodes domain transform blocks (`TransformId` 3..=9) with strict budget & overflow checks.
pub fn decode_transform_block(
    tid: TransformId,
    body: &[u8],
    out: &mut Vec<u8>,
    _window: usize,
    budget: usize,
    _fast_dec: &mut FastDecoder,
    _dense_dec: &mut DenseDecoder,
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
            let _mode = *body.get(bp).ok_or_else(|| "truncated transform mode".to_string())?;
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
            let transformed = decompress_inner_lz(inner, inner_cap)?;
            match tid {
                TransformId::BcjLz => bcj::inverse(&transformed, meta, raw_len)?,
                TransformId::TextV2Lz => text_v2::inverse(&transformed, meta, raw_len)?,
                _ => unreachable!(),
            }
        }
        _ => return Err(format!("unexpected transform block {tid:?}")),
    };
    if decoded.len() != raw_len {
        return Err("transform decoded length mismatch".to_string());
    }
    out.extend_from_slice(&decoded);
    Ok(())
}
