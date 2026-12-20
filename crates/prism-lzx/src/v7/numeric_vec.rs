#![forbid(unsafe_code)]
//! PZS v7 scientific numeric & float array codec (`TransformId::NumericVec`).
//! Auto-detects element width (2, 4, or 8 bytes) via a strict 4 KiB byte-plane entropy drop
//! check (never fires on random/compressed bytes or ASCII text), then encodes each 64 KiB block
//! with the best of raw shuffle, word-delta1, word-delta2, word-XOR, or rotl-1 float-XOR
//! feeding `col_entropy` directly (zero LZ77 overhead).

use super::col_entropy::{self, read_varint, write_varint};

const BLOCK_BYTES: usize = 65536;

const MODE_RAW_SHUFFLE: u8 = 0;
const MODE_DELTA1_SHUFFLE: u8 = 1;
const MODE_DELTA2_SHUFFLE: u8 = 2;
const MODE_XOR_SHUFFLE: u8 = 3;
const MODE_FLOAT_XOR_SHUFFLE: u8 = 4; // rotl(1) aligns IEEE-754 exponent onto a byte boundary
const MODE_ZIG_D1: u8 = 5; // zigzag(delta1) keeps small negative deltas zero in high byte-planes
const MODE_ZIG_D2: u8 = 6; // zigzag(delta2) crushes smooth counters/signals into plane 0

#[inline(always)]
fn zig16(d: u16) -> u16 {
    (((d as i16) << 1) ^ ((d as i16) >> 15)) as u16
}
#[inline(always)]
fn unzig16(z: u16) -> u16 {
    (z >> 1) ^ 0u16.wrapping_sub(z & 1)
}
#[inline(always)]
fn zig32(d: u32) -> u32 {
    (((d as i32) << 1) ^ ((d as i32) >> 31)) as u32
}
#[inline(always)]
fn unzig32(z: u32) -> u32 {
    (z >> 1) ^ 0u32.wrapping_sub(z & 1)
}
#[inline(always)]
fn zig64(d: u64) -> u64 {
    (((d as i64) << 1) ^ ((d as i64) >> 63)) as u64
}
#[inline(always)]
fn unzig64(z: u64) -> u64 {
    (z >> 1) ^ 0u64.wrapping_sub(z & 1)
}

fn has_known_non_array_magic(input: &[u8]) -> bool {
    let h = &input[..input.len().min(12)];
    h.starts_with(b"P5")
        || h.starts_with(b"P6")
        || h.starts_with(b"BM")
        || h.starts_with(b"RIFF")
        || h.starts_with(b"FORM")
        || h.starts_with(b".snd")
        || h.starts_with(b"\x89PNG")
        || h.starts_with(b"\xff\xd8\xff")
        || h.starts_with(b"MZ")
        || h.starts_with(b"\x7fELF")
        || h.starts_with(b"\xcf\xfa\xed\xfe")
        || h.starts_with(b"\xca\xfe\xba\xbe")
        || h.starts_with(b"\x00asm")
        || h.starts_with(b"PK\x03\x04")
        || h.starts_with(b"\x1f\x8b")
        || h.starts_with(b"\x28\xb5\x2f\xfd")
        || h.starts_with(b"PZS")
}

fn entropy_bpb_corrected(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut freq = [0u32; 256];
    for &b in data {
        freq[b as usize] += 1;
    }
    let n = data.len() as f64;
    let inv = 1.0 / n;
    let mut h = 0.0f64;
    let mut uniq = 0usize;
    for &f in &freq {
        if f > 0 {
            uniq += 1;
            let p = f as f64 * inv;
            h -= p * p.log2();
        }
    }
    // Miller-Madow bias correction prevents random bytes on small planes from looking structured.
    let bias = uniq.saturating_sub(1) as f64 / (2.0 * n * core::f64::consts::LN_2);
    (h + bias).min(8.0)
}

/// Returns the best element width (2, 4, or 8 bytes) if byte-plane entropy drops sharply
/// versus raw bytes. Uses at most 4 KiB total and rejects ASCII/random inputs.
fn detect_width(input: &[u8]) -> Option<usize> {
    if input.len() < 1024 || has_known_non_array_magic(input) {
        return None;
    }
    let sample_len = 4096.min(input.len()) & !7;
    if sample_len < 1024 {
        return None;
    }
    let mid = ((input.len() / 2) & !7).min(input.len() - sample_len);
    let sample = &input[mid..mid + sample_len];
    let ascii = sample
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    if ascii * 10 >= sample.len() * 9 {
        return None;
    }

    let h_raw = entropy_bpb_corrected(sample);
    if h_raw < 0.5 {
        return None;
    }
    let mut best_w = 0usize;
    let mut best_gain = 0.75f64;

    for width in [8usize, 4, 2] {
        let count = sample.len() / width;
        let mut h_shuffle = 0.0f64;
        let mut h_delta = 0.0f64;
        let mut h_xor = 0.0f64;
        let mut plane_buf = [0u8; 2048];
        let mut dplane_buf = [0u8; 2048];
        let mut xplane_buf = [0u8; 2048];
        let plane = &mut plane_buf[..count];
        let dplane = &mut dplane_buf[..count];
        let xplane = &mut xplane_buf[..count];
        for p in 0..width {
            let mut prev = 0u8;
            for i in 0..count {
                let b = sample[i * width + p];
                plane[i] = b;
                dplane[i] = b.wrapping_sub(prev);
                xplane[i] = b ^ prev;
                prev = b;
            }
            h_shuffle += entropy_bpb_corrected(plane);
            h_delta += entropy_bpb_corrected(dplane);
            h_xor += entropy_bpb_corrected(xplane);
        }
        let best_h = h_shuffle.min(h_delta).min(h_xor) / width as f64;
        let gain = h_raw - best_h;
        if gain > best_gain {
            best_gain = gain;
            best_w = width;
        }
    }
    (best_w != 0).then_some(best_w)
}

/// Fast O(1) sample probe (<=4 KiB).
pub fn probe(input: &[u8]) -> bool {
    detect_width(input).is_some()
}

fn transform_words_to_planes(src: &[u8], width: usize, mode: u8, planes: &mut [u8]) {
    let count = src.len() / width;
    match (width, mode) {
        (2, MODE_RAW_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at_mut(count);
            for (i, c) in src.chunks_exact(2).enumerate() {
                p0[i] = c[0];
                p1[i] = c[1];
            }
        }
        (2, MODE_DELTA1_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at_mut(count);
            let mut prev = 0u16;
            for (i, c) in src.chunks_exact(2).enumerate() {
                let w = u16::from_le_bytes([c[0], c[1]]);
                let b = w.wrapping_sub(prev).to_le_bytes();
                prev = w;
                p0[i] = b[0];
                p1[i] = b[1];
            }
        }
        (2, MODE_DELTA2_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at_mut(count);
            let (mut prev, mut dprev) = (0u16, 0u16);
            for (i, c) in src.chunks_exact(2).enumerate() {
                let w = u16::from_le_bytes([c[0], c[1]]);
                let d1 = w.wrapping_sub(prev);
                let b = d1.wrapping_sub(dprev).to_le_bytes();
                dprev = d1;
                prev = w;
                p0[i] = b[0];
                p1[i] = b[1];
            }
        }
        (2, MODE_XOR_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at_mut(count);
            let mut prev = 0u16;
            for (i, c) in src.chunks_exact(2).enumerate() {
                let w = u16::from_le_bytes([c[0], c[1]]);
                let b = (w ^ prev).to_le_bytes();
                prev = w;
                p0[i] = b[0];
                p1[i] = b[1];
            }
        }
        (2, MODE_ZIG_D1) => {
            let (p0, p1) = planes[..count * 2].split_at_mut(count);
            let mut prev = 0u16;
            for (i, c) in src.chunks_exact(2).enumerate() {
                let w = u16::from_le_bytes([c[0], c[1]]);
                let b = zig16(w.wrapping_sub(prev)).to_le_bytes();
                prev = w;
                p0[i] = b[0];
                p1[i] = b[1];
            }
        }
        (2, MODE_ZIG_D2) => {
            let (p0, p1) = planes[..count * 2].split_at_mut(count);
            let (mut prev, mut dprev) = (0u16, 0u16);
            for (i, c) in src.chunks_exact(2).enumerate() {
                let w = u16::from_le_bytes([c[0], c[1]]);
                let d1 = w.wrapping_sub(prev);
                let b = zig16(d1.wrapping_sub(dprev)).to_le_bytes();
                dprev = d1;
                prev = w;
                p0[i] = b[0];
                p1[i] = b[1];
            }
        }
        (4, MODE_RAW_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            for (i, c) in src.chunks_exact(4).enumerate() {
                p0[i] = c[0];
                p1[i] = c[1];
                p2[i] = c[2];
                p3[i] = c[3];
            }
        }
        (4, MODE_DELTA1_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let mut prev = 0u32;
            for (i, c) in src.chunks_exact(4).enumerate() {
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let bytes = w.wrapping_sub(prev).to_le_bytes();
                prev = w;
                p0[i] = bytes[0];
                p1[i] = bytes[1];
                p2[i] = bytes[2];
                p3[i] = bytes[3];
            }
        }
        (4, MODE_DELTA2_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let (mut prev, mut dprev) = (0u32, 0u32);
            for (i, c) in src.chunks_exact(4).enumerate() {
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let d1 = w.wrapping_sub(prev);
                let bytes = d1.wrapping_sub(dprev).to_le_bytes();
                dprev = d1;
                prev = w;
                p0[i] = bytes[0];
                p1[i] = bytes[1];
                p2[i] = bytes[2];
                p3[i] = bytes[3];
            }
        }
        (4, MODE_XOR_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let mut prev = 0u32;
            for (i, c) in src.chunks_exact(4).enumerate() {
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let bytes = (w ^ prev).to_le_bytes();
                prev = w;
                p0[i] = bytes[0];
                p1[i] = bytes[1];
                p2[i] = bytes[2];
                p3[i] = bytes[3];
            }
        }
        (4, MODE_FLOAT_XOR_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let mut prev = 0u32;
            for (i, c) in src.chunks_exact(4).enumerate() {
                let r = u32::from_le_bytes([c[0], c[1], c[2], c[3]]).rotate_left(1);
                let bytes = (r ^ prev).to_le_bytes();
                prev = r;
                p0[i] = bytes[0];
                p1[i] = bytes[1];
                p2[i] = bytes[2];
                p3[i] = bytes[3];
            }
        }
        (4, MODE_ZIG_D1) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let mut prev = 0u32;
            for (i, c) in src.chunks_exact(4).enumerate() {
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let bytes = zig32(w.wrapping_sub(prev)).to_le_bytes();
                prev = w;
                p0[i] = bytes[0];
                p1[i] = bytes[1];
                p2[i] = bytes[2];
                p3[i] = bytes[3];
            }
        }
        (4, MODE_ZIG_D2) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let (mut prev, mut dprev) = (0u32, 0u32);
            for (i, c) in src.chunks_exact(4).enumerate() {
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let d1 = w.wrapping_sub(prev);
                let bytes = zig32(d1.wrapping_sub(dprev)).to_le_bytes();
                dprev = d1;
                prev = w;
                p0[i] = bytes[0];
                p1[i] = bytes[1];
                p2[i] = bytes[2];
                p3[i] = bytes[3];
            }
        }
        (8, MODE_RAW_SHUFFLE) => {
            for (i, c) in src.chunks_exact(8).enumerate() {
                for p in 0..8 {
                    planes[p * count + i] = c[p];
                }
            }
        }
        (8, MODE_DELTA1_SHUFFLE) => {
            let mut prev = 0u64;
            for (i, c) in src.chunks_exact(8).enumerate() {
                let w = u64::from_le_bytes(c.try_into().unwrap());
                let bytes = w.wrapping_sub(prev).to_le_bytes();
                prev = w;
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        (8, MODE_DELTA2_SHUFFLE) => {
            let (mut prev, mut dprev) = (0u64, 0u64);
            for (i, c) in src.chunks_exact(8).enumerate() {
                let w = u64::from_le_bytes(c.try_into().unwrap());
                let d1 = w.wrapping_sub(prev);
                let bytes = d1.wrapping_sub(dprev).to_le_bytes();
                dprev = d1;
                prev = w;
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        (8, MODE_XOR_SHUFFLE) => {
            let mut prev = 0u64;
            for (i, c) in src.chunks_exact(8).enumerate() {
                let w = u64::from_le_bytes(c.try_into().unwrap());
                let bytes = (w ^ prev).to_le_bytes();
                prev = w;
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        (8, MODE_FLOAT_XOR_SHUFFLE) => {
            let mut prev = 0u64;
            for (i, c) in src.chunks_exact(8).enumerate() {
                let r = u64::from_le_bytes(c.try_into().unwrap()).rotate_left(1);
                let bytes = (r ^ prev).to_le_bytes();
                prev = r;
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        (8, MODE_ZIG_D1) => {
            let mut prev = 0u64;
            for (i, c) in src.chunks_exact(8).enumerate() {
                let w = u64::from_le_bytes(c.try_into().unwrap());
                let bytes = zig64(w.wrapping_sub(prev)).to_le_bytes();
                prev = w;
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        (8, MODE_ZIG_D2) => {
            let (mut prev, mut dprev) = (0u64, 0u64);
            for (i, c) in src.chunks_exact(8).enumerate() {
                let w = u64::from_le_bytes(c.try_into().unwrap());
                let d1 = w.wrapping_sub(prev);
                let bytes = zig64(d1.wrapping_sub(dprev)).to_le_bytes();
                dprev = d1;
                prev = w;
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        _ => unreachable!(),
    }
}

fn inverse_planes_to_words(planes: &[u8], width: usize, mode: u8, dst: &mut [u8]) {
    let count = dst.len() / width;
    match (width, mode) {
        (2, MODE_RAW_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at(count);
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                c[0] = p0[i];
                c[1] = p1[i];
            }
        }
        (2, MODE_DELTA1_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at(count);
            let mut prev = 0u16;
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                prev = u16::from_le_bytes([p0[i], p1[i]]).wrapping_add(prev);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (2, MODE_DELTA2_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at(count);
            let (mut prev, mut dprev) = (0u16, 0u16);
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                let d1 = u16::from_le_bytes([p0[i], p1[i]]).wrapping_add(dprev);
                let w = d1.wrapping_add(prev);
                dprev = d1;
                prev = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        (2, MODE_XOR_SHUFFLE) => {
            let (p0, p1) = planes[..count * 2].split_at(count);
            let mut prev = 0u16;
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                prev ^= u16::from_le_bytes([p0[i], p1[i]]);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (2, MODE_ZIG_D1) => {
            let (p0, p1) = planes[..count * 2].split_at(count);
            let mut prev = 0u16;
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                prev = unzig16(u16::from_le_bytes([p0[i], p1[i]])).wrapping_add(prev);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (2, MODE_ZIG_D2) => {
            let (p0, p1) = planes[..count * 2].split_at(count);
            let (mut prev, mut dprev) = (0u16, 0u16);
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                let d1 = unzig16(u16::from_le_bytes([p0[i], p1[i]])).wrapping_add(dprev);
                let w = d1.wrapping_add(prev);
                dprev = d1;
                prev = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        (4, MODE_RAW_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                c[0] = p0[i];
                c[1] = p1[i];
                c[2] = p2[i];
                c[3] = p3[i];
            }
        }
        (4, MODE_DELTA1_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let mut prev = 0u32;
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                prev = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]).wrapping_add(prev);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (4, MODE_DELTA2_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let (mut prev, mut dprev) = (0u32, 0u32);
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                let d1 = u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]).wrapping_add(dprev);
                let w = d1.wrapping_add(prev);
                dprev = d1;
                prev = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        (4, MODE_XOR_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let mut prev = 0u32;
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                prev ^= u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (4, MODE_FLOAT_XOR_SHUFFLE) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let mut prev = 0u32;
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                prev ^= u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
                c.copy_from_slice(&prev.rotate_right(1).to_le_bytes());
            }
        }
        (4, MODE_ZIG_D1) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let mut prev = 0u32;
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                prev = unzig32(u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]])).wrapping_add(prev);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (4, MODE_ZIG_D2) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let (mut prev, mut dprev) = (0u32, 0u32);
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                let d1 = unzig32(u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]])).wrapping_add(dprev);
                let w = d1.wrapping_add(prev);
                dprev = d1;
                prev = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        (8, MODE_RAW_SHUFFLE) => {
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                for p in 0..8 {
                    c[p] = planes[p * count + i];
                }
            }
        }
        (8, MODE_DELTA1_SHUFFLE) => {
            let mut prev = 0u64;
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                prev = v.wrapping_add(prev);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (8, MODE_DELTA2_SHUFFLE) => {
            let (mut prev, mut dprev) = (0u64, 0u64);
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                let d1 = v.wrapping_add(dprev);
                let w = d1.wrapping_add(prev);
                dprev = d1;
                prev = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        (8, MODE_XOR_SHUFFLE) => {
            let mut prev = 0u64;
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                prev ^= v;
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (8, MODE_FLOAT_XOR_SHUFFLE) => {
            let mut prev = 0u64;
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                prev ^= v;
                c.copy_from_slice(&prev.rotate_right(1).to_le_bytes());
            }
        }
        (8, MODE_ZIG_D1) => {
            let mut prev = 0u64;
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                prev = unzig64(v).wrapping_add(prev);
                c.copy_from_slice(&prev.to_le_bytes());
            }
        }
        (8, MODE_ZIG_D2) => {
            let (mut prev, mut dprev) = (0u64, 0u64);
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                let d1 = unzig64(v).wrapping_add(dprev);
                let w = d1.wrapping_add(prev);
                dprev = d1;
                prev = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
}

/// Transforms `src` into byte-planes with optional multi-channel element stride (`1, 2, 4, 8`).
/// `stride == 1` dispatches to the fast zero-overhead unrolled loops above.
fn transform_strided(src: &[u8], width: usize, mode: u8, stride: usize, planes: &mut [u8]) {
    if stride == 1 {
        transform_words_to_planes(src, width, mode, planes);
        return;
    }
    let count = src.len() / width;
    let mask = stride - 1;
    match width {
        2 => {
            let (mut p1, mut p2) = ([0u16; 8], [0u16; 8]);
            let (p0, pl1) = planes[..count * 2].split_at_mut(count);
            for (i, c) in src.chunks_exact(2).enumerate() {
                let s = i & mask;
                let w = u16::from_le_bytes([c[0], c[1]]);
                let d1 = w.wrapping_sub(p1[s]);
                let out_w = match mode {
                    MODE_DELTA1_SHUFFLE => d1,
                    MODE_DELTA2_SHUFFLE => d1.wrapping_sub(p2[s]),
                    MODE_XOR_SHUFFLE => w ^ p1[s],
                    MODE_ZIG_D1 => zig16(d1),
                    MODE_ZIG_D2 => zig16(d1.wrapping_sub(p2[s])),
                    _ => w,
                };
                p2[s] = d1;
                p1[s] = w;
                let b = out_w.to_le_bytes();
                p0[i] = b[0];
                pl1[i] = b[1];
            }
        }
        4 => {
            let (mut p1, mut p2) = ([0u32; 8], [0u32; 8]);
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, pl1) = a.split_at_mut(count);
            let (p2p, p3) = b.split_at_mut(count);
            for (i, c) in src.chunks_exact(4).enumerate() {
                let s = i & mask;
                let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let out_w = match mode {
                    MODE_DELTA1_SHUFFLE => { let d = w.wrapping_sub(p1[s]); p1[s] = w; d }
                    MODE_DELTA2_SHUFFLE => {
                        let d1 = w.wrapping_sub(p1[s]);
                        let d2 = d1.wrapping_sub(p2[s]);
                        p2[s] = d1; p1[s] = w; d2
                    }
                    MODE_XOR_SHUFFLE => { let x = w ^ p1[s]; p1[s] = w; x }
                    MODE_ZIG_D1 => { let d = w.wrapping_sub(p1[s]); p1[s] = w; zig32(d) }
                    MODE_ZIG_D2 => {
                        let d1 = w.wrapping_sub(p1[s]);
                        let d2 = d1.wrapping_sub(p2[s]);
                        p2[s] = d1; p1[s] = w; zig32(d2)
                    }
                    MODE_FLOAT_XOR_SHUFFLE => {
                        let r = w.rotate_left(1);
                        let x = r ^ p1[s];
                        p1[s] = r; x
                    }
                    _ => w,
                };
                let bytes = out_w.to_le_bytes();
                p0[i] = bytes[0]; pl1[i] = bytes[1]; p2p[i] = bytes[2]; p3[i] = bytes[3];
            }
        }
        8 => {
            let (mut p1, mut p2) = ([0u64; 8], [0u64; 8]);
            for (i, c) in src.chunks_exact(8).enumerate() {
                let s = i & mask;
                let w = u64::from_le_bytes(c.try_into().unwrap());
                let out_w = match mode {
                    MODE_DELTA1_SHUFFLE => { let d = w.wrapping_sub(p1[s]); p1[s] = w; d }
                    MODE_DELTA2_SHUFFLE => {
                        let d1 = w.wrapping_sub(p1[s]);
                        let d2 = d1.wrapping_sub(p2[s]);
                        p2[s] = d1; p1[s] = w; d2
                    }
                    MODE_XOR_SHUFFLE => { let x = w ^ p1[s]; p1[s] = w; x }
                    MODE_ZIG_D1 => { let d = w.wrapping_sub(p1[s]); p1[s] = w; zig64(d) }
                    MODE_ZIG_D2 => {
                        let d1 = w.wrapping_sub(p1[s]);
                        let d2 = d1.wrapping_sub(p2[s]);
                        p2[s] = d1; p1[s] = w; zig64(d2)
                    }
                    MODE_FLOAT_XOR_SHUFFLE => {
                        let r = w.rotate_left(1);
                        let x = r ^ p1[s];
                        p1[s] = r; x
                    }
                    _ => w,
                };
                let bytes = out_w.to_le_bytes();
                for p in 0..8 {
                    planes[p * count + i] = bytes[p];
                }
            }
        }
        _ => unreachable!(),
    }
}

fn inverse_strided(planes: &[u8], width: usize, mode: u8, stride: usize, dst: &mut [u8]) {
    if stride == 1 {
        inverse_planes_to_words(planes, width, mode, dst);
        return;
    }
    let count = dst.len() / width;
    let mask = stride - 1;
    match width {
        2 => {
            let (mut p1, mut p2) = ([0u16; 8], [0u16; 8]);
            let (p0, pl1) = planes[..count * 2].split_at(count);
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                let s = i & mask;
                let v = u16::from_le_bytes([p0[i], pl1[i]]);
                let w = match mode {
                    MODE_DELTA1_SHUFFLE => v.wrapping_add(p1[s]),
                    MODE_DELTA2_SHUFFLE => v.wrapping_add(p1[s]).wrapping_add(p2[s]),
                    MODE_XOR_SHUFFLE => v ^ p1[s],
                    MODE_ZIG_D1 => unzig16(v).wrapping_add(p1[s]),
                    MODE_ZIG_D2 => unzig16(v).wrapping_add(p1[s]).wrapping_add(p2[s]),
                    _ => v,
                };
                p2[s] = w.wrapping_sub(p1[s]);
                p1[s] = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        4 => {
            let (mut p1, mut p2) = ([0u32; 8], [0u32; 8]);
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, pl1) = a.split_at(count);
            let (p2p, p3) = b.split_at(count);
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                let s = i & mask;
                let v = u32::from_le_bytes([p0[i], pl1[i], p2p[i], p3[i]]);
                let w = match mode {
                    MODE_DELTA1_SHUFFLE => { let w = v.wrapping_add(p1[s]); p1[s] = w; w }
                    MODE_DELTA2_SHUFFLE => {
                        let d1 = v.wrapping_add(p2[s]);
                        let w = d1.wrapping_add(p1[s]);
                        p2[s] = d1; p1[s] = w; w
                    }
                    MODE_XOR_SHUFFLE => { let w = v ^ p1[s]; p1[s] = w; w }
                    MODE_ZIG_D1 => { let w = unzig32(v).wrapping_add(p1[s]); p1[s] = w; w }
                    MODE_ZIG_D2 => {
                        let d1 = unzig32(v).wrapping_add(p2[s]);
                        let w = d1.wrapping_add(p1[s]);
                        p2[s] = d1; p1[s] = w; w
                    }
                    MODE_FLOAT_XOR_SHUFFLE => { let r = v ^ p1[s]; p1[s] = r; r.rotate_right(1) }
                    _ => v,
                };
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        8 => {
            let (mut p1, mut p2) = ([0u64; 8], [0u64; 8]);
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let s = i & mask;
                let v = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                let w = match mode {
                    MODE_DELTA1_SHUFFLE => { let w = v.wrapping_add(p1[s]); p1[s] = w; w }
                    MODE_DELTA2_SHUFFLE => {
                        let d1 = v.wrapping_add(p2[s]);
                        let w = d1.wrapping_add(p1[s]);
                        p2[s] = d1; p1[s] = w; w
                    }
                    MODE_XOR_SHUFFLE => { let w = v ^ p1[s]; p1[s] = w; w }
                    MODE_ZIG_D1 => { let w = unzig64(v).wrapping_add(p1[s]); p1[s] = w; w }
                    MODE_ZIG_D2 => {
                        let d1 = unzig64(v).wrapping_add(p2[s]);
                        let w = d1.wrapping_add(p1[s]);
                        p2[s] = d1; p1[s] = w; w
                    }
                    MODE_FLOAT_XOR_SHUFFLE => { let r = v ^ p1[s]; p1[s] = r; r.rotate_right(1) }
                    _ => v,
                };
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
}

fn score_planes(planes: &[u8], width: usize, fast: bool) -> f64 {
    let count = planes.len() / width;
    let mut sum = 0.0f64;
    for p in 0..width {
        let sl = &planes[p * count..(p + 1) * count];
        if fast {
            let mut freq = [0u32; 256];
            for &b in sl {
                freq[b as usize] += 1;
            }
            let mut sq = 0u64;
            for &f in &freq {
                sq += (f as u64) * (f as u64);
            }
            sum -= sq as f64;
        } else {
            sum += entropy_bpb_corrected(sl);
        }
    }
    sum
}

pub fn compress(input: &[u8], level: u8) -> Option<Vec<u8>> {
    let width = detect_width(input)?;
    let n_elems = input.len() / width;
    let body_len = n_elems * width;
    let tail = &input[body_len..];

    let elems_per_block = BLOCK_BYTES / width;
    let mut out = Vec::with_capacity(input.len() / 2 + 64);
    out.push(width as u8);
    write_varint(&mut out, tail.len() as u64);
    out.extend_from_slice(tail);

    let modes: &[u8] = if width == 2 {
        if level >= 5 {
            &[MODE_RAW_SHUFFLE, MODE_DELTA1_SHUFFLE, MODE_DELTA2_SHUFFLE, MODE_XOR_SHUFFLE, MODE_ZIG_D1, MODE_ZIG_D2]
        } else {
            &[MODE_RAW_SHUFFLE, MODE_XOR_SHUFFLE, MODE_ZIG_D1, MODE_ZIG_D2]
        }
    } else if level >= 5 {
        &[
            MODE_RAW_SHUFFLE,
            MODE_DELTA1_SHUFFLE,
            MODE_DELTA2_SHUFFLE,
            MODE_XOR_SHUFFLE,
            MODE_FLOAT_XOR_SHUFFLE,
            MODE_ZIG_D1,
            MODE_ZIG_D2,
        ]
    } else {
        &[MODE_RAW_SHUFFLE, MODE_XOR_SHUFFLE, MODE_ZIG_D1, MODE_ZIG_D2]
    };

    // If raw words repeat frequently across a 128 KiB window (e.g. quantized multi-channel floats),
    // full-word LZ beats byte-plane entropy when byte-planes compress poorly (>50% of raw).
    let raw_dup_rate = if input.len() >= 16_384 && width >= 4 {
        let win = input.len().min(131_072) / width * width;
        let tab_len = 4096usize;
        let mut seen = [u64::MAX; 4096];
        let mut dups = 0usize;
        let mut total_w = 0usize;
        for c in input[..win].chunks_exact(width) {
            let w = if width == 8 {
                u64::from_le_bytes(c.try_into().unwrap())
            } else {
                u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64
            };
            let h = ((w.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 52) as usize & (tab_len - 1);
            if seen[h] == w {
                dups += 1;
            } else {
                seen[h] = w;
            }
            total_w += 1;
        }
        dups as f64 / total_w.max(1) as f64
    } else {
        0.0
    };

    let mut sc = col_entropy::Scratch::new();
    let mut planes = vec![0u8; BLOCK_BYTES];
    let mut block_enc = Vec::with_capacity(BLOCK_BYTES + 64);
    // Probe interleaved channel stride (1, 2, 4, 8) once on the first block (re-probe on later blocks at L5+).
    let mut cached_stride_idx: Option<usize> = None;
    let strides = [1usize, 2, 4, 8];
    let mut offset = 0usize;
    while offset < body_len {
        let chunk_elems = elems_per_block.min((body_len - offset) / width);
        let chunk_len = chunk_elems * width;
        let src = &input[offset..offset + chunk_len];
        let pbuf = &mut planes[..chunk_len];

        let probe_len = (chunk_elems.min(4096 / width)) * width;
        let mut best_mode = MODE_RAW_SHUFFLE;
        let mut best_sidx = cached_stride_idx.unwrap_or(0);
        let mut best_score = f64::MAX;
        if cached_stride_idx.is_none() || level >= 5 {
            for (sidx, &stride) in strides.iter().enumerate() {
                if stride > 1 && chunk_elems < stride * 8 {
                    continue;
                }
                for &m in modes {
                    if m == MODE_RAW_SHUFFLE && sidx > 0 {
                        continue;
                    }
                    transform_strided(&src[..probe_len], width, m, stride, &mut pbuf[..probe_len]);
                    let sc_val = score_planes(&pbuf[..probe_len], width, level < 5);
                    if sc_val < best_score {
                        best_score = sc_val;
                        best_mode = m;
                        best_sidx = sidx;
                    }
                }
            }
            if cached_stride_idx.is_none() {
                cached_stride_idx = Some(best_sidx);
            }
        } else {
            let stride = strides[best_sidx];
            for &m in modes {
                transform_strided(&src[..probe_len], width, m, stride, &mut pbuf[..probe_len]);
                let sc_val = score_planes(&pbuf[..probe_len], width, true);
                if sc_val < best_score {
                    best_score = sc_val;
                    best_mode = m;
                }
            }
        }
        let best_stride = strides[best_sidx];
        transform_strided(src, width, best_mode, best_stride, pbuf);

        block_enc.clear();
        for p in 0..width {
            let plane = &pbuf[p * chunk_elems..(p + 1) * chunk_elems];
            let plane_allow_lz = level >= 5 || best_mode == MODE_RAW_SHUFFLE || best_sidx > 0;
            col_entropy::write_block_scratch(
                &mut block_enc,
                plane,
                plane_allow_lz,
                level >= 5,
                &mut sc,
            );
        }
        // Early bail-out to outer LZ when byte-plane coding compresses poorly vs raw repeating words.
        if offset == 0 && raw_dup_rate >= 0.08 && block_enc.len() * 2 > chunk_len {
            return None;
        }
        if block_enc.len() + 1 < chunk_len {
            out.push(((best_sidx as u8) << 5) | best_mode);
            out.extend_from_slice(&block_enc);
        } else {
            out.push(0xFF); // raw uncompressed block fallback
            out.extend_from_slice(src);
        }
        offset += chunk_len;
    }

    (out.len() < input.len()).then_some(out)
}

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 0usize;
    let width = *payload.get(pos).ok_or_else(|| "truncated numeric width".to_string())? as usize;
    pos += 1;
    if !matches!(width, 2 | 4 | 8) {
        return Err("invalid numeric width".to_string());
    }
    let tail_len = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "tail len overflow".to_string())?;
    if tail_len >= width || tail_len > expected_len {
        return Err("invalid numeric tail len".to_string());
    }
    let tend = pos.checked_add(tail_len).ok_or_else(|| "tail overflow".to_string())?;
    let tail = payload.get(pos..tend).ok_or_else(|| "truncated numeric tail".to_string())?;
    pos = tend;

    let body_len = expected_len - tail_len;
    if body_len % width != 0 {
        return Err("numeric body not aligned".to_string());
    }
    let elems_per_block = BLOCK_BYTES / width;
    let mut out = vec![0u8; expected_len];
    let mut planes = Vec::with_capacity(BLOCK_BYTES);

    let mut offset = 0usize;
    while offset < body_len {
        let chunk_elems = elems_per_block.min((body_len - offset) / width);
        let chunk_len = chunk_elems * width;
        let mode = *payload.get(pos).ok_or_else(|| "truncated numeric mode".to_string())?;
        pos += 1;
        if mode == 0xFF {
            let end = pos.checked_add(chunk_len).ok_or_else(|| "raw block overflow".to_string())?;
            let raw = payload.get(pos..end).ok_or_else(|| "truncated raw block".to_string())?;
            out[offset..offset + chunk_len].copy_from_slice(raw);
            pos = end;
        } else {
            let sidx = (mode >> 5) as usize;
            let base_mode = mode & 0x1F;
            if sidx > 3 || base_mode > MODE_ZIG_D2 || (width == 2 && base_mode == MODE_FLOAT_XOR_SHUFFLE) {
                return Err("invalid numeric block mode".to_string());
            }
            let stride = 1usize << sidx;
            planes.clear();
            for _ in 0..width {
                col_entropy::read_block_into(payload, &mut pos, chunk_elems, &mut planes)?;
            }
            inverse_strided(&planes, width, base_mode, stride, &mut out[offset..offset + chunk_len]);
        }
        offset += chunk_len;
    }
    if pos != payload.len() {
        return Err("trailing bytes in numeric_vec frame".to_string());
    }
    out[body_len..].copy_from_slice(tail);
    Ok(out)
}
