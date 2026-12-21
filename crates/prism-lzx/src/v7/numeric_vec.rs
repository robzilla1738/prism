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
const MODE_FLOAT_P2_OSUB: u8 = 7; // pure-integer order-preserving float delta2 + zigzag (zero FP ops!)

const FMT_ALP_F32: u8 = 0x84; // bit-exact ALP decimal-origin float32 stream
const FMT_ALP_F64: u8 = 0x88; // bit-exact ALP decimal-origin float64 stream
const FMT_FITS_BE: u8 = 0x8C; // bit-exact FITS container with big-endian byte-plane spans
const FMT_TENSOR: u8 = 0x90;  // bit-exact ML tensor / safetensors / npy stream (`tensor.rs`)

const POW10_F64: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];
const INV10_F64: [f64; 16] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15,
];
const POW10_F32: [f32; 8] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7];
const INV10_F32: [f32; 8] = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];

#[inline(always)]
fn ord32(u: u32) -> u32 {
    if (u & 0x8000_0000) == 0 { u ^ 0x8000_0000 } else { !u }
}
#[inline(always)]
fn unord32(o: u32) -> u32 {
    if (o & 0x8000_0000) != 0 { o ^ 0x8000_0000 } else { !o }
}
#[inline(always)]
fn ord64(u: u64) -> u64 {
    if (u & 0x8000_0000_0000_0000) == 0 { u ^ 0x8000_0000_0000_0000 } else { !u }
}
#[inline(always)]
fn unord64(o: u64) -> u64 {
    if (o & 0x8000_0000_0000_0000) != 0 { o ^ 0x8000_0000_0000_0000 } else { !o }
}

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

fn sample_is_ascii(sample: &[u8]) -> bool {
    let ascii = sample
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    ascii * 10 >= sample.len() * 9
}

fn best_width_on_sample(sample: &[u8]) -> Option<usize> {
    if sample_is_ascii(sample) {
        return None;
    }
    let h_raw = entropy_bpb_corrected(sample);
    if h_raw < 0.5 {
        return None;
    }
    // Compare against 1-byte delta too so smooth 8-bit image pixels (e.g. CIFAR-10)
    // do not masquerade as 2-byte numeric arrays.
    let mut d1_raw = [0u8; 4096];
    let n_raw = sample.len().min(d1_raw.len());
    let mut prev_r = 0u8;
    for i in 0..n_raw {
        let b = sample[i];
        d1_raw[i] = b.wrapping_sub(prev_r);
        prev_r = b;
    }
    let h_base = h_raw.min(entropy_bpb_corrected(&d1_raw[..n_raw]));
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
        let gain = h_base - best_h;
        if gain > best_gain {
            best_gain = gain;
            best_w = width;
        }
    }
    (best_w != 0).then_some(best_w)
}

/// Returns the best element width (2, 4, or 8 bytes) if byte-plane entropy drops sharply
/// versus raw bytes. For inputs >=64 KiB, requires consistent width across 1/4, 1/2, and 3/4
/// samples so heterogeneous archives/tarballs never false-positive.
fn detect_width(input: &[u8]) -> Option<usize> {
    if input.len() < 1024 || has_known_non_array_magic(input) {
        return None;
    }
    let sample_len = 4096.min(input.len()) & !7;
    if sample_len < 1024 {
        return None;
    }
    let mid = ((input.len() / 2) & !7).min(input.len() - sample_len);
    let w_mid = best_width_on_sample(&input[mid..mid + sample_len])?;
    if input.len() >= 65_536 {
        let q1 = ((input.len() / 4) & !7).min(input.len() - sample_len);
        let q3 = ((input.len() * 3 / 4) & !7).min(input.len() - sample_len);
        if best_width_on_sample(&input[q1..q1 + sample_len]) != Some(w_mid)
            || best_width_on_sample(&input[q3..q3 + sample_len]) != Some(w_mid)
        {
            return None;
        }
    }
    Some(w_mid)
}

/// Fast O(1) sample probe (<=8 KiB).
#[inline]
fn is_known_container(input: &[u8]) -> bool {
    if input.starts_with(b"SQLite format 3\0") {
        return true;
    }
    if input.len() >= 12 && input.starts_with(b"PAR1") && input.ends_with(b"PAR1") {
        return true;
    }
    if input.starts_with(b"II*\0") || input.starts_with(b"MM\0*") {
        return true;
    }
    if input.starts_with(b"\x89HDF\r\n\x1a\n") {
        return true;
    }
    false
}

/// Parses FITS 2880-byte HDU headers to locate contiguous big-endian numeric spans.
/// Skips `ZIMAGE=T` compressed tile tables and returns `None` when no numeric spans exist.
fn parse_fits_spans(input: &[u8]) -> Option<Vec<(usize, usize, u8)>> {
    if input.len() < 5760 || !input.starts_with(b"SIMPLE  = ") {
        return None;
    }
    let mut spans = Vec::new();
    let mut pos = 0usize;
    let n = input.len();
    while pos + 2880 <= n {
        let blk = &input[pos..pos + 2880];
        if !blk.starts_with(b"SIMPLE  =") && !blk.starts_with(b"XTENSION=") {
            break;
        }
        let mut bitpix: i64 = 0;
        let mut naxis: usize = 0;
        let mut dims = [0usize; 16];
        let mut pcount: usize = 0;
        let mut gcount: usize = 1;
        let mut is_bintable = false;
        let mut is_zimage = false;
        let mut tfields: usize = 0;
        let mut tforms: [Option<(usize, u8)>; 64] = [None; 64];
        let mut found_end = false;

        while pos + 2880 <= n {
            let hb = &input[pos..pos + 2880];
            pos += 2880;
            for card in hb.chunks_exact(80) {
                if card.starts_with(b"END ") {
                    found_end = true;
                    break;
                }
                if card[8] != b'=' {
                    continue;
                }
                let key = card[..8].trim_ascii();
                let val_raw = &card[10..];
                let val_end = val_raw.iter().position(|&b| b == b'/').unwrap_or(val_raw.len());
                let val = val_raw[..val_end].trim_ascii();
                let val = val.strip_prefix(b"'").and_then(|v| v.strip_suffix(b"'")).unwrap_or(val).trim_ascii();
                let parse_i = |b: &[u8]| std::str::from_utf8(b).ok()?.parse::<i64>().ok();
                if key == b"BITPIX" {
                    bitpix = parse_i(val)?;
                } else if key == b"NAXIS" {
                    naxis = usize::try_from(parse_i(val)?).ok()?;
                    if naxis > 16 {
                        return None;
                    }
                } else if key.starts_with(b"NAXIS") {
                    if let Ok(idx) = std::str::from_utf8(&key[5..]).unwrap_or("").parse::<usize>() {
                        if (1..=16).contains(&idx) {
                            dims[idx - 1] = usize::try_from(parse_i(val)?).ok()?;
                        }
                    }
                } else if key == b"PCOUNT" {
                    pcount = usize::try_from(parse_i(val)?).ok()?;
                } else if key == b"GCOUNT" {
                    gcount = usize::try_from(parse_i(val)?).ok()?;
                } else if key == b"XTENSION" {
                    is_bintable = val == b"BINTABLE";
                } else if key == b"ZIMAGE" {
                    is_zimage = val == b"T";
                } else if key == b"TFIELDS" {
                    tfields = usize::try_from(parse_i(val)?).ok()?;
                } else if key.starts_with(b"TFORM") {
                    if let Ok(fi) = std::str::from_utf8(&key[5..]).unwrap_or("").parse::<usize>() {
                        if (1..=64).contains(&fi) && !val.is_empty() {
                            let code = *val.last().unwrap();
                            let rep = if val.len() == 1 {
                                1usize
                            } else {
                                std::str::from_utf8(&val[..val.len() - 1]).ok()?.parse::<usize>().ok()?
                            };
                            let w = match code {
                                b'E' | b'J' => 4u8,
                                b'D' | b'K' => 8u8,
                                b'I' => 2u8,
                                _ => 0u8,
                            };
                            if w > 0 {
                                tforms[fi - 1] = Some((rep, w));
                            }
                        }
                    }
                }
            }
            if found_end {
                break;
            }
        }
        if !found_end {
            return None;
        }
        if naxis == 0 || dims[..naxis].contains(&0) {
            continue;
        }
        let mut elem_cnt = 1usize;
        for &d in &dims[..naxis] {
            elem_cnt = elem_cnt.checked_mul(d)?;
        }
        let bp_bytes = usize::try_from(bitpix.unsigned_abs() / 8).ok()?;
        let raw_sz = gcount.checked_mul(pcount.checked_add(elem_cnt)?)?.checked_mul(bp_bytes)?;
        let padded = raw_sz.checked_add(2879)? / 2880 * 2880;
        let dstart = pos;
        let dend = dstart.checked_add(padded)?.min(n);
        if is_bintable && !is_zimage && raw_sz >= 512 && naxis == 2 && dims[1] == 1 && (1..=64).contains(&tfields) {
            let mut fpos = dstart;
            let raw_end = dstart.checked_add(raw_sz)?.min(n);
            for fi in 0..tfields {
                let Some((rep, w)) = tforms[fi] else { break; };
                let Some(flen) = rep.checked_mul(w as usize) else { break; };
                if flen >= 256 && fpos.checked_add(flen).is_some_and(|e| e <= raw_end) && spans.len() < 1024 {
                    spans.push((fpos, fpos + flen, w));
                }
                fpos = fpos.checked_add(flen)?;
            }
        } else if !is_bintable && matches!(bitpix.abs(), 16 | 32 | 64) && raw_sz >= 512 && dstart + raw_sz <= n && spans.len() < 1024 {
            spans.push((dstart, dstart + raw_sz, bp_bytes as u8));
        }
        pos = dend;
    }
    (!spans.is_empty()).then_some(spans)
}

fn try_compress_fits_be(input: &[u8], level: u8) -> Option<Vec<u8>> {
    let spans = parse_fits_spans(input)?;
    let mut sc = col_entropy::Scratch::new();
    let mut out = Vec::with_capacity(input.len() / 2 + 64);
    let mut blob = Vec::new();
    let mut plane = Vec::new();
    out.push(FMT_FITS_BE);
    write_varint(&mut out, spans.len() as u64);
    for &(s, e, w) in &spans {
        write_varint(&mut out, s as u64);
        write_varint(&mut out, e as u64);
        out.push(w);
    }
    let write_blob = |data: &[u8], sc: &mut col_entropy::Scratch, blob: &mut Vec<u8>, out: &mut Vec<u8>| {
        blob.clear();
        col_entropy::encode_bytes_scratch(data, true, level >= 5, sc, blob);
        write_varint(out, blob.len() as u64);
        out.extend_from_slice(blob);
    };
    let mut cursor = 0usize;
    for &(s, e, w) in &spans {
        write_blob(&input[cursor..s], &mut sc, &mut blob, &mut out);
        let ws = w as usize;
        let seg = &input[s..e];
        let cnt = seg.len() / ws;
        plane.resize(cnt, 0);
        for l in 0..ws {
            for i in 0..cnt {
                plane[i] = seg[i * ws + l];
            }
            write_blob(&plane[..cnt], &mut sc, &mut blob, &mut out);
        }
        cursor = e;
    }
    write_blob(&input[cursor..], &mut sc, &mut blob, &mut out);
    (out.len() < input.len()).then_some(out)
}

fn decompress_fits_be(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 1usize; // skip FMT_FITS_BE
    let n_spans = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "fits spans overflow".to_string())?;
    if n_spans == 0 || n_spans > 1024 {
        return Err("invalid fits span count".to_string());
    }
    let mut spans = Vec::with_capacity(n_spans);
    let mut prev_end = 0usize;
    for _ in 0..n_spans {
        let s = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "fits s overflow".to_string())?;
        let e = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "fits e overflow".to_string())?;
        let w = *payload.get(pos).ok_or_else(|| "truncated fits width".to_string())?;
        pos += 1;
        if !matches!(w, 2 | 4 | 8) || s < prev_end || s >= e || e > expected_len || (e - s) % (w as usize) != 0 {
            return Err("invalid fits span bounds".to_string());
        }
        spans.push((s, e, w as usize));
        prev_end = e;
    }
    let read_blob = |src: &[u8], pos: &mut usize, raw_len: usize| -> Result<Vec<u8>, String> {
        let blen = usize::try_from(read_varint(src, pos)?).map_err(|_| "fits blob overflow".to_string())?;
        let end = pos.checked_add(blen).ok_or_else(|| "fits blob overflow".to_string())?;
        let sl = src.get(*pos..end).ok_or_else(|| "truncated fits blob".to_string())?;
        *pos = end;
        col_entropy::decode_blob(sl, raw_len)
    };
    let mut out = vec![0u8; expected_len];
    let mut cursor = 0usize;
    for (s, e, ws) in spans {
        let gap = read_blob(payload, &mut pos, s - cursor)?;
        out[cursor..s].copy_from_slice(&gap);
        let cnt = (e - s) / ws;
        for l in 0..ws {
            let pl = read_blob(payload, &mut pos, cnt)?;
            for i in 0..cnt {
                out[s + i * ws + l] = pl[i];
            }
        }
        cursor = e;
    }
    let tail = read_blob(payload, &mut pos, expected_len - cursor)?;
    out[cursor..expected_len].copy_from_slice(&tail);
    if pos != payload.len() {
        return Err("trailing bytes in fits_be frame".to_string());
    }
    Ok(out)
}

pub fn probe(input: &[u8]) -> bool {
    if input.starts_with(b"SIMPLE  = ") {
        return parse_fits_spans(input).is_some();
    }
    if is_known_container(input) {
        return false;
    }
    detect_alp(input).is_some() || super::tensor::probe(input) || detect_width(input).is_some()
}

fn detect_alp_on_sample(sample: &[u8]) -> Option<(usize, usize, [u8; 8], u8)> {
    if sample_is_ascii(sample) {
        return None;
    }
    // Try f64 first (higher payoff: 8 -> ~0.8 B/sample), then f32.
    for width in [8usize, 4usize] {
        let count = sample.len() / width;
        // Skip all-zero/constant buffers (handled faster by LZ or byte-plane RLE).
        let mut uniq_words = 0usize;
        let first_w = if width == 8 {
            u64::from_le_bytes(sample[..8].try_into().unwrap())
        } else {
            u32::from_le_bytes(sample[..4].try_into().unwrap()) as u64
        };
        let mut seen_same = true;
        for c in sample.chunks_exact(width) {
            let w = if width == 8 {
                u64::from_le_bytes(c.try_into().unwrap())
            } else {
                u32::from_le_bytes(c.try_into().unwrap()) as u64
            };
            if w != first_w {
                seen_same = false;
                uniq_words += 1;
                if uniq_words >= 8 {
                    break;
                }
            }
        }
        if seen_same || uniq_words < 8 {
            continue;
        }
        // Check shared `(e, use_div)` across all samples first (handles uniform-precision arrays in 1 pass).
        if let Some((e, udiv)) = best_alp_exp(sample, width, 1, 0) {
            let exps = [e; 8];
            let dmask = if udiv { 0xFF } else { 0 };
            return Some((width, 1, exps, dmask));
        }
        // Fallback: per-channel exponents for mixed-precision interleaved structs (ch = 2, 4, 8).
        for ch in [2usize, 4, 8] {
            if count < ch * 32 {
                continue;
            }
            let mut exps = [0u8; 8];
            let mut dmask = 0u8;
            let mut ok = true;
            let mut any_frac = false;
            for c in 0..ch {
                match best_alp_exp(sample, width, ch, c) {
                    Some((e, udiv)) => {
                        exps[c] = e;
                        if udiv {
                            dmask |= 1u8 << c;
                        }
                        if e > 0 {
                            any_frac = true;
                        }
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && any_frac {
                return Some((width, ch, exps, dmask));
            }
        }
    }
    None
}

/// Detects bit-exact ALP decimal-origin float64/float32 arrays on <=8 KiB samples.
/// For inputs >=64 KiB, verifies consistent float width across 1/4, 1/2, and 3/4 samples.
fn detect_alp(input: &[u8]) -> Option<(usize, usize, [u8; 8], u8)> {
    if input.len() < 1024 || has_known_non_array_magic(input) {
        return None;
    }
    let sample_bytes = 8192.min(input.len()) & !7;
    if sample_bytes < 1024 {
        return None;
    }
    let mid = ((input.len() / 2) & !7).min(input.len() - sample_bytes);
    let res = detect_alp_on_sample(&input[mid..mid + sample_bytes])?;
    if input.len() >= 65_536 {
        let qlen = sample_bytes.min(4096);
        let q1 = ((input.len() / 4) & !7).min(input.len() - qlen);
        let q3 = ((input.len() * 3 / 4) & !7).min(input.len() - qlen);
        if detect_alp_on_sample(&input[q1..q1 + qlen]).map(|r| r.0) != Some(res.0)
            || detect_alp_on_sample(&input[q3..q3 + qlen]).map(|r| r.0) != Some(res.0)
        {
            return None;
        }
    }
    Some(res)
}

fn best_alp_exp(sample: &[u8], width: usize, ch: usize, offset: usize) -> Option<(u8, bool)> {
    let max_e = if width == 8 { 12usize } else { 6usize };
    let mut best_hits = 0usize;
    let mut best = (0u8, false);
    let mut total = 0usize;
    let mut finite = 0usize;
    let mut int_like = 0usize;
    let step = width * ch;
    let start = offset * width;
    if start + width > sample.len() {
        return None;
    }
    // Check if data looks like genuine decimal floats (not arbitrary ints or random NaN/subnormals).
    let mut pos = start;
    let mut checked = 0usize;
    while pos + width <= sample.len() && checked < 128 {
        total += 1;
        if width == 8 {
            let x = f64::from_le_bytes(sample[pos..pos + 8].try_into().unwrap());
            if x.is_finite() {
                let ax = x.abs();
                if ax == 0.0 || (ax >= 1e-9 && ax < 1e12) {
                    finite += 1;
                }
                if ax == 0.0 || (x == x.trunc() && ax < 1e15) {
                    int_like += 1;
                }
            }
        } else {
            let x = f32::from_le_bytes(sample[pos..pos + 4].try_into().unwrap());
            if x.is_finite() {
                let ax = x.abs();
                if ax == 0.0 || (ax >= 1e-6 && ax < 1e7) {
                    finite += 1;
                }
                if ax == 0.0 || (x == x.trunc() && ax < 1e7) {
                    int_like += 1;
                }
            }
        }
        pos += step;
        checked += 1;
    }
    // Must be overwhelmingly finite normal-range floats; skip pure integer-valued floats unless e=0 fits.
    if total < 16 || finite * 100 < total * 90 || int_like * 100 >= total * 98 {
        return None;
    }
    // Require >=90% exact match for `mul` to prefer fast multiply, else take `div` if >=90% exact.
    // Pick the SMALLEST exponent achieving >=95% (or highest hit rate overall) so quantized ints stay compact.
    for udiv in [false, true] {
        for e in 1..=max_e {
            let mut hits = 0usize;
            let mut p = start;
            let mut n = 0usize;
            while p + width <= sample.len() && n < 128 {
                let ok = if width == 8 {
                    let x = f64::from_le_bytes(sample[p..p + 8].try_into().unwrap());
                    alp_encode_f64(x, e, udiv).is_some()
                } else {
                    let x = f32::from_le_bytes(sample[p..p + 4].try_into().unwrap());
                    alp_encode_f32(x, e, udiv).is_some()
                };
                if ok {
                    hits += 1;
                }
                p += step;
                n += 1;
            }
            if hits * 100 >= total * 95 {
                if !udiv {
                    return Some((e as u8, false));
                }
                if best_hits * 100 < total * 95 {
                    best_hits = hits;
                    best = (e as u8, true);
                }
            } else if hits > best_hits {
                best_hits = hits;
                best = (e as u8, udiv);
            }
        }
    }
    (best_hits * 100 >= total * 90).then_some(best)
}

#[inline(always)]
fn alp_encode_f64_div(x: f64, p10: f64) -> Option<i64> {
    if !x.is_finite() {
        return None;
    }
    let scaled = x * p10;
    if scaled.abs() > 4_503_599_627_370_496.0 {
        return None;
    }
    let q = scaled.round() as i64;
    let r = (q as f64) / p10;
    (r.to_bits() == x.to_bits()).then_some(q)
}

#[inline(always)]
fn alp_encode_f64(x: f64, e: usize, use_div: bool) -> Option<i64> {
    if !x.is_finite() {
        return None;
    }
    let scaled = x * POW10_F64[e];
    if scaled.abs() > 4_503_599_627_370_496.0 { // 2^52
        return None;
    }
    let q = scaled.round() as i64;
    let r = if use_div { (q as f64) / POW10_F64[e] } else { (q as f64) * INV10_F64[e] };
    (r.to_bits() == x.to_bits()).then_some(q)
}

#[inline(always)]
fn alp_encode_f32(x: f32, e: usize, use_div: bool) -> Option<i32> {
    if !x.is_finite() {
        return None;
    }
    let scaled = x * POW10_F32[e];
    if scaled.abs() > 8_388_608.0 { // 2^23
        return None;
    }
    let q = scaled.round() as i32;
    let r = if use_div { (q as f32) / POW10_F32[e] } else { (q as f32) * INV10_F32[e] };
    (r.to_bits() == x.to_bits()).then_some(q)
}

/// Refines ALP channel stride (1, 2, 4, 8) by checking which stride minimizes delta1 magnitude.
fn pick_alp_stride(input: &[u8], width: usize, exps: &[u8; 8], dmask: u8, init_ch: usize) -> usize {
    if init_ch > 1 {
        return init_ch;
    }
    let e = exps[0] as usize;
    let udiv = (dmask & 1) != 0;
    let sample_elems = (input.len() / width).min(1024);
    let mut qs = [0i64; 1024];
    for i in 0..sample_elems {
        let p = i * width;
        qs[i] = if width == 8 {
            alp_encode_f64(f64::from_le_bytes(input[p..p + 8].try_into().unwrap()), e, udiv).unwrap_or(0)
        } else {
            alp_encode_f32(f32::from_le_bytes(input[p..p + 4].try_into().unwrap()), e, udiv).unwrap_or(0) as i64
        };
    }
    let mut best_ch = 1usize;
    let mut best_cost = u128::MAX;
    for ch in [1usize, 2, 4, 8] {
        if sample_elems < ch * 16 {
            continue;
        }
        let mut cost = 0u128;
        for i in ch..sample_elems {
            cost += qs[i].wrapping_sub(qs[i - ch]).unsigned_abs() as u128;
        }
        if cost < best_cost {
            best_cost = cost;
            best_ch = ch;
        }
    }
    best_ch
}

fn try_compress_alp(input: &[u8]) -> Option<Vec<u8>> {
    let (width, init_ch, exps, dmask) = detect_alp(input)?;
    let ch = pick_alp_stride(input, width, &exps, dmask, init_ch);
    let n_elems = input.len() / width;
    let body_len = n_elems * width;
    let tail = &input[body_len..];
    let elems_per_block = BLOCK_BYTES / width;

    let mut out = Vec::with_capacity(input.len() / 4 + 64);
    out.push(if width == 8 { FMT_ALP_F64 } else { FMT_ALP_F32 });
    out.push(ch as u8);
    out.push(dmask);
    out.extend_from_slice(&exps[..ch]);
    write_varint(&mut out, tail.len() as u64);
    out.extend_from_slice(tail);

    let mut sc = col_entropy::Scratch::new();
    let mut q_buf = vec![0u64; elems_per_block];
    let mut planes = vec![0u8; BLOCK_BYTES];
    let mut exc_idx = Vec::<u16>::new();
    let mut exc_bits = Vec::<u8>::new();
    let mut block_enc = Vec::with_capacity(BLOCK_BYTES + 64);
    let mut offset = 0usize;
    let mut first_block = true;
    let cmask = ch - 1;

    while offset < body_len {
        let chunk_elems = elems_per_block.min((body_len - offset) / width);
        let chunk_len = chunk_elems * width;
        let src = &input[offset..offset + chunk_len];
        exc_idx.clear();
        exc_bits.clear();
        let mut prev_q = [0i64; 8];
        let mut or_all = 0u64;
        let mut bad_block = false;

        if width == 8 && ch == 4 && (dmask & 0x0F) == 0x0F && exps[0] == exps[1] && exps[1] == exps[2] && exps[2] == exps[3] {
            let e = exps[0] as usize;
            let p10 = POW10_F64[e];
            let mut pq = [0i64; 4];
            let groups = chunk_elems / 4;
            for (g, c32) in src[..groups * 32].chunks_exact(32).enumerate() {
                let base = g * 4;
                for s in 0..4 {
                    let xslice = &c32[s * 8..(s + 1) * 8];
                    let x = f64::from_le_bytes(xslice.try_into().unwrap());
                    let q = match alp_encode_f64_div(x, p10) {
                        Some(v) => v,
                        None => {
                            exc_idx.push((base + s) as u16);
                            exc_bits.extend_from_slice(xslice);
                            if exc_idx.len() * 10 > chunk_elems {
                                bad_block = true;
                                break;
                            }
                            pq[s]
                        }
                    };
                    let z = zig64(q.wrapping_sub(pq[s]) as u64);
                    pq[s] = q;
                    q_buf[base + s] = z;
                    or_all |= z;
                }
                if bad_block { break; }
            }
            if !bad_block {
                for i in (groups * 4)..chunk_elems {
                    let s = i & 3;
                    let xslice = &src[i * 8..(i + 1) * 8];
                    let x = f64::from_le_bytes(xslice.try_into().unwrap());
                    let q = match alp_encode_f64_div(x, p10) {
                        Some(v) => v,
                        None => {
                            exc_idx.push(i as u16);
                            exc_bits.extend_from_slice(xslice);
                            if exc_idx.len() * 10 > chunk_elems { bad_block = true; break; }
                            pq[s]
                        }
                    };
                    let z = zig64(q.wrapping_sub(pq[s]) as u64);
                    pq[s] = q;
                    q_buf[i] = z;
                    or_all |= z;
                }
            }
        } else if width == 8 {
            for (i, c) in src.chunks_exact(8).enumerate() {
                let s = i & cmask;
                let x = f64::from_le_bytes(c.try_into().unwrap());
                let q = match alp_encode_f64(x, exps[s] as usize, (dmask & (1u8 << s)) != 0) {
                    Some(v) => v,
                    None => {
                        exc_idx.push(i as u16);
                        exc_bits.extend_from_slice(c);
                        if exc_idx.len() * 10 > chunk_elems {
                            bad_block = true;
                            break;
                        }
                        prev_q[s]
                    }
                };
                let z = zig64(q.wrapping_sub(prev_q[s]) as u64);
                prev_q[s] = q;
                q_buf[i] = z;
                or_all |= z;
            }
        } else {
            for (i, c) in src.chunks_exact(4).enumerate() {
                let s = i & cmask;
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let q = match alp_encode_f32(x, exps[s] as usize, (dmask & (1u8 << s)) != 0) {
                    Some(v) => v as i64,
                    None => {
                        exc_idx.push(i as u16);
                        exc_bits.extend_from_slice(c);
                        if exc_idx.len() * 10 > chunk_elems {
                            bad_block = true;
                            break;
                        }
                        prev_q[s]
                    }
                };
                let z = zig32((q as i32).wrapping_sub(prev_q[s] as i32) as u32) as u64;
                prev_q[s] = q;
                q_buf[i] = z;
                or_all |= z;
            }
        }
        if first_block && bad_block {
            return None;
        }
        first_block = false;
        if bad_block {
            out.push(0xFF);
            out.extend_from_slice(src);
            offset += chunk_len;
            continue;
        }

        // Write sparse byte-plane mask (only non-zero planes are encoded or decoded!).
        let mut pmask = 0u8;
        for p in 0..width {
            if ((or_all >> (p * 8)) & 0xFF) != 0 {
                pmask |= 1u8 << p;
            }
        }
        // Transpose only active planes into `planes`.
        for p in 0..width {
            if (pmask & (1u8 << p)) == 0 {
                continue;
            }
            let shift = p * 8;
            let dst = &mut planes[p * chunk_elems..(p + 1) * chunk_elems];
            for i in 0..chunk_elems {
                dst[i] = (q_buf[i] >> shift) as u8;
            }
        }

        block_enc.clear();
        block_enc.push(pmask);
        for p in 0..width {
            if (pmask & (1u8 << p)) != 0 {
                col_entropy::write_block_scratch(
                    &mut block_enc,
                    &planes[p * chunk_elems..(p + 1) * chunk_elems],
                    false,
                    false,
                    &mut sc,
                );
            }
        }
        write_varint(&mut block_enc, exc_idx.len() as u64);
        if !exc_idx.is_empty() {
            for &idx in &exc_idx {
                block_enc.extend_from_slice(&idx.to_le_bytes());
            }
            block_enc.extend_from_slice(&exc_bits);
        }

        if block_enc.len() + 1 < chunk_len {
            out.push(0x00); // ALP delta1 zigzag block
            out.extend_from_slice(&block_enc);
        } else {
            out.push(0xFF);
            out.extend_from_slice(src);
        }
        offset += chunk_len;
    }

    (out.len() * 10 < input.len() * 9).then_some(out)
}

fn decompress_alp_stream<F>(
    width: usize,
    payload: &[u8],
    expected_len: usize,
    mut on_chunk: F,
) -> Result<(), String>
where
    F: FnMut(&[u8]),
{
    let mut pos = 1usize; // caller already consumed fmt byte
    let ch = *payload.get(pos).ok_or_else(|| "truncated alp ch".to_string())? as usize;
    let dmask = *payload.get(pos + 1).ok_or_else(|| "truncated alp dmask".to_string())?;
    pos += 2;
    if !matches!(ch, 1 | 2 | 4 | 8) {
        return Err("invalid alp channel stride".to_string());
    }
    let e_end = pos.checked_add(ch).ok_or_else(|| "alp exp overflow".to_string())?;
    let exps_slice = payload.get(pos..e_end).ok_or_else(|| "truncated alp exps".to_string())?;
    pos = e_end;
    let max_e = if width == 8 { 15u8 } else { 7u8 };
    let mut exps = [0u8; 8];
    for c in 0..ch {
        if exps_slice[c] > max_e {
            return Err("invalid alp exp".to_string());
        }
        exps[c] = exps_slice[c];
    }
    let tail_len = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "alp tail overflow".to_string())?;
    if tail_len >= width || tail_len > expected_len {
        return Err("invalid alp tail len".to_string());
    }
    let tend = pos.checked_add(tail_len).ok_or_else(|| "alp tail overflow".to_string())?;
    let tail = payload.get(pos..tend).ok_or_else(|| "truncated alp tail".to_string())?;
    pos = tend;
    let body_len = expected_len - tail_len;
    if body_len % width != 0 {
        return Err("alp body not aligned".to_string());
    }

    let elems_per_block = BLOCK_BYTES / width;
    let mut chunk_buf = vec![0u8; BLOCK_BYTES.min(body_len)];
    let mut planes = vec![0u8; BLOCK_BYTES];
    let mut p0_buf = Vec::with_capacity(elems_per_block);
    let cmask = ch - 1;
    let mut offset = 0usize;

    while offset < body_len {
        let chunk_elems = elems_per_block.min((body_len - offset) / width);
        let chunk_len = chunk_elems * width;
        let bmode = *payload.get(pos).ok_or_else(|| "truncated alp bmode".to_string())?;
        pos += 1;
        let dst = &mut chunk_buf[..chunk_len];
        if bmode == 0xFF {
            let end = pos.checked_add(chunk_len).ok_or_else(|| "alp raw overflow".to_string())?;
            let raw = payload.get(pos..end).ok_or_else(|| "truncated alp raw".to_string())?;
            dst.copy_from_slice(raw);
            pos = end;
            on_chunk(dst);
            offset += chunk_len;
            continue;
        }
        if bmode != 0x00 {
            return Err("invalid alp block mode".to_string());
        }
        let pmask = *payload.get(pos).ok_or_else(|| "truncated alp pmask".to_string())?;
        pos += 1;

        // Fast 1-plane path (`pmask == 1`, common for decimal-rounded floats): zero multi-plane gather!
        if pmask == 0x01 {
            p0_buf.clear();
            col_entropy::read_block_into(payload, &mut pos, chunk_elems, &mut p0_buf)?;
            let mut prev_q = [0i64; 8];
            if width == 8 {
                let mut inv = [0.0f64; 8];
                let mut divp = [0.0f64; 8];
                for c in 0..ch {
                    inv[c] = INV10_F64[exps[c] as usize];
                    divp[c] = POW10_F64[exps[c] as usize];
                }
                if (dmask & ((1u8 << ch) - 1)) == 0 {
                    for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                        let s = i & cmask;
                        let q = prev_q[s].wrapping_add(unzig64(p0_buf[i] as u64) as i64);
                        prev_q[s] = q;
                        c.copy_from_slice(&((q as f64) * inv[s]).to_le_bytes());
                    }
                } else if ch == 4 && (dmask & 0x0F) == 0x0F && exps[0] == exps[1] && exps[1] == exps[2] && exps[2] == exps[3] {
                    // 4-way unrolled independent fdiv pipeline keeps all 4 channels in flight!
                    let p10 = divp[0];
                    let (mut q0, mut q1, mut q2, mut q3) = (0i64, 0i64, 0i64, 0i64);
                    let groups = chunk_elems / 4;
                    for (c32, p4) in dst[..groups * 32].chunks_exact_mut(32).zip(p0_buf[..groups * 4].chunks_exact(4)) {
                        q0 = q0.wrapping_add(unzig64(p4[0] as u64) as i64);
                        q1 = q1.wrapping_add(unzig64(p4[1] as u64) as i64);
                        q2 = q2.wrapping_add(unzig64(p4[2] as u64) as i64);
                        q3 = q3.wrapping_add(unzig64(p4[3] as u64) as i64);
                        let v0 = (q0 as f64) / p10;
                        let v1 = (q1 as f64) / p10;
                        let v2 = (q2 as f64) / p10;
                        let v3 = (q3 as f64) / p10;
                        c32[0..8].copy_from_slice(&v0.to_le_bytes());
                        c32[8..16].copy_from_slice(&v1.to_le_bytes());
                        c32[16..24].copy_from_slice(&v2.to_le_bytes());
                        c32[24..32].copy_from_slice(&v3.to_le_bytes());
                    }
                    let mut pq = [q0, q1, q2, q3];
                    for i in (groups * 4)..chunk_elems {
                        let s = i & 3;
                        pq[s] = pq[s].wrapping_add(unzig64(p0_buf[i] as u64) as i64);
                        dst[i * 8..(i + 1) * 8].copy_from_slice(&((pq[s] as f64) / p10).to_le_bytes());
                    }
                } else {
                    for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                        let s = i & cmask;
                        let q = prev_q[s].wrapping_add(unzig64(p0_buf[i] as u64) as i64);
                        prev_q[s] = q;
                        let v = if (dmask & (1u8 << s)) != 0 { (q as f64) / divp[s] } else { (q as f64) * inv[s] };
                        c.copy_from_slice(&v.to_le_bytes());
                    }
                }
            } else {
                let mut inv = [0.0f32; 8];
                let mut divp = [0.0f32; 8];
                for c in 0..ch {
                    inv[c] = INV10_F32[exps[c] as usize];
                    divp[c] = POW10_F32[exps[c] as usize];
                }
                for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                    let s = i & cmask;
                    let q = (prev_q[s] as i32).wrapping_add(unzig32(p0_buf[i] as u32) as i32);
                    prev_q[s] = q as i64;
                    let v = if (dmask & (1u8 << s)) != 0 { (q as f32) / divp[s] } else { (q as f32) * inv[s] };
                    c.copy_from_slice(&v.to_le_bytes());
                }
            }
        } else {
            for p in 0..width {
                let sl = &mut planes[p * chunk_elems..(p + 1) * chunk_elems];
                if (pmask & (1u8 << p)) != 0 {
                    p0_buf.clear();
                    col_entropy::read_block_into(payload, &mut pos, chunk_elems, &mut p0_buf)?;
                    sl.copy_from_slice(&p0_buf);
                } else {
                    sl.fill(0);
                }
            }
            let mut prev_q = [0i64; 8];
            if width == 8 {
                for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                    let s = i & cmask;
                    let z = u64::from_le_bytes([
                        planes[i], planes[chunk_elems + i], planes[2 * chunk_elems + i], planes[3 * chunk_elems + i],
                        planes[4 * chunk_elems + i], planes[5 * chunk_elems + i], planes[6 * chunk_elems + i], planes[7 * chunk_elems + i],
                    ]);
                    let q = prev_q[s].wrapping_add(unzig64(z) as i64);
                    prev_q[s] = q;
                    let e = exps[s] as usize;
                    let v = if (dmask & (1u8 << s)) != 0 { (q as f64) / POW10_F64[e] } else { (q as f64) * INV10_F64[e] };
                    c.copy_from_slice(&v.to_le_bytes());
                }
            } else {
                for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                    let s = i & cmask;
                    let z = u32::from_le_bytes([
                        planes[i], planes[chunk_elems + i], planes[2 * chunk_elems + i], planes[3 * chunk_elems + i],
                    ]);
                    let q = (prev_q[s] as i32).wrapping_add(unzig32(z) as i32);
                    prev_q[s] = q as i64;
                    let e = exps[s] as usize;
                    let v = if (dmask & (1u8 << s)) != 0 { (q as f32) / POW10_F32[e] } else { (q as f32) * INV10_F32[e] };
                    c.copy_from_slice(&v.to_le_bytes());
                }
            }
        }

        let n_exc = usize::try_from(read_varint(payload, &mut pos)?).map_err(|_| "alp exc overflow".to_string())?;
        if n_exc > chunk_elems {
            return Err("alp exceptions exceed block".to_string());
        }
        let idx_bytes = n_exc.checked_mul(2).ok_or_else(|| "alp exc idx overflow".to_string())?;
        let val_bytes = n_exc.checked_mul(width).ok_or_else(|| "alp exc val overflow".to_string())?;
        let idx_end = pos.checked_add(idx_bytes).ok_or_else(|| "alp exc overflow".to_string())?;
        let val_end = idx_end.checked_add(val_bytes).ok_or_else(|| "alp exc overflow".to_string())?;
        let idx_sl = payload.get(pos..idx_end).ok_or_else(|| "truncated alp exc idx".to_string())?;
        let val_sl = payload.get(idx_end..val_end).ok_or_else(|| "truncated alp exc val".to_string())?;
        pos = val_end;
        for ei in 0..n_exc {
            let idx = u16::from_le_bytes([idx_sl[ei * 2], idx_sl[ei * 2 + 1]]) as usize;
            if idx >= chunk_elems {
                return Err("alp exception idx OOB".to_string());
            }
            dst[idx * width..(idx + 1) * width].copy_from_slice(&val_sl[ei * width..(ei + 1) * width]);
        }
        on_chunk(dst);
        offset += chunk_len;
    }
    if pos != payload.len() {
        return Err("trailing bytes in alp frame".to_string());
    }
    if !tail.is_empty() {
        on_chunk(tail);
    }
    Ok(())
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
        (4, MODE_FLOAT_P2_OSUB) => {
            let (a, b) = planes[..count * 4].split_at_mut(count * 2);
            let (p0, p1) = a.split_at_mut(count);
            let (p2, p3) = b.split_at_mut(count);
            let (mut prev, mut dprev) = (0u32, 0u32);
            for (i, c) in src.chunks_exact(4).enumerate() {
                let o = ord32(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                let d1 = o.wrapping_sub(prev);
                let bytes = zig32(d1.wrapping_sub(dprev)).to_le_bytes();
                dprev = d1;
                prev = o;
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
        (8, MODE_FLOAT_P2_OSUB) => {
            let (mut prev, mut dprev) = (0u64, 0u64);
            for (i, c) in src.chunks_exact(8).enumerate() {
                let o = ord64(u64::from_le_bytes(c.try_into().unwrap()));
                let d1 = o.wrapping_sub(prev);
                let bytes = zig64(d1.wrapping_sub(dprev)).to_le_bytes();
                dprev = d1;
                prev = o;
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
        (4, MODE_FLOAT_P2_OSUB) => {
            let (a, b) = planes[..count * 4].split_at(count * 2);
            let (p0, p1) = a.split_at(count);
            let (p2, p3) = b.split_at(count);
            let (mut prev, mut dprev) = (0u32, 0u32);
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                let d1 = unzig32(u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]])).wrapping_add(dprev);
                let o = d1.wrapping_add(prev);
                dprev = d1;
                prev = o;
                c.copy_from_slice(&unord32(o).to_le_bytes());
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
        (8, MODE_FLOAT_P2_OSUB) => {
            let (mut prev, mut dprev) = (0u64, 0u64);
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let z = u64::from_le_bytes([
                    planes[i], planes[count + i], planes[2 * count + i], planes[3 * count + i],
                    planes[4 * count + i], planes[5 * count + i], planes[6 * count + i], planes[7 * count + i],
                ]);
                let d1 = unzig64(z).wrapping_add(dprev);
                let o = d1.wrapping_add(prev);
                dprev = d1;
                prev = o;
                c.copy_from_slice(&unord64(o).to_le_bytes());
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
                    MODE_FLOAT_P2_OSUB => {
                        let o = ord32(w);
                        let d1 = o.wrapping_sub(p1[s]);
                        let d2 = d1.wrapping_sub(p2[s]);
                        p2[s] = d1;
                        p1[s] = o;
                        zig32(d2)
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
                    MODE_FLOAT_P2_OSUB => {
                        let o = ord64(w);
                        let d1 = o.wrapping_sub(p1[s]);
                        let d2 = d1.wrapping_sub(p2[s]);
                        p2[s] = d1;
                        p1[s] = o;
                        zig64(d2)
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
                    MODE_FLOAT_P2_OSUB => {
                        let d1 = unzig32(v).wrapping_add(p2[s]);
                        let o = d1.wrapping_add(p1[s]);
                        p2[s] = d1;
                        p1[s] = o;
                        unord32(o)
                    }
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
                    MODE_FLOAT_P2_OSUB => {
                        let d1 = unzig64(v).wrapping_add(p2[s]);
                        let o = d1.wrapping_add(p1[s]);
                        p2[s] = d1;
                        p1[s] = o;
                        unord64(o)
                    }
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
    if input.starts_with(b"SIMPLE  = ") {
        return try_compress_fits_be(input, level);
    }
    if is_known_container(input) {
        return None;
    }
    if let Some(alp) = try_compress_alp(input) {
        return Some(alp);
    }
    if super::tensor::probe(input) {
        if let Some(out) = super::tensor::compress_with_prefix(input, FMT_TENSOR) {
            return Some(out);
        }
    }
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
            MODE_FLOAT_P2_OSUB,
        ]
    } else {
        &[MODE_RAW_SHUFFLE, MODE_XOR_SHUFFLE, MODE_ZIG_D1, MODE_ZIG_D2, MODE_FLOAT_P2_OSUB]
    };

    // Measure raw 4-byte word repetition across a 64 KiB window: repeating structs/records
    // compress far better with full-word LZ than byte-plane entropy when byte-plane ratio is modest.
    let raw_dup4_rate = if input.len() >= 16_384 {
        let win = input.len().min(65_536) & !3;
        let mut seen = [u32::MAX; 4096];
        let mut dups = 0usize;
        let mut total_w = 0usize;
        for c in input[..win].chunks_exact(4) {
            let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let h = (w.wrapping_mul(0x9E37_79B1) >> 20) as usize & 4095;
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
        // Early bail-out to outer LZ when raw 4-byte words repeat frequently (structs/tarballs/records).
        if offset == 0
            && ((raw_dup4_rate >= 0.08 && block_enc.len() * 2 >= chunk_len)
                || (raw_dup4_rate >= 0.65 && block_enc.len() * 4 >= chunk_len))
        {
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

/// Stream decoded 64 KiB blocks without allocating the full uncompressed vector.
/// Note: `FMT_TENSOR` falls back to one buffer passed once to `on_chunk`.
pub(crate) fn stream_blocks<F>(payload: &[u8], expected_len: usize, mut on_chunk: F) -> Result<(), String>
where
    F: FnMut(&[u8]),
{
    let mut pos = 0usize;
    let width = *payload.get(pos).ok_or_else(|| "truncated numeric width".to_string())? as usize;
    if width == FMT_FITS_BE as usize {
        let out = decompress_fits_be(payload, expected_len)?;
        on_chunk(&out);
        return Ok(());
    }
    if width == FMT_ALP_F32 as usize {
        return decompress_alp_stream(4, payload, expected_len, on_chunk);
    }
    if width == FMT_ALP_F64 as usize {
        return decompress_alp_stream(8, payload, expected_len, on_chunk);
    }
    if width == FMT_TENSOR as usize {
        let buf = super::tensor::decompress(&payload[1..], expected_len)?;
        on_chunk(&buf);
        return Ok(());
    }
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
    let mut chunk_buf = vec![0u8; BLOCK_BYTES.min(body_len)];
    let mut planes = Vec::with_capacity(BLOCK_BYTES);

    let mut offset = 0usize;
    while offset < body_len {
        let chunk_elems = elems_per_block.min((body_len - offset) / width);
        let chunk_len = chunk_elems * width;
        let mode = *payload.get(pos).ok_or_else(|| "truncated numeric mode".to_string())?;
        pos += 1;
        let dst = &mut chunk_buf[..chunk_len];
        if mode == 0xFF {
            let end = pos.checked_add(chunk_len).ok_or_else(|| "raw block overflow".to_string())?;
            let raw = payload.get(pos..end).ok_or_else(|| "truncated raw block".to_string())?;
            dst.copy_from_slice(raw);
            pos = end;
        } else {
            let sidx = (mode >> 5) as usize;
            let base_mode = mode & 0x1F;
            if sidx > 3 || base_mode > MODE_FLOAT_P2_OSUB || (width == 2 && matches!(base_mode, MODE_FLOAT_XOR_SHUFFLE | MODE_FLOAT_P2_OSUB)) {
                return Err("invalid numeric block mode".to_string());
            }
            let stride = 1usize << sidx;
            planes.clear();
            for _ in 0..width {
                col_entropy::read_block_into(payload, &mut pos, chunk_elems, &mut planes)?;
            }
            inverse_strided(&planes, width, base_mode, stride, dst);
        }
        on_chunk(dst);
        offset += chunk_len;
    }
    if pos != payload.len() {
        return Err("trailing bytes in numeric_vec frame".to_string());
    }
    if !tail.is_empty() {
        on_chunk(tail);
    }
    Ok(())
}

pub fn decompress(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(expected_len);
    stream_blocks(payload, expected_len, |chunk| out.extend_from_slice(chunk))?;
    Ok(out)
}
