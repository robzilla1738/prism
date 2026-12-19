#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use prism_isa::{read_varint, write_varint, zig_zag_decode, zig_zag_encode, IsaError};

// ---------------------------------------------------------------------------
// 0x03: Strided Byte Transpose
// ---------------------------------------------------------------------------

pub fn transpose_encode(input: &[u8], stride: usize) -> Vec<u8> {
    if stride <= 1 || input.len() < stride {
        return input.to_vec();
    }
    let rows = input.len() / stride;
    let body = rows * stride;
    let mut out = vec![0u8; input.len()];
    for r in 0..rows {
        let src_base = r * stride;
        for c in 0..stride {
            out[c * rows + r] = input[src_base + c];
        }
    }
    out[body..].copy_from_slice(&input[body..]);
    out
}

pub fn transpose_decode(input: &[u8], stride: usize) -> Vec<u8> {
    if stride <= 1 || input.len() < stride {
        return input.to_vec();
    }
    let rows = input.len() / stride;
    let body = rows * stride;
    let mut out = vec![0u8; input.len()];
    for c in 0..stride {
        let plane_base = c * rows;
        for r in 0..rows {
            out[r * stride + c] = input[plane_base + r];
        }
    }
    out[body..].copy_from_slice(&input[body..]);
    out
}

// ---------------------------------------------------------------------------
// 0x04: IEEE-754 FloatPlane (100% bijective over all 32-bit / 64-bit bit patterns)
// ---------------------------------------------------------------------------

pub fn float_plane_encode(input: &[u8], width: u8) -> Vec<u8> {
    match width {
        4 => {
            let count = input.len() / 4;
            if count == 0 {
                return input.to_vec();
            }
            let sign_bytes = (count + 7) / 8;
            let body = count * 4;
            let tail = input.len() - body;
            let mut out = vec![0u8; count + sign_bytes + count * 3 + tail];
            let (exps, rest) = out.split_at_mut(count);
            let (signs, rest) = rest.split_at_mut(sign_bytes);
            let (m2, rest) = rest.split_at_mut(count);
            let (m1, rest) = rest.split_at_mut(count);
            let (m0, tail_out) = rest.split_at_mut(count);

            for i in 0..count {
                let w = u32::from_le_bytes([
                    input[i * 4],
                    input[i * 4 + 1],
                    input[i * 4 + 2],
                    input[i * 4 + 3],
                ]);
                let sign = ((w >> 31) & 1) as u8;
                signs[i >> 3] |= sign << (i & 7);
                exps[i] = ((w >> 23) & 0xFF) as u8;
                m2[i] = ((w >> 16) & 0x7F) as u8;
                m1[i] = ((w >> 8) & 0xFF) as u8;
                m0[i] = (w & 0xFF) as u8;
            }
            tail_out.copy_from_slice(&input[body..]);
            out
        }
        8 => {
            let count = input.len() / 8;
            if count == 0 {
                return input.to_vec();
            }
            let body = count * 8;
            let _tail = input.len() - body;
            let mut out = vec![0u8; input.len()];
            for i in 0..count {
                let mut b = [0u8; 8];
                b.copy_from_slice(&input[i * 8..i * 8 + 8]);
                for p in 0..8 {
                    out[p * count + i] = b[7 - p];
                }
            }
            out[body..].copy_from_slice(&input[body..]);
            out
        }
        _ => input.to_vec(),
    }
}

pub fn float_plane_decode(input: &[u8], width: u8, expected_len: usize) -> Result<Vec<u8>, IsaError> {
    match width {
        4 => {
            let count = expected_len / 4;
            if count == 0 {
                if input.len() != expected_len {
                    return Err(IsaError::CorruptStream("FloatPlane32 tail mismatch"));
                }
                return Ok(input.to_vec());
            }
            let sign_bytes = (count + 7) / 8;
            let tail = expected_len - count * 4;
            let needed = count + sign_bytes + count * 3 + tail;
            if input.len() != needed {
                return Err(IsaError::CorruptStream("FloatPlane32 input size mismatch"));
            }
            let (exps, rest) = input.split_at(count);
            let (signs, rest) = rest.split_at(sign_bytes);
            let (m2, rest) = rest.split_at(count);
            let (m1, rest) = rest.split_at(count);
            let (m0, tail_in) = rest.split_at(count);

            let mut out = vec![0u8; expected_len];
            for i in 0..count {
                let sign = ((signs[i >> 3] >> (i & 7)) & 1) as u32;
                let w = (sign << 31)
                    | ((exps[i] as u32) << 23)
                    | (((m2[i] & 0x7F) as u32) << 16)
                    | ((m1[i] as u32) << 8)
                    | (m0[i] as u32);
                out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            out[count * 4..].copy_from_slice(tail_in);
            Ok(out)
        }
        8 => {
            if input.len() != expected_len {
                return Err(IsaError::CorruptStream("FloatPlane64 size mismatch"));
            }
            let count = expected_len / 8;
            let body = count * 8;
            let mut out = vec![0u8; expected_len];
            for i in 0..count {
                for p in 0..8 {
                    out[i * 8 + (7 - p)] = input[p * count + i];
                }
            }
            out[body..].copy_from_slice(&input[body..]);
            Ok(out)
        }
        _ => Err(IsaError::CorruptStream("unsupported FloatPlane width")),
    }
}

// ---------------------------------------------------------------------------
// 0x05: Strided Wrapping Delta & 0x06: ZigZag & 0x07: XorPrev
// ---------------------------------------------------------------------------

pub fn delta_encode(input: &[u8], word_bytes: u8, stride_elems: usize) -> Vec<u8> {
    let stride = stride_elems.max(1);
    let mut out = input.to_vec();
    match word_bytes {
        1 => {
            for i in (stride..out.len()).rev() {
                out[i] = out[i].wrapping_sub(out[i - stride]);
            }
        }
        2 => {
            let n = input.len() / 2;
            for i in (stride..n).rev() {
                let cur = u16::from_le_bytes([input[i * 2], input[i * 2 + 1]]);
                let prev = u16::from_le_bytes([input[(i - stride) * 2], input[(i - stride) * 2 + 1]]);
                out[i * 2..i * 2 + 2].copy_from_slice(&cur.wrapping_sub(prev).to_le_bytes());
            }
        }
        4 => {
            let n = input.len() / 4;
            for i in (stride..n).rev() {
                let cur = u32::from_le_bytes([
                    input[i * 4],
                    input[i * 4 + 1],
                    input[i * 4 + 2],
                    input[i * 4 + 3],
                ]);
                let p = (i - stride) * 4;
                let prev = u32::from_le_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
                out[i * 4..i * 4 + 4].copy_from_slice(&cur.wrapping_sub(prev).to_le_bytes());
            }
        }
        8 => {
            let n = input.len() / 8;
            for i in (stride..n).rev() {
                let mut cb = [0u8; 8];
                let mut pb = [0u8; 8];
                cb.copy_from_slice(&input[i * 8..i * 8 + 8]);
                pb.copy_from_slice(&input[(i - stride) * 8..(i - stride) * 8 + 8]);
                let diff = u64::from_le_bytes(cb).wrapping_sub(u64::from_le_bytes(pb));
                out[i * 8..i * 8 + 8].copy_from_slice(&diff.to_le_bytes());
            }
        }
        _ => {}
    }
    out
}

pub fn delta_decode(input: &[u8], word_bytes: u8, stride_elems: usize) -> Vec<u8> {
    let stride = stride_elems.max(1);
    let mut out = input.to_vec();
    match word_bytes {
        1 => {
            for i in stride..out.len() {
                out[i] = out[i].wrapping_add(out[i - stride]);
            }
        }
        2 => {
            let n = out.len() / 2;
            for i in stride..n {
                let cur = u16::from_le_bytes([out[i * 2], out[i * 2 + 1]]);
                let prev = u16::from_le_bytes([out[(i - stride) * 2], out[(i - stride) * 2 + 1]]);
                out[i * 2..i * 2 + 2].copy_from_slice(&cur.wrapping_add(prev).to_le_bytes());
            }
        }
        4 => {
            let n = out.len() / 4;
            for i in stride..n {
                let cur = u32::from_le_bytes([out[i * 4], out[i * 4 + 1], out[i * 4 + 2], out[i * 4 + 3]]);
                let p = (i - stride) * 4;
                let prev = u32::from_le_bytes([out[p], out[p + 1], out[p + 2], out[p + 3]]);
                out[i * 4..i * 4 + 4].copy_from_slice(&cur.wrapping_add(prev).to_le_bytes());
            }
        }
        8 => {
            let n = out.len() / 8;
            for i in stride..n {
                let mut cb = [0u8; 8];
                let mut pb = [0u8; 8];
                cb.copy_from_slice(&out[i * 8..i * 8 + 8]);
                pb.copy_from_slice(&out[(i - stride) * 8..(i - stride) * 8 + 8]);
                let sum = u64::from_le_bytes(cb).wrapping_add(u64::from_le_bytes(pb));
                out[i * 8..i * 8 + 8].copy_from_slice(&sum.to_le_bytes());
            }
        }
        _ => {}
    }
    out
}

pub fn zigzag_buf_encode(input: &[u8], word_bytes: u8) -> Vec<u8> {
    let mut out = input.to_vec();
    match word_bytes {
        1 => {
            for b in &mut out {
                let s = *b as i8;
                *b = ((s << 1) ^ (s >> 7)) as u8;
            }
        }
        2 => {
            for chunk in out.chunks_exact_mut(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                let z = ((s << 1) ^ (s >> 15)) as u16;
                chunk.copy_from_slice(&z.to_le_bytes());
            }
        }
        4 => {
            for chunk in out.chunks_exact_mut(4) {
                let s = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let z = ((s << 1) ^ (s >> 31)) as u32;
                chunk.copy_from_slice(&z.to_le_bytes());
            }
        }
        8 => {
            for chunk in out.chunks_exact_mut(8) {
                let mut b = [0u8; 8];
                b.copy_from_slice(chunk);
                let z = zig_zag_encode(i64::from_le_bytes(b));
                chunk.copy_from_slice(&z.to_le_bytes());
            }
        }
        _ => {}
    }
    out
}

pub fn zigzag_buf_decode(input: &[u8], word_bytes: u8) -> Vec<u8> {
    let mut out = input.to_vec();
    match word_bytes {
        1 => {
            for b in &mut out {
                let v = *b;
                *b = (((v >> 1) as i8) ^ (-((v & 1) as i8))) as u8;
            }
        }
        2 => {
            for chunk in out.chunks_exact_mut(2) {
                let v = u16::from_le_bytes([chunk[0], chunk[1]]);
                let s = (((v >> 1) as i16) ^ (-((v & 1) as i16))) as u16;
                chunk.copy_from_slice(&s.to_le_bytes());
            }
        }
        4 => {
            for chunk in out.chunks_exact_mut(4) {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let s = (((v >> 1) as i32) ^ (-((v & 1) as i32))) as u32;
                chunk.copy_from_slice(&s.to_le_bytes());
            }
        }
        8 => {
            for chunk in out.chunks_exact_mut(8) {
                let mut b = [0u8; 8];
                b.copy_from_slice(chunk);
                let s = zig_zag_decode(u64::from_le_bytes(b)) as u64;
                chunk.copy_from_slice(&s.to_le_bytes());
            }
        }
        _ => {}
    }
    out
}

pub fn xor_prev_encode(input: &[u8], stride: usize) -> Vec<u8> {
    let s = stride.max(1);
    let mut out = input.to_vec();
    for i in (s..out.len()).rev() {
        out[i] ^= out[i - s];
    }
    out
}

pub fn xor_prev_decode(input: &[u8], stride: usize) -> Vec<u8> {
    let s = stride.max(1);
    let mut out = input.to_vec();
    for i in s..out.len() {
        out[i] ^= out[i - s];
    }
    out
}

// ---------------------------------------------------------------------------
// 0x08: RleZero & 0x09: Bitpack & 0x0A: DictGather
// ---------------------------------------------------------------------------

pub fn rle_zero_encode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        if input[i] == 0 {
            let start = i;
            while i < input.len() && input[i] == 0 {
                i += 1;
            }
            out.push(0);
            write_varint((i - start - 1) as u64, &mut out);
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    out
}

pub fn rle_zero_decode(input: &[u8], expected_len: usize) -> Result<Vec<u8>, IsaError> {
    let mut out = Vec::with_capacity(expected_len);
    let mut cur = 0usize;
    while cur < input.len() {
        let b = input[cur];
        cur += 1;
        if b == 0 {
            let run = (read_varint(input, &mut cur)? as usize) + 1;
            if out.len() + run > expected_len {
                return Err(IsaError::CorruptStream("RleZero output overrun"));
            }
            out.resize(out.len() + run, 0);
        } else {
            if out.len() >= expected_len {
                return Err(IsaError::CorruptStream("RleZero literal overrun"));
            }
            out.push(b);
        }
    }
    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("RleZero length mismatch"));
    }
    Ok(out)
}

pub fn bitpack_encode(items: &[u8], bits: u8) -> Vec<u8> {
    match bits {
        1 | 2 | 4 => {
            let per_byte = (8 / bits) as usize;
            let mask = (1u8 << bits) - 1;
            let mut out = vec![0u8; (items.len() + per_byte - 1) / per_byte];
            for (i, &v) in items.iter().enumerate() {
                let shift = (i % per_byte) * (bits as usize);
                out[i / per_byte] |= (v & mask) << shift;
            }
            out
        }
        _ => items.to_vec(),
    }
}

pub fn bitpack_decode(packed: &[u8], bits: u8, expected_len: usize) -> Result<Vec<u8>, IsaError> {
    match bits {
        1 | 2 | 4 => {
            let per_byte = (8 / bits) as usize;
            let needed = (expected_len + per_byte - 1) / per_byte;
            if packed.len() < needed {
                return Err(IsaError::UnexpectedEof);
            }
            let mask = (1u8 << bits) - 1;
            let mut out = Vec::with_capacity(expected_len);
            for i in 0..expected_len {
                let shift = (i % per_byte) * (bits as usize);
                out.push((packed[i / per_byte] >> shift) & mask);
            }
            Ok(out)
        }
        _ => Err(IsaError::CorruptStream("invalid Bitpack bit width")),
    }
}

pub fn dict_gather_decode(
    dict_blob: &[u8],
    index_stream: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut cur = 0usize;
    let entry_count = read_varint(dict_blob, &mut cur)? as usize;
    let mut entries: Vec<&[u8]> = Vec::with_capacity(entry_count.min(65536));
    for _ in 0..entry_count {
        let len = read_varint(dict_blob, &mut cur)? as usize;
        if cur + len > dict_blob.len() {
            return Err(IsaError::UnexpectedEof);
        }
        entries.push(&dict_blob[cur..cur + len]);
        cur += len;
    }

    let mut out = Vec::with_capacity(expected_len);
    let mut icur = 0usize;
    while icur < index_stream.len() {
        let idx = read_varint(index_stream, &mut icur)? as usize;
        let slice = *entries
            .get(idx)
            .ok_or(IsaError::CorruptStream("DictGather index out of bounds"))?;
        if out.len() + slice.len() > expected_len {
            return Err(IsaError::CorruptStream("DictGather output overrun"));
        }
        out.extend_from_slice(slice);
    }
    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("DictGather length mismatch"));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 0x0D: Paeth2D (2D Spatial Prediction) & PNG Exact Filter Re-application
// ---------------------------------------------------------------------------

#[inline]
pub fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = (a as i32) + (b as i32) - (c as i32);
    let pa = (p - (a as i32)).abs();
    let pb = (p - (b as i32)).abs();
    let pc = (p - (c as i32)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Forward 2D Paeth spatial filter over raw pixel planes (`rows = raw_pixels.len() / stride_bytes`),
/// returning `(filters, filtered_residuals)`. Any trailing bytes `< stride_bytes` are not allowed here.
pub fn paeth2d_encode(raw_pixels: &[u8], bpp: usize, stride_bytes: usize) -> (Vec<u8>, Vec<u8>) {
    let rows = raw_pixels.len() / stride_bytes;
    let mut filters = vec![4u8; rows];
    let mut residuals = vec![0u8; rows * stride_bytes];
    let mut prev_row = vec![0u8; stride_bytes];

    for r in 0..rows {
        let cur = &raw_pixels[r * stride_bytes..(r + 1) * stride_bytes];
        let dst = &mut residuals[r * stride_bytes..(r + 1) * stride_bytes];
        // Pick best of Sub (1), Up (2), Paeth (4) by minimum sum of absolute signed residuals
        let mut best_f = 4u8;
        let mut best_cost = usize::MAX;
        for &cand_f in &[0u8, 1, 2, 4] {
            let mut cost = 0usize;
            for x in 0..stride_bytes {
                let a = if x >= bpp { cur[x - bpp] } else { 0 };
                let b = prev_row[x];
                let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
                let diff = match cand_f {
                    0 => cur[x],
                    1 => cur[x].wrapping_sub(a),
                    2 => cur[x].wrapping_sub(b),
                    _ => cur[x].wrapping_sub(paeth_predictor(a, b, c)),
                };
                cost += (diff as i8).unsigned_abs() as usize;
            }
            if cost < best_cost {
                best_cost = cost;
                best_f = cand_f;
            }
        }
        filters[r] = best_f;
        for x in 0..stride_bytes {
            let a = if x >= bpp { cur[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
            dst[x] = match best_f {
                0 => cur[x],
                1 => cur[x].wrapping_sub(a),
                2 => cur[x].wrapping_sub(b),
                _ => cur[x].wrapping_sub(paeth_predictor(a, b, c)),
            };
        }
        prev_row.copy_from_slice(cur);
    }
    (filters, residuals)
}

/// Re-apply original recorded PNG row filter types (`0..=4`) to `raw_pixels` to reconstruct
/// the exact `[filter_byte, filtered_row_bytes...]` scanlines fed into PNG `IDAT` `zlib`.
pub fn png_apply_filters(
    filters: &[u8],
    raw_pixels: &[u8],
    bpp: usize,
    stride_bytes: usize,
) -> Result<Vec<u8>, IsaError> {
    if bpp == 0 || stride_bytes == 0 || raw_pixels.len() != filters.len() * stride_bytes {
        return Err(IsaError::CorruptStream("PNG refilter dimensions mismatch"));
    }
    let rows = filters.len();
    let mut out = vec![0u8; rows * (1 + stride_bytes)];
    let mut prev_row = vec![0u8; stride_bytes];

    for r in 0..rows {
        let ftype = filters[r];
        let cur = &raw_pixels[r * stride_bytes..(r + 1) * stride_bytes];
        let dbase = r * (1 + stride_bytes);
        out[dbase] = ftype;
        let dst = &mut out[dbase + 1..dbase + 1 + stride_bytes];
        for x in 0..stride_bytes {
            let a = if x >= bpp { cur[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
            dst[x] = match ftype {
                0 => cur[x],
                1 => cur[x].wrapping_sub(a),
                2 => cur[x].wrapping_sub(b),
                3 => cur[x].wrapping_sub((((a as u16) + (b as u16)) >> 1) as u8),
                4 => cur[x].wrapping_sub(paeth_predictor(a, b, c)),
                _ => return Err(IsaError::CorruptStream("invalid PNG filter type")),
            };
        }
        prev_row.copy_from_slice(cur);
    }
    Ok(out)
}

pub fn paeth2d_decode(
    filters: &[u8],
    filtered_pixels: &[u8],
    bpp: usize,
    stride_bytes: usize,
    emit_filter_prefix: bool,
) -> Result<Vec<u8>, IsaError> {
    if bpp == 0 || stride_bytes == 0 || filtered_pixels.len() != filters.len() * stride_bytes {
        return Err(IsaError::CorruptStream("Paeth2D invalid dimensions"));
    }
    let rows = filters.len();
    let out_row_len = stride_bytes + usize::from(emit_filter_prefix);
    let mut out = vec![0u8; rows * out_row_len];
    let mut prev_row = vec![0u8; stride_bytes];
    let mut cur_row = vec![0u8; stride_bytes];

    for r in 0..rows {
        let ftype = filters[r];
        let src = &filtered_pixels[r * stride_bytes..(r + 1) * stride_bytes];
        for x in 0..stride_bytes {
            let a = if x >= bpp { cur_row[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };
            cur_row[x] = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add((((a as u16) + (b as u16)) >> 1) as u8),
                4 => src[x].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(IsaError::CorruptStream("invalid PNG scanline filter type")),
            };
        }
        let dst_base = r * out_row_len;
        if emit_filter_prefix {
            out[dst_base] = ftype;
            out[dst_base + 1..dst_base + 1 + stride_bytes].copy_from_slice(&cur_row);
        } else {
            out[dst_base..dst_base + stride_bytes].copy_from_slice(&cur_row);
        }
        prev_row.copy_from_slice(&cur_row);
    }
    Ok(out)
}

/// 100% bijective 8-bit modular YCgCo-R color decorrelation (`[R, G, B (, A)]` <-> `[Y, Cg, Cb (, A)]`).
pub fn ycocg8_encode(pixels: &[u8], channels: usize) -> Vec<u8> {
    if channels != 3 && channels != 4 {
        return pixels.to_vec();
    }
    let mut out = pixels.to_vec();
    for px in out.chunks_exact_mut(channels) {
        let (r, g, b) = (px[0], px[1], px[2]);
        let cg = r.wrapping_sub(g);
        let cb = b.wrapping_sub(g);
        let y = g.wrapping_add(cg.wrapping_add(cb) >> 2);
        px[0] = y;
        px[1] = cg;
        px[2] = cb;
    }
    out
}

pub fn ycocg8_decode(pixels: &[u8], channels: usize) -> Vec<u8> {
    if channels != 3 && channels != 4 {
        return pixels.to_vec();
    }
    let mut out = pixels.to_vec();
    for px in out.chunks_exact_mut(channels) {
        let (y, cg, cb) = (px[0], px[1], px[2]);
        let g = y.wrapping_sub(cg.wrapping_add(cb) >> 2);
        let r = cg.wrapping_add(g);
        let b = cb.wrapping_add(g);
        px[0] = r;
        px[1] = g;
        px[2] = b;
    }
    out
}

// ---------------------------------------------------------------------------
// 0x0F: BcjX86 & 0x10: BcjArm64 (100% unconditionally bijective code filters)
// ---------------------------------------------------------------------------

pub fn bcj_x86_encode(input: &[u8]) -> Vec<u8> {
    let mut out = input.to_vec();
    let mut i = 0usize;
    while i + 5 <= out.len() {
        let b = out[i];
        if b == 0xE8 || b == 0xE9 {
            let rel = u32::from_le_bytes([out[i + 1], out[i + 2], out[i + 3], out[i + 4]]);
            let abs = rel.wrapping_add((i + 5) as u32);
            out[i + 1..i + 5].copy_from_slice(&abs.to_le_bytes());
            i += 5;
        } else {
            i += 1;
        }
    }
    out
}

pub fn bcj_x86_decode(input: &[u8]) -> Vec<u8> {
    let mut out = input.to_vec();
    let mut i = 0usize;
    while i + 5 <= out.len() {
        let b = out[i];
        if b == 0xE8 || b == 0xE9 {
            let abs = u32::from_le_bytes([out[i + 1], out[i + 2], out[i + 3], out[i + 4]]);
            let rel = abs.wrapping_sub((i + 5) as u32);
            out[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
            i += 5;
        } else {
            i += 1;
        }
    }
    out
}

pub fn bcj_arm64_encode(input: &[u8]) -> Vec<u8> {
    let mut out = input.to_vec();
    let words = out.len() / 4;
    for w in 0..words {
        let base = w * 4;
        let insn = u32::from_le_bytes([out[base], out[base + 1], out[base + 2], out[base + 3]]);
        if (insn & 0xFC00_0000) == 0x9400_0000 {
            let imm26 = (insn & 0x03FF_FFFF).wrapping_add(w as u32) & 0x03FF_FFFF;
            let patched = 0x9400_0000 | imm26;
            out[base..base + 4].copy_from_slice(&patched.to_le_bytes());
        }
    }
    out
}

pub fn bcj_arm64_decode(input: &[u8]) -> Vec<u8> {
    let mut out = input.to_vec();
    let words = out.len() / 4;
    for w in 0..words {
        let base = w * 4;
        let insn = u32::from_le_bytes([out[base], out[base + 1], out[base + 2], out[base + 3]]);
        if (insn & 0xFC00_0000) == 0x9400_0000 {
            let imm26 = (insn & 0x03FF_FFFF).wrapping_sub(w as u32) & 0x03FF_FFFF;
            let patched = 0x9400_0000 | imm26;
            out[base..base + 4].copy_from_slice(&patched.to_le_bytes());
        }
    }
    out
}
