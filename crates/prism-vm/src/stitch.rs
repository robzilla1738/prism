#![forbid(unsafe_code)]

use alloc::vec::Vec;
use prism_isa::{read_varint, zig_zag_decode, IsaError};

pub const POW10: [u64; 10] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

#[inline]
pub fn format_u64(mut v: u64, out: &mut Vec<u8>) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while v > 0 {
        pos -= 1;
        buf[pos] = b'0' + ((v % 10) as u8);
        v /= 10;
    }
    out.extend_from_slice(&buf[pos..20]);
}

#[inline]
pub fn format_i64(v: i64, out: &mut Vec<u8>) {
    if v < 0 {
        out.push(b'-');
        format_u64(v.unsigned_abs(), out);
    } else {
        format_u64(v as u64, out);
    }
}

#[inline]
pub fn format_scaled_decimal(val: i64, scale: u8, out: &mut Vec<u8>) {
    let s = (scale as usize).min(9);
    if s == 0 {
        format_i64(val, out);
        return;
    }
    let neg = val < 0;
    let abs = val.unsigned_abs();
    let p10 = POW10[s];
    let int_part = abs / p10;
    let frac_part = abs % p10;
    if neg {
        out.push(b'-');
    }
    format_u64(int_part, out);
    out.push(b'.');
    let mut digits = [b'0'; 9];
    let mut rem = frac_part;
    for k in (0..s).rev() {
        digits[k] = b'0' + ((rem % 10) as u8);
        rem /= 10;
    }
    out.extend_from_slice(&digits[..s]);
}

/// `0x0C StitchMask`: 1-pass deterministic Skeleton-Value inverse stitcher with
/// 8-way Line-Prefix Context x 16-Column Delta Predictors (separating alternating record types like `v` vs `vn` vs `f`).
pub fn stitch_mask_decode(
    skeleton: &[u8],
    tags: &[u8],
    int_deltas: &[u8],
    float_scales: &[u8],
    float_deltas: &[u8],
    dict_ids: &[u8],
    dict_blob: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, IsaError> {
    let mut dcur = 0usize;
    let dict_count = if dict_blob.is_empty() {
        0
    } else {
        usize::try_from(read_varint(dict_blob, &mut dcur)?)
            .map_err(|_| IsaError::CorruptStream("stitch dict count overflow"))?
    };
    if dict_count > dict_blob.len().saturating_sub(dcur) {
        return Err(IsaError::UnexpectedEof);
    }
    let mut dict_entries: Vec<&[u8]> = Vec::with_capacity(dict_count.min(65536));
    for _ in 0..dict_count {
        let len = usize::try_from(read_varint(dict_blob, &mut dcur)?)
            .map_err(|_| IsaError::CorruptStream("stitch dict entry length overflow"))?;
        let end = dcur.checked_add(len).ok_or(IsaError::UnexpectedEof)?;
        if end > dict_blob.len() {
            return Err(IsaError::UnexpectedEof);
        }
        dict_entries.push(&dict_blob[dcur..end]);
        dcur = end;
    }

    let mut out = Vec::with_capacity(expected_len);
    let mut tag_idx = 0usize;
    let mut icur = 0usize;
    let mut fscur = 0usize;
    let mut fdcur = 0usize;
    let mut idcur = 0usize;

    let mut prev_ints = [[0i64; 16]; 8];
    let mut prev_floats = [[0i64; 16]; 8];
    let mut col_slot = 0usize;
    let mut line_hash = 0u32;
    let mut locked_ctx: Option<usize> = None;

    for &b in skeleton {
        if b == b'\n' || b == b'\r' {
            col_slot = 0;
            line_hash = 0;
            locked_ctx = None;
            out.push(b);
            continue;
        }
        if b != 0x00 {
            if locked_ctx.is_none() {
                line_hash = line_hash.wrapping_mul(31).wrapping_add(b as u32);
            }
            out.push(b);
            continue;
        }

        if tag_idx >= tags.len() {
            return Err(IsaError::CorruptStream("StitchMask tag underrun"));
        }
        let tag = tags[tag_idx];
        tag_idx += 1;

        match tag {
            0 => {
                out.push(0x00);
            }
            1 => {
                let ctx = *locked_ctx.get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                let slot = col_slot & 15;
                let delta = zig_zag_decode(read_varint(int_deltas, &mut icur)?);
                let val = prev_ints[ctx][slot].wrapping_add(delta);
                prev_ints[ctx][slot] = val;
                format_i64(val, &mut out);
                col_slot += 1;
            }
            2 => {
                if fscur >= float_scales.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let scale = float_scales[fscur];
                fscur += 1;
                if scale == 0 || scale > 9 {
                    return Err(IsaError::CorruptStream("StitchMask invalid decimal scale"));
                }
                let ctx = *locked_ctx.get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                let slot = col_slot & 15;
                let delta = zig_zag_decode(read_varint(float_deltas, &mut fdcur)?);
                let val = prev_floats[ctx][slot].wrapping_add(delta);
                prev_floats[ctx][slot] = val;
                format_scaled_decimal(val, scale, &mut out);
                col_slot += 1;
            }
            3 => {
                let _ctx = *locked_ctx.get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                let id = read_varint(dict_ids, &mut idcur)? as usize;
                let tok = *dict_entries
                    .get(id)
                    .ok_or(IsaError::CorruptStream("StitchMask dict index out of bounds"))?;
                out.extend_from_slice(tok);
                col_slot += 1;
            }
            _ => return Err(IsaError::CorruptStream("StitchMask unknown slot tag")),
        }
    }

    if out.len() != expected_len {
        return Err(IsaError::CorruptStream("StitchMask output size mismatch"));
    }
    Ok(out)
}
