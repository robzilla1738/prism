#![forbid(unsafe_code)]

use std::collections::HashMap;

use prism_isa::{write_varint, zig_zag_encode, Opcode};
use prism_vm::stitch::{format_i64, format_scaled_decimal, POW10};
use prism_vm::transforms::bitpack_encode;
use prism_vm::FrameBuilder;

#[derive(Debug)]
pub struct LiftedStreams {
    pub skeleton: Vec<u8>,
    pub tags: Vec<u8>,
    pub int_deltas: Vec<u8>,
    pub float_scales: Vec<u8>,
    pub float_deltas: Vec<u8>,
    pub dict_ids: Vec<u8>,
    pub dict_blob: Vec<u8>,
    pub lifted_tokens: usize,
}

#[inline]
fn is_num_lead_delim(b: u8) -> bool {
    matches!(
        b,
        b':' | b',' | b'[' | b'(' | b'=' | b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'>' | b';' | b'/'
    )
}

#[inline]
fn is_num_tail_delim(b: u8) -> bool {
    matches!(
        b,
        b',' | b'}' | b']' | b')' | b';' | b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'<' | b'/'
    )
}

#[inline]
fn try_parse_canonical_int(slice: &[u8], scratch: &mut Vec<u8>) -> Option<i64> {
    if slice.is_empty() || slice.len() > 19 {
        return None;
    }
    let (neg, digits) = if slice[0] == b'-' {
        if slice.len() < 2 {
            return None;
        }
        (true, &slice[1..])
    } else {
        (false, slice)
    };
    if digits[0] == b'0' && (digits.len() > 1 || neg) {
        return None;
    }
    let mut acc: u64 = 0;
    for &d in digits {
        if !d.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((d - b'0') as u64)?;
    }
    let val: i64 = if neg {
        if acc > (i64::MAX as u64) + 1 {
            return None;
        }
        if acc == (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            -(acc as i64)
        }
    } else {
        if acc > i64::MAX as u64 {
            return None;
        }
        acc as i64
    };

    scratch.clear();
    format_i64(val, scratch);
    if scratch.as_slice() == slice {
        Some(val)
    } else {
        None
    }
}

#[inline]
fn try_parse_canonical_decimal(slice: &[u8], scratch: &mut Vec<u8>) -> Option<(u8, i64)> {
    if slice.len() < 3 || slice.len() > 20 {
        return None;
    }
    let dot_pos = slice.iter().position(|&b| b == b'.')?;
    let int_slice = &slice[..dot_pos];
    let frac_slice = &slice[dot_pos + 1..];
    if int_slice.is_empty() || frac_slice.is_empty() || frac_slice.len() > 9 {
        return None;
    }
    let (neg, int_digits) = if int_slice[0] == b'-' {
        if int_slice.len() < 2 {
            return None;
        }
        (true, &int_slice[1..])
    } else {
        (false, int_slice)
    };
    if int_digits.len() > 1 && int_digits[0] == b'0' {
        return None;
    }
    let mut int_acc: u64 = 0;
    for &d in int_digits {
        if !d.is_ascii_digit() {
            return None;
        }
        int_acc = int_acc.checked_mul(10)?.checked_add((d - b'0') as u64)?;
    }
    let mut frac_acc: u64 = 0;
    for &d in frac_slice {
        if !d.is_ascii_digit() {
            return None;
        }
        frac_acc = frac_acc * 10 + ((d - b'0') as u64);
    }
    let scale = frac_slice.len() as u8;
    let total_abs = int_acc
        .checked_mul(POW10[scale as usize])?
        .checked_add(frac_acc)?;
    if neg && total_abs == 0 {
        return None;
    }
    if total_abs > i64::MAX as u64 {
        return None;
    }
    let val = if neg {
        -(total_abs as i64)
    } else {
        total_abs as i64
    };

    scratch.clear();
    format_scaled_decimal(val, scale, scratch);
    if scratch.as_slice() == slice {
        Some((scale, val))
    } else {
        None
    }
}

pub fn looks_liftable(input: &[u8]) -> bool {
    if input.len() < 128 {
        return false;
    }
    let sample = &input[..input.len().min(4096)];
    let mut ascii_printable = 0usize;
    let mut digits = 0usize;
    let mut delims = 0usize;
    for &b in sample {
        if (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t' {
            ascii_printable += 1;
        }
        if b.is_ascii_digit() {
            digits += 1;
        }
        if matches!(b, b',' | b':' | b'{' | b'}' | b'<' | b'>' | b'"' | b' ') {
            delims += 1;
        }
    }
    ascii_printable * 100 / sample.len() >= 90
        && (digits * 100 / sample.len() >= 8 || delims * 100 / sample.len() >= 12)
}

pub fn lift_structured(input: &[u8]) -> Option<LiftedStreams> {
    if !looks_liftable(input) {
        return None;
    }

    let mut freq: HashMap<&[u8], u32> = HashMap::new();
    let mut i = 0usize;
    while i < input.len() {
        if input[i] == b'"' {
            let start = i + 1;
            let mut end = start;
            let mut clean = true;
            while end < input.len() && end - start <= 48 && input[end] != b'"' {
                let c = input[end];
                if c == b'\\' || c == 0 || c == b'\n' || c == b'\r' {
                    clean = false;
                    break;
                }
                end += 1;
            }
            if clean && end < input.len() && input[end] == b'"' && end - start >= 3 {
                let mut after = end + 1;
                while after < input.len() && (input[after] == b' ' || input[after] == b'\t') {
                    after += 1;
                }
                let is_json_key = after < input.len() && input[after] == b':';
                let slice = &input[start..end];
                let looks_numeric = slice[0].is_ascii_digit() || slice[0] == b'-';
                if !is_json_key && !looks_numeric {
                    let c = freq.entry(slice).or_insert(0);
                    *c = c.saturating_add(1);
                }
                i = end + 1;
                continue;
            }
        } else if (i == 0 || input[i - 1] == b',' || input[i - 1] == b'\t')
            && input[i].is_ascii_alphabetic()
        {
            let start = i;
            let mut end = i + 1;
            while end < input.len()
                && end - start <= 40
                && (input[end].is_ascii_alphanumeric() || input[end] == b'_' || input[end] == b'-')
            {
                end += 1;
            }
            if end - start >= 4
                && (end == input.len() || matches!(input[end], b',' | b'\t' | b'\n' | b'\r'))
            {
                let c = freq.entry(&input[start..end]).or_insert(0);
                *c = c.saturating_add(1);
                i = end;
                continue;
            }
        }
        i += 1;
    }

    let mut cands: Vec<(&[u8], u32)> = freq
        .into_iter()
        .filter(|&(s, count)| {
            let sl = s.len() as u64;
            let cnt = count as u64;
            count >= 3
                && sl.saturating_mul(cnt)
                    >= sl.saturating_add(cnt.saturating_mul(2)).saturating_add(8)
        })
        .collect();
    cands.sort_by(|a, b| {
        let sa = (a.0.len() as u64) * (a.1 as u64);
        let sb = (b.0.len() as u64) * (b.1 as u64);
        sb.cmp(&sa).then_with(|| a.0.cmp(b.0))
    });
    if cands.len() > 2048 {
        cands.truncate(2048);
    }

    let mut dict_map: HashMap<&[u8], u32> = HashMap::with_capacity(cands.len());
    let mut dict_blob = Vec::new();
    if !cands.is_empty() {
        write_varint(cands.len() as u64, &mut dict_blob);
        for (idx, (bytes, _)) in cands.iter().enumerate() {
            dict_map.insert(*bytes, idx as u32);
            write_varint(bytes.len() as u64, &mut dict_blob);
            dict_blob.extend_from_slice(bytes);
        }
    }

    let mut skeleton = Vec::with_capacity(input.len() / 2);
    let mut tags = Vec::with_capacity(input.len() / 8);
    let mut int_deltas = Vec::with_capacity(input.len() / 8);
    let mut float_scales = Vec::with_capacity(input.len() / 16);
    let mut float_deltas = Vec::with_capacity(input.len() / 8);
    let mut dict_ids = Vec::with_capacity(input.len() / 16);

    let mut prev_ints = [[0i64; 16]; 8];
    let mut prev_floats = [[0i64; 16]; 8];
    let mut col_slot = 0usize;
    let mut line_hash = 0u32;
    let mut locked_ctx: Option<usize> = None;
    let mut scratch = Vec::with_capacity(24);
    let mut lifted_tokens = 0usize;

    let push_skel_lit = |b: u8,
                         skel: &mut Vec<u8>,
                         cslot: &mut usize,
                         lhash: &mut u32,
                         lctx: &mut Option<usize>| {
        if b == b'\n' || b == b'\r' {
            *cslot = 0;
            *lhash = 0;
            *lctx = None;
        } else if lctx.is_none() {
            *lhash = lhash.wrapping_mul(31).wrapping_add(b as u32);
        }
        skel.push(b);
    };

    let mut pos = 0usize;
    while pos < input.len() {
        let b = input[pos];
        if b == 0x00 {
            skeleton.push(0x00);
            tags.push(0);
            pos += 1;
            continue;
        }
        if b == b'\n' || b == b'\r' {
            push_skel_lit(b, &mut skeleton, &mut col_slot, &mut line_hash, &mut locked_ctx);
            pos += 1;
            continue;
        }

        if b == b'"' {
            let start = pos + 1;
            let mut end = start;
            let mut clean = true;
            while end < input.len() && end - start <= 48 && input[end] != b'"' {
                let c = input[end];
                if c == b'\\' || c == 0 || c == b'\n' || c == b'\r' {
                    clean = false;
                    break;
                }
                end += 1;
            }
            if clean && end < input.len() && input[end] == b'"' && end > start {
                let inner = &input[start..end];
                if let Some(&did) = dict_map.get(inner) {
                    push_skel_lit(b'"', &mut skeleton, &mut col_slot, &mut line_hash, &mut locked_ctx);
                    let _ctx =
                        *locked_ctx.get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                    skeleton.push(0x00);
                    push_skel_lit(b'"', &mut skeleton, &mut col_slot, &mut line_hash, &mut locked_ctx);
                    tags.push(3);
                    write_varint(did as u64, &mut dict_ids);
                    col_slot += 1;
                    lifted_tokens += 1;
                    pos = end + 1;
                    continue;
                }
            }
        }

        if !dict_map.is_empty()
            && (pos == 0 || input[pos - 1] == b',' || input[pos - 1] == b'\t')
            && b.is_ascii_alphabetic()
        {
            let start = pos;
            let mut end = pos + 1;
            while end < input.len()
                && end - start <= 40
                && (input[end].is_ascii_alphanumeric() || input[end] == b'_' || input[end] == b'-')
            {
                end += 1;
            }
            if end - start >= 4
                && (end == input.len() || matches!(input[end], b',' | b'\t' | b'\n' | b'\r'))
            {
                if let Some(&did) = dict_map.get(&input[start..end]) {
                    let _ctx =
                        *locked_ctx.get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                    skeleton.push(0x00);
                    tags.push(3);
                    write_varint(did as u64, &mut dict_ids);
                    col_slot += 1;
                    lifted_tokens += 1;
                    pos = end;
                    continue;
                }
            }
        }

        let at_lead = pos == 0 || is_num_lead_delim(input[pos - 1]);
        if at_lead
            && (b.is_ascii_digit()
                || (b == b'-' && pos + 1 < input.len() && input[pos + 1].is_ascii_digit()))
        {
            let start = pos;
            let mut end = pos + 1;
            let mut dots = 0usize;
            while end < input.len() && end - start <= 20 {
                let c = input[end];
                if c.is_ascii_digit() {
                    end += 1;
                } else if c == b'.' && dots == 0 {
                    dots += 1;
                    end += 1;
                } else {
                    break;
                }
            }
            let at_tail = end == input.len() || is_num_tail_delim(input[end]);
            if at_tail && end - start >= 2 {
                let cand = &input[start..end];
                if dots == 1 {
                    if let Some((scale, val)) = try_parse_canonical_decimal(cand, &mut scratch) {
                        let ctx = *locked_ctx
                            .get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                        let slot = col_slot & 15;
                        let delta = val.wrapping_sub(prev_floats[ctx][slot]);
                        prev_floats[ctx][slot] = val;
                        skeleton.push(0x00);
                        tags.push(2);
                        float_scales.push(scale);
                        write_varint(zig_zag_encode(delta), &mut float_deltas);
                        col_slot += 1;
                        lifted_tokens += 1;
                        pos = end;
                        continue;
                    }
                } else if dots == 0 {
                    if let Some(val) = try_parse_canonical_int(cand, &mut scratch) {
                        let ctx = *locked_ctx
                            .get_or_insert(((line_hash ^ (line_hash >> 4)) as usize) & 7);
                        let slot = col_slot & 15;
                        let delta = val.wrapping_sub(prev_ints[ctx][slot]);
                        prev_ints[ctx][slot] = val;
                        skeleton.push(0x00);
                        tags.push(1);
                        write_varint(zig_zag_encode(delta), &mut int_deltas);
                        col_slot += 1;
                        lifted_tokens += 1;
                        pos = end;
                        continue;
                    }
                }
            }
        }

        push_skel_lit(b, &mut skeleton, &mut col_slot, &mut line_hash, &mut locked_ctx);
        pos += 1;
    }

    if lifted_tokens < 16 || (input.len() >= 16384 && lifted_tokens * 384 < input.len()) {
        return None;
    }

    Some(LiftedStreams {
        skeleton,
        tags,
        int_deltas,
        float_scales,
        float_deltas,
        dict_ids,
        dict_blob,
        lifted_tokens,
    })
}

pub fn encode_lifted_frame(input: &[u8], chain_limit: usize) -> Option<Vec<u8>> {
    if input.len() > u32::MAX as usize {
        return None;
    }
    let lifted = lift_structured(input)?;
    if lifted.skeleton.len() > u32::MAX as usize
        || lifted.tags.len() > u32::MAX as usize
        || lifted.int_deltas.len() > u32::MAX as usize
        || lifted.float_scales.len() > u32::MAX as usize
        || lifted.float_deltas.len() > u32::MAX as usize
        || lifted.dict_ids.len() > u32::MAX as usize
        || lifted.dict_blob.len() > u32::MAX as usize
    {
        return None;
    }
    let mut fb = FrameBuilder::new();

    let n_skel = fb.add_lz_rans_subgraph(&lifted.skeleton, chain_limit);

    let packed_tags = bitpack_encode(&lifted.tags, 2);
    let n_packed_tags = fb.add_lz_rans_subgraph(&packed_tags, chain_limit / 2 + 4);
    let n_tags = fb.add_node(
        Opcode::Bitpack,
        lifted.tags.len(),
        vec![2],
        vec![n_packed_tags],
    );

    let n_ints = fb.add_lz_rans_subgraph(&lifted.int_deltas, chain_limit / 2 + 4);
    let n_fscales = fb.add_lz_rans_subgraph(&lifted.float_scales, chain_limit / 2 + 4);
    let n_fdels = fb.add_lz_rans_subgraph(&lifted.float_deltas, chain_limit / 2 + 4);
    let n_dids = fb.add_lz_rans_subgraph(&lifted.dict_ids, chain_limit / 2 + 4);
    let n_dblob = fb.add_lz_rans_subgraph(&lifted.dict_blob, chain_limit / 2 + 4);

    fb.add_node(
        Opcode::StitchMask,
        input.len(),
        Vec::new(),
        vec![n_skel, n_tags, n_ints, n_fscales, n_fdels, n_dids, n_dblob],
    );

    Some(fb.finish())
}
