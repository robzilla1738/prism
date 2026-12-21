//! Self-contained, zero-static-dictionary reversible grammar & UTF-8 transforms for PZS v7.
//!
//! All learned dictionaries are stored strictly inside `meta` and charged in full to the
//! compressed stream. Every decoder is non-recursive, overflow-checked, and enforces exact
//! output bounds (`expected_len`).
//!
//! Modes:
//! - `MODE_UTF8_CP` (1): sorted delta-coded dense UTF-8 codepoint remap (`0x80..=0xFE`,
//!   raw escape `0xFF`). Turns Cyrillic/Greek/Arabic 2-byte characters into 1 byte each
//!   and CJK 3-byte characters into 1-2 bytes each, multiplying effective BWT/LZ context order.
//! - `MODE_REPAIR` (2): hierarchical free-byte Re-Pair grammar using strictly unused byte
//!   codes (zero escapes, zero expansion of existing bytes). Rules expand in one acyclic
//!   forward pass into a flat bounded arena (`MAX_RULE_LEN = 64`), avoiding recursion and
//!   zip-bomb amplification.
#![forbid(unsafe_code)]

use std::collections::HashMap;

pub const MODE_UTF8_CP: u8 = 1;
pub const MODE_REPAIR: u8 = 2;

const UTF8_ESC: u8 = 0xFF;
const UTF8_CODE_BASE: u8 = 0x80;
const UTF8_CODE_SLOTS: usize = 127; // 0x80..=0xFE
const UTF8_MAX_LEADS: usize = 48;
const MIN_UTF8_LEN: usize = 8 * 1024;
const MIN_REPAIR_LEN: usize = 32 * 1024;
const MAX_REPAIR_RULES: usize = 180;
const MAX_RULE_LEN: usize = 64;
const MAX_ARENA_BYTES: usize = 16 * 1024;
const MAX_UTF8_DICT_ENTRIES: usize = UTF8_CODE_SLOTS + UTF8_MAX_LEADS * 256;

#[inline]
fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let b = *data
            .get(*pos)
            .ok_or_else(|| "truncated grammar varint".to_string())?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err("grammar varint overflow".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 0 && b == 0 {
                return Err("non-canonical grammar varint".to_string());
            }
            return Ok(v);
        }
        shift += 7;
    }
    Err("grammar varint overflow".to_string())
}

/// Validates a UTF-8 byte sequence starting at `pos`, returning `(scalar, byte_len)`.
/// Rejects overlong encodings, UTF-16 surrogates, and scalars above `0x10FFFF`.
#[inline(always)]
fn decode_utf8_multibyte(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let b0 = *data.get(pos)?;
    if (0xC2..=0xDF).contains(&b0) {
        let b1 = *data.get(pos + 1)?;
        if (b1 & 0xC0) != 0x80 {
            return None;
        }
        let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
        return Some((cp, 2));
    }
    if (0xE0..=0xEF).contains(&b0) {
        let b1 = *data.get(pos + 1)?;
        let b2 = *data.get(pos + 2)?;
        if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
            return None;
        }
        let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        if cp < 0x800 || (0xD800..=0xDFFF).contains(&cp) {
            return None;
        }
        return Some((cp, 3));
    }
    if (0xF0..=0xF4).contains(&b0) {
        let b1 = *data.get(pos + 1)?;
        let b2 = *data.get(pos + 2)?;
        let b3 = *data.get(pos + 3)?;
        if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
            return None;
        }
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((b1 & 0x3F) as u32) << 12)
            | (((b2 & 0x3F) as u32) << 6)
            | ((b3 & 0x3F) as u32);
        if !(0x10000..=0x10FFFF).contains(&cp) {
            return None;
        }
        return Some((cp, 4));
    }
    None
}

/// Fast O(1) stack-only probe checking whether `input` looks like UTF-8 text (including
/// Cyrillic, Greek, Arabic, CJK, and mixed Latin/Emoji). Samples up to `4 KiB`.
pub fn is_utf8_text(input: &[u8]) -> bool {
    if input.len() < 256 {
        return false;
    }
    let mut sampled = 0usize;
    let mut valid_text = 0usize;
    let mut bad = 0usize;
    let mut nul = 0usize;

    let mut scan = |chunk: &[u8]| {
        let mut i = 0usize;
        // Trim leading partial continuation bytes inside interior windows.
        while i < chunk.len() && (chunk[i] & 0xC0) == 0x80 && i < 3 {
            i += 1;
        }
        let start = i;
        while i < chunk.len() {
            let b = chunk[i];
            if b < 0x80 {
                if (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t') {
                    valid_text += 1;
                } else if b == 0 {
                    nul += 1;
                } else {
                    bad += 1;
                }
                i += 1;
            } else if let Some((_, n)) = decode_utf8_multibyte(chunk, i) {
                valid_text += n;
                i += n;
            } else if i + 4 > chunk.len() && (0xC2..=0xF4).contains(&b) {
                // Truncated tail at sample window boundary.
                break;
            } else {
                bad += 1;
                i += 1;
            }
        }
        sampled += i.saturating_sub(start);
    };

    if input.len() <= 4096 {
        scan(input);
    } else {
        let win = 512usize;
        let stride = (input.len() - win) / 7;
        for k in 0..8 {
            let off = (k * stride).min(input.len() - win);
            scan(&input[off..off + win]);
        }
    }

    nul == 0 && sampled >= 128 && bad * 100 <= sampled * 2 && valid_text * 100 >= sampled * 90
}

/// Fast O(1) probe selecting the best reversible transform in `grammar.rs` (if any).
pub fn probe(input: &[u8]) -> Option<u8> {
    if input.len() >= MIN_UTF8_LEN && is_utf8_text(input) {
        let win = input.len().min(2048);
        let head_hi = input[..win].iter().filter(|&&b| b >= 0x80).count();
        let mid_start = input.len() / 2;
        let mid = &input[mid_start..(mid_start + 2048).min(input.len())];
        let mid_hi = mid.iter().filter(|&&b| b >= 0x80).count();
        if (head_hi + mid_hi) * 100 >= (win + mid.len()) * 12 {
            return Some(MODE_UTF8_CP);
        }
    }
    if input.len() >= MIN_REPAIR_LEN {
        let mut used = [false; 256];
        let win = input.len().min(2048);
        for &b in &input[..win] {
            if b == 0 {
                return None;
            }
            used[b as usize] = true;
        }
        if input.len() >= 4096 {
            let mid = input.len() / 2;
            for &b in &input[mid..(mid + 2048).min(input.len())] {
                if b == 0 {
                    return None;
                }
                used[b as usize] = true;
            }
        }
        if used.iter().filter(|&&u| !u).count() >= 16 {
            return Some(MODE_REPAIR);
        }
    }
    None
}

/// Applies the requested transform, returning `(transformed, meta)` if it shrinks or helps.
#[allow(dead_code)]
pub fn forward(input: &[u8], mode: u8) -> Option<(Vec<u8>, Vec<u8>)> {
    match mode {
        MODE_UTF8_CP => utf8_cp_forward(input),
        MODE_REPAIR => repair_forward(input, MAX_REPAIR_RULES),
        _ => None,
    }
}

/// Reverses a transform produced by `forward` with strict bounds and integrity checks.
pub fn inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mode = *meta
        .first()
        .ok_or_else(|| "empty grammar meta".to_string())?;
    match mode {
        MODE_UTF8_CP => utf8_cp_inverse(transformed, meta, expected_len),
        MODE_REPAIR => repair_inverse(transformed, meta, expected_len),
        _ => Err(format!("unknown grammar mode {mode}")),
    }
}

// ---------- Mode 1: sorted delta-coded dense UTF-8 codepoint remap ----------

#[inline(always)]
fn encode_utf8_scalar(cp: u32) -> ([u8; 4], u8) {
    let mut buf = [0u8; 4];
    let ch = char::from_u32(cp).unwrap();
    let n = ch.encode_utf8(&mut buf).len();
    (buf, n as u8)
}

fn write_cp_deltas(out: &mut Vec<u8>, sorted: &[u32]) {
    write_varint(out, sorted.len() as u64);
    let mut prev = 0u32;
    for (idx, &cp) in sorted.iter().enumerate() {
        let delta = if idx == 0 { cp } else { cp - prev - 1 };
        write_varint(out, delta as u64);
        prev = cp;
    }
}

fn read_cp_deltas(data: &[u8], pos: &mut usize, max_count: usize) -> Result<Vec<u32>, String> {
    let count = usize::try_from(read_varint(data, pos)?)
        .map_err(|_| "grammar utf8 count overflow".to_string())?;
    if count > max_count {
        return Err("grammar utf8 count exceeds slot limit".to_string());
    }
    let mut out = Vec::with_capacity(count);
    let mut prev = 0u32;
    for idx in 0..count {
        let delta = u32::try_from(read_varint(data, pos)?)
            .map_err(|_| "grammar utf8 delta overflow".to_string())?;
        let cp = if idx == 0 {
            delta
        } else {
            prev.checked_add(1)
                .and_then(|v| v.checked_add(delta))
                .ok_or_else(|| "grammar utf8 codepoint overflow".to_string())?
        };
        if cp < 0x80 || cp > 0x10FFFF || (0xD800..=0xDFFF).contains(&cp) {
            return Err("grammar utf8 invalid codepoint".to_string());
        }
        out.push(cp);
        prev = cp;
    }
    Ok(out)
}

pub fn utf8_cp_forward(input: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < MIN_UTF8_LEN {
        return None;
    }
    let mut counts: HashMap<u32, (u32, u8)> = HashMap::new();
    let mut multi_bytes = 0usize;
    let mut i = 0usize;
    while i < input.len() {
        if input[i] < 0x80 {
            i += 1;
            continue;
        }
        if let Some((cp, n)) = decode_utf8_multibyte(input, i) {
            let e = counts.entry(cp).or_insert((0, n as u8));
            e.0 += 1;
            multi_bytes += n;
            i += n;
        } else {
            i += 1;
        }
    }
    if counts.is_empty() || multi_bytes < 256 {
        return None;
    }

    let mut items: Vec<(u32, u32, u8)> = counts
        .into_iter()
        .map(|(cp, (cnt, len))| (cnt, cp, len))
        .collect();
    items.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let total_u = items.len();
    let (n1, n_lead) = if total_u <= UTF8_CODE_SLOTS {
        (total_u, 0usize)
    } else {
        let mut best = (UTF8_CODE_SLOTS, 0usize, isize::MIN);
        for nl in 0..=UTF8_MAX_LEADS {
            let k1 = UTF8_CODE_SLOTS - nl;
            let k2 = k1 + nl * 256;
            let mut gain = 0isize;
            for (idx, &(cnt, _, orig_len)) in items.iter().enumerate() {
                let enc_len = if idx < k1 {
                    1isize
                } else if idx < k2 {
                    2isize
                } else {
                    1 + orig_len as isize
                };
                gain += cnt as isize * (orig_len as isize - enc_len);
            }
            let est_dict = (k1 + (total_u - k1).min(nl * 256)) as isize * 2;
            let net = gain - est_dict;
            if net > best.2 {
                best = (k1, nl, net);
            }
        }
        (best.0, best.1)
    };

    let mut c1: Vec<u32> = items.iter().take(n1).map(|x| x.1).collect();
    c1.sort_unstable();
    let max_c2 = n_lead * 256;
    let mut c2: Vec<u32> = items.iter().skip(n1).take(max_c2).map(|x| x.1).collect();
    c2.sort_unstable();

    let mut map1: HashMap<u32, u8> = HashMap::with_capacity(c1.len());
    for (idx, &cp) in c1.iter().enumerate() {
        map1.insert(cp, UTF8_CODE_BASE + idx as u8);
    }
    let lead_base = UTF8_CODE_BASE + n1 as u8;
    let mut map2: HashMap<u32, (u8, u8)> = HashMap::with_capacity(c2.len());
    for (idx, &cp) in c2.iter().enumerate() {
        map2.insert(cp, (lead_base + (idx / 256) as u8, (idx % 256) as u8));
    }

    let mut out = Vec::with_capacity(input.len());
    i = 0;
    while i < input.len() {
        let b0 = input[i];
        if b0 < 0x80 {
            out.push(b0);
            i += 1;
            continue;
        }
        if let Some((cp, n)) = decode_utf8_multibyte(input, i) {
            if let Some(&code) = map1.get(&cp) {
                out.push(code);
                i += n;
                continue;
            }
            if let Some(&(l, s)) = map2.get(&cp) {
                out.push(l);
                out.push(s);
                i += n;
                continue;
            }
        }
        out.push(UTF8_ESC);
        out.push(b0);
        i += 1;
    }

    let mut meta = Vec::with_capacity(4 + (c1.len() + c2.len()) * 2);
    meta.push(MODE_UTF8_CP);
    meta.push(n_lead as u8);
    write_cp_deltas(&mut meta, &c1);
    if n_lead > 0 {
        write_cp_deltas(&mut meta, &c2);
    }
    if out.len() + meta.len() + 64 >= input.len() {
        return None;
    }
    Some((out, meta))
}

#[inline(always)]
fn swar_hi_mask(w: u64) -> u64 {
    w & 0x8080_8080_8080_8080
}

pub fn utf8_cp_inverse(
    transformed: &[u8],
    meta: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    if meta.len() < 3 || meta[0] != MODE_UTF8_CP {
        return Err("invalid grammar utf8 meta".to_string());
    }
    let n_lead = meta[1] as usize;
    if n_lead > UTF8_MAX_LEADS {
        return Err("grammar utf8 lead count overflow".to_string());
    }
    let mut pos = 2usize;
    let c1 = read_cp_deltas(meta, &mut pos, UTF8_CODE_SLOTS - n_lead)?;
    let n1 = c1.len();
    let c2 = if n_lead > 0 {
        let max_c2 = (n_lead * 256).min(MAX_UTF8_DICT_ENTRIES);
        read_cp_deltas(meta, &mut pos, max_c2)?
    } else {
        Vec::new()
    };
    if pos != meta.len() {
        return Err("trailing bytes in grammar utf8 meta".to_string());
    }

    let mut lut1 = [[0u8; 4]; UTF8_CODE_SLOTS];
    let mut len1 = [0u8; UTF8_CODE_SLOTS];
    for (i, &cp) in c1.iter().enumerate() {
        let (bytes, n) = encode_utf8_scalar(cp);
        lut1[i] = bytes;
        len1[i] = n;
    }
    let mut lut2 = Vec::with_capacity(c2.len());
    for &cp in &c2 {
        lut2.push(encode_utf8_scalar(cp));
    }

    let lead_base = UTF8_CODE_BASE as usize + n1;
    let lead_end = lead_base + n_lead;

    let mut out = vec![0u8; expected_len];
    let mut op = 0usize;
    let mut i = 0usize;
    let blen = transformed.len();
    while i < blen {
        let run_start = i;
        while i + 8 <= blen {
            let w = u64::from_le_bytes(transformed[i..i + 8].try_into().unwrap());
            let m = swar_hi_mask(w);
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                break;
            }
            i += 8;
        }
        if i + 8 > blen {
            while i < blen && transformed[i] < 0x80 {
                i += 1;
            }
        }
        if i > run_start {
            let run = i - run_start;
            if run > expected_len - op {
                return Err("grammar utf8 output overrun".to_string());
            }
            out[op..op + run].copy_from_slice(&transformed[run_start..i]);
            op += run;
            if i >= blen {
                break;
            }
        }
        let b = transformed[i];
        i += 1;
        if b == UTF8_ESC {
            let raw = *transformed
                .get(i)
                .ok_or_else(|| "truncated grammar utf8 escape".to_string())?;
            i += 1;
            if op >= expected_len {
                return Err("grammar utf8 output overrun".to_string());
            }
            out[op] = raw;
            op += 1;
        } else if (b as usize) < lead_base {
            let slot = (b - UTF8_CODE_BASE) as usize;
            let n = len1[slot] as usize;
            if n > expected_len - op {
                return Err("grammar utf8 output overrun".to_string());
            }
            out[op..op + n].copy_from_slice(&lut1[slot][..n]);
            op += n;
        } else if (b as usize) < lead_end {
            let s = *transformed
                .get(i)
                .ok_or_else(|| "truncated grammar utf8 pair".to_string())?;
            i += 1;
            let idx = ((b as usize) - lead_base) * 256 + s as usize;
            let &(bytes, n_u8) = lut2
                .get(idx)
                .ok_or_else(|| "grammar utf8 pair index out of bounds".to_string())?;
            let n = n_u8 as usize;
            if n > expected_len - op {
                return Err("grammar utf8 output overrun".to_string());
            }
            out[op..op + n].copy_from_slice(&bytes[..n]);
            op += n;
        } else {
            return Err("grammar utf8 unassigned code".to_string());
        }
    }
    if op != expected_len {
        return Err("grammar utf8 output length mismatch".to_string());
    }
    Ok(out)
}

// ---------- Mode 2: hierarchical free-byte Re-Pair grammar ----------

pub fn repair_forward(input: &[u8], max_rules: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < MIN_REPAIR_LEN {
        return None;
    }
    let mut used = [false; 256];
    for &b in input {
        used[b as usize] = true;
    }
    let free: Vec<u8> = (0u8..=255).filter(|&b| !used[b as usize]).collect();
    if free.len() < 4 {
        return None;
    }
    let limit = free.len().min(max_rules.min(MAX_REPAIR_RULES));
    let min_cnt = (input.len() / 24_000).clamp(16, 64) as u32;
    let base_batch = if input.len() >= 1024 * 1024 {
        12
    } else if input.len() >= 256 * 1024 {
        6
    } else {
        2
    };

    let mut buf = input.to_vec();
    let mut next_buf = Vec::with_capacity(buf.len());
    let mut counts = vec![0u32; 256 * 256];
    let mut map = vec![0u16; 256 * 256];
    let mut sym_len = [1u8; 256];
    let mut codes = Vec::with_capacity(limit);
    let mut r_a = Vec::with_capacity(limit);
    let mut r_b = Vec::with_capacity(limit);
    let mut arena_used = 0usize;
    let mut fi = 0usize;

    while fi < limit && buf.len() >= 128 {
        let batch = if fi < 96 { base_batch } else { base_batch.min(4) };
        counts.fill(0);
        let mut i = 0usize;
        let len = buf.len();
        while i + 1 < len {
            let a = buf[i];
            let b = buf[i + 1];
            counts[((a as usize) << 8) | b as usize] += 1;
            // Skip overlapping middle byte on triple runs (`aaa`).
            if a == b && i + 2 < len && buf[i + 2] == a {
                i += 2;
            } else {
                i += 1;
            }
        }

        let mut picked: Vec<(u8, u8, u8)> = Vec::with_capacity(batch);
        if batch == 1 {
            let mut best_p = 0usize;
            let mut best_c = 0u32;
            for (p, &c) in counts.iter().enumerate() {
                if c > best_c {
                    let a = p >> 8;
                    let b = p & 0xFF;
                    let el = sym_len[a] as usize + sym_len[b] as usize;
                    if el <= MAX_RULE_LEN && arena_used + el <= MAX_ARENA_BYTES {
                        best_c = c;
                        best_p = p;
                    }
                }
            }
            if best_c < min_cnt {
                break;
            }
            let a = (best_p >> 8) as usize;
            let b = (best_p & 0xFF) as usize;
            let code = free[fi];
            let el = sym_len[a] as usize + sym_len[b] as usize;
            fi += 1;
            arena_used += el;
            sym_len[code as usize] = el as u8;
            map[best_p] = code as u16 + 1;
            picked.push((code, a as u8, b as u8));
        } else {
            let mut top: Vec<(u32, u16)> = Vec::with_capacity(128);
            for (p, &c) in counts.iter().enumerate() {
                if c >= min_cnt {
                    top.push((c, p as u16));
                }
            }
            if top.is_empty() {
                break;
            }
            let keep = top.len().min(batch * 8 + 16);
            if keep < top.len() {
                top.select_nth_unstable_by(keep - 1, |x, y| {
                    y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1))
                });
                top.truncate(keep);
            }
            top.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
            let mut busy = [false; 256];
            let take = batch.min(limit - fi);
            for &(_, p) in &top {
                let a = (p >> 8) as u8;
                let b = p as u8;
                if busy[a as usize] || busy[b as usize] {
                    continue;
                }
                let el = sym_len[a as usize] as usize + sym_len[b as usize] as usize;
                if el > MAX_RULE_LEN || arena_used + el > MAX_ARENA_BYTES {
                    continue;
                }
                busy[a as usize] = true;
                busy[b as usize] = true;
                let code = free[fi];
                fi += 1;
                arena_used += el;
                sym_len[code as usize] = el as u8;
                map[p as usize] = code as u16 + 1;
                picked.push((code, a, b));
                if picked.len() >= take {
                    break;
                }
            }
            if picked.is_empty() {
                break;
            }
        }

        next_buf.clear();
        let mut j = 0usize;
        while j < len {
            if j + 1 < len {
                let p = ((buf[j] as usize) << 8) | buf[j + 1] as usize;
                let mc = map[p];
                if mc != 0 {
                    next_buf.push((mc - 1) as u8);
                    j += 2;
                    continue;
                }
            }
            next_buf.push(buf[j]);
            j += 1;
        }
        for &(code, a, b) in &picked {
            map[((a as usize) << 8) | b as usize] = 0;
            codes.push(code);
            r_a.push(a);
            r_b.push(b);
        }
        std::mem::swap(&mut buf, &mut next_buf);
    }

    if codes.is_empty() {
        return None;
    }
    let mut meta = Vec::with_capacity(2 + codes.len() * 3);
    meta.push(MODE_REPAIR);
    meta.push(codes.len() as u8);
    meta.extend_from_slice(&codes);
    meta.extend_from_slice(&r_a);
    meta.extend_from_slice(&r_b);

    if buf.len() + meta.len() + 64 >= input.len() {
        return None;
    }
    Some((buf, meta))
}

pub fn repair_inverse(
    transformed: &[u8],
    meta: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    if meta.len() < 2 || meta[0] != MODE_REPAIR {
        return Err("invalid grammar repair meta".to_string());
    }
    let n_rules = meta[1] as usize;
    if n_rules == 0 || n_rules > MAX_REPAIR_RULES {
        return Err("grammar repair rule count out of bounds".to_string());
    }
    let need = 2 + n_rules * 3;
    if meta.len() != need {
        return Err("grammar repair meta length mismatch".to_string());
    }
    let codes = &meta[2..2 + n_rules];
    let r_a = &meta[2 + n_rules..2 + n_rules * 2];
    let r_b = &meta[2 + n_rules * 2..need];

    let mut arena = Vec::with_capacity(256 + n_rules * 8);
    let mut off = [0u16; 256];
    let mut len = [1u8; 256];
    let mut slot8 = [[0u8; 8]; 256];
    let mut defined = [false; 256];
    for b in 0..256 {
        off[b] = b as u16;
        slot8[b][0] = b as u8;
        arena.push(b as u8);
    }

    // Strict forward DAG order guarantees acyclicity and bounded expansion (<= MAX_RULE_LEN).
    for i in 0..n_rules {
        let code = codes[i] as usize;
        let a = r_a[i] as usize;
        let b = r_b[i] as usize;
        if defined[code] || a == code || b == code {
            return Err("grammar repair invalid or duplicate rule".to_string());
        }
        let la = len[a] as usize;
        let lb = len[b] as usize;
        let total = la + lb;
        if total > MAX_RULE_LEN || arena.len() + total > MAX_ARENA_BYTES + 256 {
            return Err("grammar repair rule expansion exceeds bound".to_string());
        }
        let start = arena.len();
        let oa = off[a] as usize;
        let ob = off[b] as usize;
        arena.extend_from_within(oa..oa + la);
        arena.extend_from_within(ob..ob + lb);
        if total <= 8 {
            slot8[code][..total].copy_from_slice(&arena[start..start + total]);
        }
        off[code] = start as u16;
        len[code] = total as u8;
        defined[code] = true;
    }

    let mut slot_u64 = [0u64; 256];
    for b in 0..256 {
        slot_u64[b] = u64::from_le_bytes(slot8[b]);
    }
    let mut out = vec![0u8; expected_len];
    let mut op = 0usize;
    let mut i = 0usize;
    let tlen = transformed.len();
    // Branch-minimal fast path: single 8-byte store for every symbol with len <= 8 (~98%+).
    if let Some(fast_out) = expected_len.checked_sub(8) {
        while i < tlen && op <= fast_out {
            let b = transformed[i] as usize;
            i += 1;
            let el = len[b] as usize;
            if el <= 8 {
                out[op..op + 8].copy_from_slice(&slot_u64[b].to_le_bytes());
            } else {
                if el > expected_len - op {
                    return Err("grammar repair output overrun".to_string());
                }
                let oa = off[b] as usize;
                out[op..op + el].copy_from_slice(&arena[oa..oa + el]);
            }
            op += el;
        }
    }
    while i < tlen {
        let b = transformed[i] as usize;
        i += 1;
        let el = len[b] as usize;
        if el > expected_len - op {
            return Err("grammar repair output overrun".to_string());
        }
        if el == 1 {
            out[op] = slot8[b][0];
        } else {
            let oa = off[b] as usize;
            out[op..op + el].copy_from_slice(&arena[oa..oa + el]);
        }
        op += el;
    }
    if op != expected_len {
        return Err("grammar repair output length mismatch".to_string());
    }
    Ok(out)
}
