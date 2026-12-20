//! Fast, UTF-8-safe reversible text/code/web pre-transform for PZS v7.
//! Replaces legacy 78-pass `ALPHABET=100` BPE (`text.rs` v4) with single-pass transforms:
//! - Mode 1 (`MODE_UTF8`): maps frequent 2-byte UTF-8 chars / 3-byte prefixes to `0x81..=0xFF`
//!   (escape `0x80`), leaving ASCII `0x00..=0x7F` 1:1 untouched.
//! - Mode 2 (`MODE_WORD_DICT`): single-pass boundary-aligned word/tag/CSS/JSON token dictionary
//!   assigned strictly to UNUSED byte codes (zero escapes, zero expansion of existing bytes!).
//! - Mode 3 (`MODE_FOLD`): single-stream soft-wrap/indent folding handling spaces, `\t`, `\r\n`,
//!   with break widths packed directly inside `meta` (zero second PZS frame!).
//! - Mode 4 (`MODE_FOLD_DICT`): combined `MODE_FOLD` + `MODE_WORD_DICT` in one fast pass.
#![forbid(unsafe_code)]

pub const MODE_UTF8: u8 = 1;
pub const MODE_WORD_DICT: u8 = 2;
pub const MODE_FOLD: u8 = 3;
pub const MODE_FOLD_DICT: u8 = 4;

const MIN_TEXT_LEN: usize = 16_384;
const ESC_UTF8: u8 = 0xC0; // invalid UTF-8 lead byte; leaves 0x80..=0xBF continuations unescaped!
const MIN_FOLD_LINE: usize = 64;
const MAX_FOLD_LINE: usize = 128;
const MAX_INDENT: usize = 16;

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
    loop {
        let b = *data.get(*pos).ok_or_else(|| "truncated varint".to_string())?;
        *pos += 1;
        if shift >= 64 || (shift == 63 && b > 1) || (b == 0 && shift > 0) {
            return Err("invalid varint".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
    }
}

#[inline]
fn read_len(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    usize::try_from(read_varint(data, pos)?).map_err(|_| "varint len overflow".to_string())
}

/// Fast O(1) sample probe (<= 4 KiB total: 2 KiB head + 2 KiB mid for large inputs, zero heap allocs).
pub fn probe(input: &[u8]) -> Option<u8> {
    if input.len() < MIN_TEXT_LEN {
        return None;
    }
    let head_len = input.len().min(2048);
    let sample = &input[..head_len];
    let mut used = [false; 256];
    let mut high = 0usize;
    let mut lead_hi = 0usize;
    let mut line_len = 0usize;
    let mut lines = 0usize;
    let mut foldable = 0usize;
    for &b in sample {
        if b == 0 {
            return None;
        }
        used[b as usize] = true;
        if b >= 0x80 {
            high += 1;
            if (0xC2..=0xF4).contains(&b) {
                lead_hi += 1;
            }
        }
        if b == b'\n' {
            lines += 1;
            if (MIN_FOLD_LINE..=MAX_FOLD_LINE).contains(&line_len) {
                foldable += 1;
            }
            line_len = 0;
        } else {
            line_len += 1;
        }
    }
    let mut sampled_bytes = head_len;
    let mut mid_high = high;
    let mut mid_lead = lead_hi;
    let mut fold_lines = lines;
    let mut fold_hits = foldable;
    if input.len() >= 4096 {
        let mid_start = input.len() / 2;
        let mid = &input[mid_start..(mid_start + 2048).min(input.len())];
        sampled_bytes += mid.len();
        let mut mh = 0usize;
        let mut ml = 0usize;
        let mut seen_nl = false;
        let mut mlen = 0usize;
        for &b in mid {
            if b == 0 {
                return None;
            }
            used[b as usize] = true;
            if b >= 0x80 {
                mh += 1;
                if (0xC2..=0xF4).contains(&b) {
                    ml += 1;
                }
            }
            if b == b'\n' {
                if seen_nl {
                    fold_lines += 1;
                    if (MIN_FOLD_LINE..=MAX_FOLD_LINE).contains(&mlen) {
                        fold_hits += 1;
                    }
                } else {
                    seen_nl = true;
                }
                mlen = 0;
            } else if seen_nl {
                mlen += 1;
            }
        }
        mid_high += mh;
        mid_lead += ml;
    }
    if mid_high * 100 >= sampled_bytes * 12 && mid_lead >= 32 {
        return Some(MODE_UTF8);
    }

    let free_codes = used.iter().filter(|&&u| !u).count();
    let avg_line = if lines > 0 { sample.len() / lines } else { sample.len() };
    let is_minified = lines < 4 || avg_line > 512;
    let has_fold = fold_lines >= 6 && fold_hits * 100 >= fold_lines * 12;

    if has_fold && free_codes >= 32 {
        Some(MODE_FOLD_DICT)
    } else if has_fold {
        Some(MODE_FOLD)
    } else if (!is_minified && free_codes >= 48) || free_codes >= 96 {
        Some(MODE_WORD_DICT)
    } else {
        None
    }
}

// ---------- Mode 1: UTF-8 2-byte char / 3-byte prefix remap ----------
// Uses 0xC0 as escape (illegal in UTF-8) and assigns codes 0xC1..=0xFF (63 entries) to the
// top (lead, cont1) pairs. Both ASCII (0x00..=0x7F) AND trailing UTF-8 continuation bytes
// (0x80..=0xBF) pass through 1:1 with ZERO escape overhead!

fn utf8_forward(input: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut counts = [0u32; 64 * 64];
    let mut high_bytes = 0usize;
    let mut i = 0usize;
    while i < input.len() {
        let b0 = input[i];
        if b0 < 0x80 {
            i += 1;
            continue;
        }
        high_bytes += 1;
        if (0xC2..=0xF4).contains(&b0) && i + 1 < input.len() {
            let b1 = input[i + 1];
            if (0x80..=0xBF).contains(&b1) {
                counts[((b0 - 0xC0) as usize) * 64 + ((b1 - 0x80) as usize)] += 1;
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    if high_bytes < 256 {
        return None;
    }
    let mut cands: Vec<(u32, u16)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c >= 16)
        .map(|(idx, &c)| (c, idx as u16))
        .collect();
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    cands.truncate(63); // codes 0xC1..=0xFF
    if cands.is_empty() {
        return None;
    }

    let mut lut = [0u8; 64 * 64];
    let mut dict = Vec::with_capacity(1 + cands.len() * 2);
    dict.push(cands.len() as u8);
    for (rank, &(_, idx)) in cands.iter().enumerate() {
        lut[idx as usize] = 0xC1u8 + rank as u8;
        dict.push(0xC0 + (idx >> 6) as u8);
        dict.push(0x80 + (idx & 63) as u8);
    }

    let mut out = Vec::with_capacity(input.len() + dict.len());
    i = 0;
    while i < input.len() {
        let b0 = input[i];
        if b0 < 0xC0 {
            out.push(b0);
            i += 1;
            continue;
        }
        if (0xC2..=0xF4).contains(&b0) && i + 1 < input.len() {
            let b1 = input[i + 1];
            if (0x80..=0xBF).contains(&b1) {
                let code = lut[((b0 - 0xC0) as usize) * 64 + ((b1 - 0x80) as usize)];
                if code != 0 {
                    out.push(code);
                    i += 2;
                    continue;
                }
            }
        }
        out.push(ESC_UTF8);
        out.push(b0);
        i += 1;
    }
    if out.len() + dict.len() + (input.len() / 64) >= input.len() {
        return None;
    }
    // Store tiny dict inline at end of `transformed` so outer LZ/ANS compresses it too.
    let mut meta = Vec::with_capacity(4);
    meta.push(MODE_UTF8);
    write_varint(&mut meta, dict.len() as u64);
    out.extend_from_slice(&dict);
    Some((out, meta))
}

#[inline]
fn swar_hi_mask(w: u64) -> u64 {
    w & 0x8080_8080_8080_8080
}

#[inline]
fn swar_ge_c0_mask(w: u64) -> u64 {
    let hi = w & 0xC0C0_C0C0_C0C0_C0C0;
    hi & (hi << 1) & 0x8080_8080_8080_8080
}

fn utf8_inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut pos = 1usize;
    let dict_len = read_len(meta, &mut pos)?;
    if pos != meta.len() || dict_len > transformed.len() || dict_len < 3 {
        return Err("invalid utf8 meta bounds".to_string());
    }
    let (body, dict_bytes) = transformed.split_at(transformed.len() - dict_len);
    let count = dict_bytes[0] as usize;
    if count == 0 || count > 63 || dict_bytes.len() != 1 + count * 2 {
        return Err("invalid utf8 dict meta".to_string());
    }
    let mut dict = [[0u8; 2]; 64];
    for i in 0..count {
        dict[i + 1] = [dict_bytes[1 + i * 2], dict_bytes[2 + i * 2]];
    }
    let mut out = vec![0u8; expected_len];
    let mut op = 0usize;
    let mut i = 0usize;
    let blen = body.len();
    while i < blen {
        // Fast SWAR skip across contiguous bytes < 0xC0 (ASCII + UTF-8 continuations).
        let run_start = i;
        while i + 8 <= blen {
            let w = u64::from_le_bytes(body[i..i + 8].try_into().unwrap());
            let m = swar_ge_c0_mask(w);
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                break;
            }
            i += 8;
        }
        if i + 8 > blen {
            while i < blen && body[i] < 0xC0 {
                i += 1;
            }
        }
        if i > run_start {
            let run = i - run_start;
            if run > expected_len - op {
                return Err("utf8 output overrun".to_string());
            }
            out[op..op + run].copy_from_slice(&body[run_start..i]);
            op += run;
            if i >= blen {
                break;
            }
        }
        let b = body[i];
        if b == ESC_UTF8 {
            let raw = *body.get(i + 1).ok_or_else(|| "utf8 trunc escape".to_string())?;
            if op >= expected_len {
                return Err("utf8 output overrun".to_string());
            }
            out[op] = raw;
            op += 1;
            i += 2;
        } else {
            let slot = (b - 0xC0) as usize;
            if slot > count || 2 > expected_len - op {
                return Err("utf8 bad code or overrun".to_string());
            }
            let pair = dict[slot];
            out[op] = pair[0];
            out[op + 1] = pair[1];
            op += 2;
            i += 1;
        }
    }
    if op != expected_len {
        return Err("utf8 length mismatch".to_string());
    }
    Ok(out)
}

// ---------- Mode 3 helper: single-stream soft-wrap / indent fold ----------

#[inline]
fn indent_len(line: &[u8]) -> (usize, u8) {
    if line.first() == Some(&b'\t') {
        let n = line.iter().take(MAX_INDENT).take_while(|&&b| b == b'\t').count();
        (n, b'\t')
    } else {
        let n = line.iter().take(MAX_INDENT).take_while(|&&b| b == b' ').count();
        (n, b' ')
    }
}

fn fold_single(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut body = Vec::with_capacity(data.len());
    let mut breaks = Vec::with_capacity(data.len() / 64 + 16);
    let mut lines = data.split(|&b| b == b'\n').peekable();
    let mut skip = 0usize;
    let mut joins = 0usize;
    while let Some(raw_line) = lines.next() {
        let is_crlf = raw_line.ends_with(b"\r");
        let line = if is_crlf {
            &raw_line[..raw_line.len() - 1]
        } else {
            raw_line
        };
        body.extend_from_slice(&line[skip.min(line.len())..]);
        skip = 0;
        let (pad, pad_byte) = indent_len(line);
        if line.len() >= MIN_FOLD_LINE && pad < MAX_INDENT {
            let join = line.len() <= MAX_FOLD_LINE
                && !is_crlf
                && lines.peek().is_some_and(|next| {
                    let next_nl_stripped = next.strip_suffix(b"\r").unwrap_or(next);
                    if next_nl_stripped.len() <= pad {
                        return false;
                    }
                    let (np, nb) = indent_len(next_nl_stripped);
                    np == pad && (pad == 0 || nb == pad_byte) && !next.ends_with(b"\r")
                });
            if join {
                let w = (line.len() - pad - 1) as u8;
                breaks.push(w);
                body.push(b' ');
                skip = pad;
                joins += 1;
                continue;
            }
            // Also support CRLF-to-CRLF wraps with bit 7 set in width ((w - 1) | 0x80).
            let join_crlf = line.len() <= MAX_FOLD_LINE
                && is_crlf
                && lines.peek().is_some_and(|next| {
                    if !next.ends_with(b"\r") || next.len() <= pad + 1 {
                        return false;
                    }
                    let (np, nb) = indent_len(&next[..next.len() - 1]);
                    np == pad && (pad == 0 || nb == pad_byte)
                });
            if join_crlf {
                let w = (line.len() - pad - 1) as u8;
                breaks.push(w | 0x80);
                body.push(b' ');
                skip = pad;
                joins += 1;
                continue;
            }
            breaks.push(0);
        }
        if is_crlf {
            body.push(b'\r');
        }
        if lines.peek().is_some() {
            body.push(b'\n');
        }
    }
    if joins <= data.len() / 256 || joins < 16 {
        return None;
    }
    // Compact zero-RLE encoding for `breaks` directly in `meta` (no second PZS frame!).
    let mut packed = Vec::with_capacity(breaks.len() / 2 + 8);
    let mut i = 0usize;
    while i < breaks.len() {
        if breaks[i] == 0 {
            let mut z = 1usize;
            while i + z < breaks.len() && breaks[i + z] == 0 && z < 127 {
                z += 1;
            }
            packed.push(0);
            packed.push(z as u8);
            i += z;
        } else {
            packed.push(breaks[i]);
            i += 1;
        }
    }
    // Only keep if packed breaks are strictly smaller than saved indent/newline bytes.
    if body.len() + packed.len() >= data.len() {
        return None;
    }
    Some((body, packed))
}

#[inline]
fn line_len_swar(data: &[u8]) -> usize {
    let mut chunks = data.chunks_exact(8);
    let mut offset = 0;
    for chunk in &mut chunks {
        let x = u64::from_le_bytes(chunk.try_into().unwrap()) ^ 0x0a0a_0a0a_0a0a_0a0a;
        let mask = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if mask != 0 {
            return offset + mask.trailing_zeros() as usize / 8;
        }
        offset += 8;
    }
    offset + chunks.remainder().iter().take_while(|&&b| b != b'\n').count()
}

fn unfold_single(body: &[u8], packed: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    // Expand zero-RLE breaks directly via cursor without allocating a `Vec<u8>`.
    let mut pi = 0usize;
    let mut zrun = 0usize;
    let mut next_break = || -> Result<u8, String> {
        if zrun > 0 {
            zrun -= 1;
            return Ok(0);
        }
        let b = *packed.get(pi).ok_or_else(|| "fold breaks underrun".to_string())?;
        pi += 1;
        if b == 0 {
            let z = *packed.get(pi).ok_or_else(|| "fold zrun trunc".to_string())? as usize;
            pi += 1;
            if z == 0 {
                return Err("fold zero zrun".to_string());
            }
            zrun = z - 1;
            Ok(0)
        } else {
            Ok(b)
        }
    };

    let mut out = Vec::with_capacity(expected_len);
    let mut start = 0usize;
    let mut copied = 0usize;
    while start < body.len() {
        let raw_end = start + line_len_swar(&body[start..]);
        let line_crlf = raw_end > start && body[raw_end - 1] == b'\r';
        let end = if line_crlf { raw_end - 1 } else { raw_end };
        if end - start >= MIN_FOLD_LINE {
            let (pad, _) = indent_len(&body[start..end]);
            let mut text = start + pad;
            while pad < MAX_INDENT && end - text + pad >= MIN_FOLD_LINE {
                let code = next_break()?;
                if code == 0 {
                    break;
                }
                let is_crlf = (code & 0x80) != 0;
                let n = ((code & 0x7F) as usize) + 1;
                let at = text + n;
                let add_cr = usize::from(is_crlf);
                if !(MIN_FOLD_LINE..=MAX_FOLD_LINE).contains(&(n + pad))
                    || at + 1 >= end
                    || body[at] != b' '
                    || out.len() + (at - copied) + add_cr + 1 + pad > expected_len
                {
                    return Err("invalid fold break".to_string());
                }
                out.extend_from_slice(&body[copied..at]);
                if is_crlf {
                    out.push(b'\r');
                }
                out.push(b'\n');
                out.extend_from_slice(&body[start..start + pad]);
                copied = at + 1;
                text = copied;
            }
        }
        start = raw_end + 1;
    }
    if zrun != 0 || pi != packed.len() || out.len() + (body.len() - copied) != expected_len {
        return Err("fold size mismatch".to_string());
    }
    out.extend_from_slice(&body[copied..]);
    Ok(out)
}

// ---------- Mode 2 helper: zero-escape unused-byte word/tag dictionary ----------

const fn build_word_lut() -> [bool; 256] {
    let mut t = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        let u = b as u8;
        t[b] = u.is_ascii_alphanumeric() || u == b'_' || u == b'-';
        b += 1;
    }
    t
}

const fn build_trail_lut(wide: bool) -> [bool; 256] {
    let mut t = [false; 256];
    t[b' ' as usize] = true;
    t[b':' as usize] = true;
    t[b'=' as usize] = true;
    t[b'"' as usize] = true;
    t[b'/' as usize] = true;
    t[b'>' as usize] = true;
    t[b'.' as usize] = true;
    if wide {
        t[b'\'' as usize] = true;
        t[b';' as usize] = true;
        t[b'(' as usize] = true;
        t[b',' as usize] = true;
        t[b'{' as usize] = true;
        t[b'}' as usize] = true;
        t[b'!' as usize] = true;
    }
    t
}

const WORD_LUT: [bool; 256] = build_word_lut();
const TRAIL_NARROW: [bool; 256] = build_trail_lut(false);
const TRAIL_WIDE: [bool; 256] = build_trail_lut(true);

#[inline]
fn is_word_byte(b: u8) -> bool {
    WORD_LUT[b as usize]
}

#[inline]
fn fnv1a(bytes: &[u8]) -> usize {
    let mut h = 0x811c_9dc5u32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h as usize
}

/// Extract modular boundary-aligned word/CSS/JS/HTML token slice at `data[pos..]`.
#[inline]
fn is_trail_delim(b: u8, wide: bool) -> bool {
    if wide {
        TRAIL_WIDE[b as usize]
    } else {
        TRAIL_NARROW[b as usize]
    }
}

#[inline]
fn match_word_token(data: &[u8], pos: usize, wide: bool) -> usize {
    let b = data[pos];
    if is_word_byte(b) {
        let mut e = pos + 1;
        let span = if wide { 26 } else { 22 };
        let max_e = (pos + span).min(data.len());
        while e < max_e && is_word_byte(data[e]) {
            e += 1;
        }
        let len = e - pos;
        if len >= 3 && e < data.len() && is_trail_delim(data[e], wide) {
            return len + 1;
        }
        if len >= 4 {
            return len;
        }
    } else if wide && b == b'.' && pos + 3 < data.len() && is_word_byte(data[pos + 1]) {
        let mut e = pos + 2;
        let max_e = (pos + 21).min(data.len());
        while e < max_e && is_word_byte(data[e]) {
            e += 1;
        }
        if e - pos >= 4 {
            return e - pos;
        }
    } else if wide && b == b'!' && pos + 3 < data.len() && data[pos + 1].is_ascii_alphabetic() {
        let mut e = pos + 2;
        let max_e = (pos + 16).min(data.len());
        while e < max_e && data[e].is_ascii_alphabetic() {
            e += 1;
        }
        if e - pos >= 4 {
            return e - pos;
        }
    } else if b == b' ' {
        // Common indentation runs (4..=8 spaces).
        let mut e = pos;
        let max_e = (pos + 8).min(data.len());
        while e < max_e && data[e] == b' ' {
            e += 1;
        }
        let len = e - pos;
        if len >= 4 {
            return len;
        }
    } else if b == b'<' && pos + 3 < data.len() {
        // HTML tags like `<div>`, `</span>`, `<code>`.
        let mut e = pos + 1;
        if data[e] == b'/' {
            e += 1;
        }
        let start_name = e;
        let max_e = (pos + 14).min(data.len());
        while e < max_e && data[e].is_ascii_alphanumeric() {
            e += 1;
        }
        if e > start_name && e < data.len() && (data[e] == b'>' || data[e] == b' ') {
            return e + 1 - pos;
        }
    }
    0
}

fn is_wide_token_input(input: &[u8]) -> bool {
    let sample = &input[..input.len().min(4096)];
    let mut lines = 0usize;
    let mut css_punct = 0usize;
    for &b in sample {
        if b == b'\n' {
            lines += 1;
        } else if b == b'{' || b == b';' {
            css_punct += 1;
        }
    }
    let avg_line = if lines > 0 { sample.len() / lines } else { sample.len() };
    lines < 4 || avg_line > 512 || css_punct >= 24
}

fn word_dict_forward(input: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() > u32::MAX as usize {
        return None;
    }
    let wide = is_wide_token_input(input);
    let min_tok = if wide { 4 } else { 3 };
    let max_tok = if wide { 28 } else { 23 };
    let min_cnt = if wide { 12 } else { 16 };

    // 4-way unrolled byte-presence scan (zero-escape invariant requires scanning full input).
    let mut used = [false; 256];
    let mut uc = input.chunks_exact(4);
    for c in &mut uc {
        used[c[0] as usize] = true;
        used[c[1] as usize] = true;
        used[c[2] as usize] = true;
        used[c[3] as usize] = true;
    }
    for &b in uc.remainder() {
        used[b as usize] = true;
    }
    let free: Vec<u8> = (0x80u8..=0xFF)
        .chain(0u8..0x20)
        .chain(0x7Fu8..0x80)
        .chain(0x20u8..0x7F)
        .filter(|&b| !used[b as usize])
        .collect();
    if free.len() < 16 {
        return None;
    }

    // Train dictionary on <=128 KiB (full input when <=128 KiB, else 4x32 KiB spread samples).
    const HT_SIZE: usize = 4_096;
    let mut ht_off = [u32::MAX; HT_SIZE];
    let mut ht_len = [0u8; HT_SIZE];
    let mut ht_cnt = [0u32; HT_SIZE];
    let sampled = input.len() > 128 * 1024;
    let sample_ranges: [(usize, usize); 4] = if sampled {
        let len = input.len();
        let w = 32 * 1024;
        [
            (0, w),
            (len / 3, (len / 3 + w).min(len)),
            ((len * 2) / 3, ((len * 2) / 3 + w).min(len)),
            (len - w, len),
        ]
    } else {
        [(0, input.len()), (0, 0), (0, 0), (0, 0)]
    };
    let mut sampled_bytes = 0usize;
    for &(start, end) in &sample_ranges {
        if start >= end {
            continue;
        }
        sampled_bytes += end - start;
        let mut pos = start;
        let mut prev_word = false;
        while pos < end {
            let b = input[pos];
            if !prev_word {
                let tlen = match_word_token(&input[..end], pos, wide);
                if tlen >= min_tok && tlen <= max_tok {
                    let tok = &input[pos..pos + tlen];
                    let mut slot = fnv1a(tok) & (HT_SIZE - 1);
                    let mut probes = 0;
                    while probes < 12 {
                        let existing = ht_off[slot];
                        if existing == u32::MAX {
                            ht_off[slot] = pos as u32;
                            ht_len[slot] = tlen as u8;
                            ht_cnt[slot] = 1;
                            break;
                        }
                        let eo = existing as usize;
                        let el = ht_len[slot] as usize;
                        if el == tlen && &input[eo..eo + el] == tok {
                            ht_cnt[slot] += 1;
                            break;
                        }
                        slot = (slot + 1) & (HT_SIZE - 1);
                        probes += 1;
                    }
                    pos += tlen;
                    prev_word = is_word_byte(input[pos - 1]);
                    continue;
                }
            }
            prev_word = is_word_byte(b);
            pos += 1;
        }
    }

    let eff_min_cnt = if sampled {
        (min_cnt * sampled_bytes / input.len()).max(3)
    } else {
        min_cnt
    };
    let mut occupied = 0usize;
    let mut cands: Vec<(usize, u32, u8)> = Vec::new();
    for slot in 0..HT_SIZE {
        let off = ht_off[slot];
        if off == u32::MAX {
            continue;
        }
        occupied += 1;
        let len = ht_len[slot] as usize;
        let cnt = ht_cnt[slot] as usize;
        let est_cnt = if sampled {
            cnt.saturating_mul(input.len()) / sampled_bytes.max(1)
        } else {
            cnt
        };
        let gain = est_cnt.saturating_mul(len.saturating_sub(1));
        if cnt >= eff_min_cnt && gain > len + 32 {
            cands.push((gain - (len + 2), off, len as u8));
        }
    }
    if cands.is_empty() || (input.len() >= 131_072 && occupied < 180) {
        return None;
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max_entries = free.len().min(128);
    cands.truncate(max_entries);

    // Compact L1-resident open-addressed lookup table + start-byte filter for fast span-copy emit.
    const ENC_HT: usize = 512;
    let mut enc_slot = [u8::MAX; ENC_HT];
    let mut enc_toks: Vec<(&[u8], u8)> = Vec::with_capacity(cands.len());
    let mut start_mask = [false; 256];
    let mut dict_meta = Vec::with_capacity(1 + cands.len() * 10);
    dict_meta.push(cands.len() as u8);
    for (i, &(_, off, len)) in cands.iter().enumerate() {
        let code = free[i];
        let tok = &input[off as usize..off as usize + len as usize];
        start_mask[tok[0] as usize] = true;
        dict_meta.push(code);
        dict_meta.push(len);
        dict_meta.extend_from_slice(tok);
        let mut slot = fnv1a(tok) & (ENC_HT - 1);
        while enc_slot[slot] != u8::MAX {
            slot = (slot + 1) & (ENC_HT - 1);
        }
        enc_slot[slot] = i as u8;
        enc_toks.push((tok, code));
    }

    // Pass 2: fast single-pass emit with zero escapes & bulk literal span copies!
    let mut out = Vec::with_capacity(input.len());
    let mut pos = 0usize;
    let mut lit_start = 0usize;
    let mut prev_word = false;
    let in_len = input.len();
    while pos < in_len {
        let b = input[pos];
        if !prev_word && start_mask[b as usize] {
            let tlen = match_word_token(input, pos, wide);
            if tlen >= min_tok && tlen <= max_tok {
                let tok = &input[pos..pos + tlen];
                let mut slot = fnv1a(tok) & (ENC_HT - 1);
                let mut hit = None;
                while enc_slot[slot] != u8::MAX {
                    let (entry, code) = enc_toks[enc_slot[slot] as usize];
                    if entry == tok {
                        hit = Some(code);
                        break;
                    }
                    slot = (slot + 1) & (ENC_HT - 1);
                }
                if let Some(code) = hit {
                    if pos > lit_start {
                        out.extend_from_slice(&input[lit_start..pos]);
                    }
                    out.push(code);
                    pos += tlen;
                    lit_start = pos;
                    prev_word = WORD_LUT[input[pos - 1] as usize];
                    continue;
                }
            }
        }
        prev_word = WORD_LUT[b as usize];
        pos += 1;
    }
    if lit_start < in_len {
        out.extend_from_slice(&input[lit_start..]);
    }

    // Require meaningful raw shrinkage (> 4%) so minified JS/CSS don't pay entropy overhead.
    if out.len() + dict_meta.len() + (input.len() / 25) >= input.len() {
        return None;
    }
    Some((out, dict_meta))
}

fn parse_word_dict<'a>(
    dict_meta: &'a [u8],
) -> Result<([Option<&'a [u8]>; 256], bool, bool, usize), String> {
    let count = *dict_meta.first().ok_or_else(|| "trunc word dict".to_string())? as usize;
    if count == 0 || count > 255 {
        return Err("invalid word dict count".to_string());
    }
    let mut table: [Option<&'a [u8]>; 256] = [None; 256];
    let mut all_high = true;
    let mut has_nl = false;
    let mut max_tok = 0usize;
    let mut pos = 1usize;
    for _ in 0..count {
        let code = *dict_meta.get(pos).ok_or_else(|| "trunc word code".to_string())? as usize;
        let len = *dict_meta.get(pos + 1).ok_or_else(|| "trunc word len".to_string())? as usize;
        pos += 2;
        if len == 0 || len > 64 || table[code].is_some() {
            return Err("invalid word entry".to_string());
        }
        let s = dict_meta
            .get(pos..pos + len)
            .ok_or_else(|| "trunc word bytes".to_string())?;
        pos += len;
        if code < 0x80 {
            all_high = false;
        }
        if s.contains(&b'\n') {
            has_nl = true;
        }
        if len > max_tok {
            max_tok = len;
        }
        table[code] = Some(s);
    }
    if pos != dict_meta.len() {
        return Err("trailing word dict bytes".to_string());
    }
    Ok((table, all_high, has_nl, max_tok))
}

/// Build branchless L1D-resident 32-byte expansion table (`8 KiB`): literals map to length 1.
fn build_slot32(table: &[Option<&[u8]>; 256]) -> (Box<[[u8; 32]; 256]>, [u8; 256]) {
    let mut slots = Box::new([[0u8; 32]; 256]);
    let mut lens = [1u8; 256];
    for b in 0..256usize {
        if let Some(exp) = table[b] {
            slots[b][..exp.len()].copy_from_slice(exp);
            lens[b] = exp.len() as u8;
        } else {
            slots[b][0] = b as u8;
        }
    }
    (slots, lens)
}

fn word_dict_inverse(
    transformed: &[u8],
    dict_meta: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    let (table, all_high, _, max_tok) = parse_word_dict(dict_meta)?;
    let mut out = vec![0u8; expected_len];
    let mut op = 0usize;
    let tlen = transformed.len();
    let mut i = 0usize;
    if all_high {
        let (slots, lens) = if max_tok <= 32 {
            let (s, l) = build_slot32(&table);
            (Some(s), l)
        } else {
            (None, [1u8; 256])
        };
        while i < tlen {
            let run_start = i;
            while i + 8 <= tlen {
                let w = u64::from_le_bytes(transformed[i..i + 8].try_into().unwrap());
                let m = swar_hi_mask(w);
                if m != 0 {
                    i += (m.trailing_zeros() >> 3) as usize;
                    break;
                }
                i += 8;
            }
            if i + 8 > tlen {
                while i < tlen && transformed[i] < 0x80 {
                    i += 1;
                }
            }
            if i > run_start {
                let run = i - run_start;
                if run > expected_len - op {
                    return Err("word dict overrun".to_string());
                }
                out[op..op + run].copy_from_slice(&transformed[run_start..i]);
                op += run;
                if i >= tlen {
                    break;
                }
            }
            let b = transformed[i] as usize;
            if let Some(ref s32) = slots {
                if expected_len - op >= 32 {
                    let el = lens[b] as usize;
                    if el > expected_len - op {
                        return Err("word dict exp overrun".to_string());
                    }
                    out[op..op + 32].copy_from_slice(&s32[b]);
                    op += el;
                    i += 1;
                    continue;
                }
            }
            if let Some(exp) = table[b] {
                if exp.len() > expected_len - op {
                    return Err("word dict exp overrun".to_string());
                }
                out[op..op + exp.len()].copy_from_slice(exp);
                op += exp.len();
            } else {
                if op >= expected_len {
                    return Err("word dict overrun".to_string());
                }
                out[op] = b as u8;
                op += 1;
            }
            i += 1;
        }
    } else if max_tok <= 32 {
        // Branchless zero-memcpy L1D expansion loop (handles mixed high + low control codes!).
        let (slots, lens) = build_slot32(&table);
        while i < tlen && expected_len - op >= 32 {
            let b = transformed[i] as usize;
            out[op..op + 32].copy_from_slice(&slots[b]);
            op += lens[b] as usize;
            i += 1;
        }
        while i < tlen {
            let b = transformed[i] as usize;
            if let Some(exp) = table[b] {
                if exp.len() > expected_len - op {
                    return Err("word dict exp overrun".to_string());
                }
                out[op..op + exp.len()].copy_from_slice(exp);
                op += exp.len();
            } else {
                if op >= expected_len {
                    return Err("word dict overrun".to_string());
                }
                out[op] = b as u8;
                op += 1;
            }
            i += 1;
        }
    } else {
        let mut lit_start = 0usize;
        while i < tlen {
            let b = transformed[i];
            if let Some(exp) = table[b as usize] {
                if i > lit_start {
                    let run = i - lit_start;
                    if run > expected_len - op {
                        return Err("word dict overrun".to_string());
                    }
                    out[op..op + run].copy_from_slice(&transformed[lit_start..i]);
                    op += run;
                }
                if exp.len() > expected_len - op {
                    return Err("word dict exp overrun".to_string());
                }
                out[op..op + exp.len()].copy_from_slice(exp);
                op += exp.len();
                lit_start = i + 1;
            }
            i += 1;
        }
        if lit_start < tlen {
            let run = tlen - lit_start;
            if run > expected_len - op {
                return Err("word dict tail overrun".to_string());
            }
            out[op..op + run].copy_from_slice(&transformed[lit_start..]);
            op += run;
        }
    }
    if op != expected_len {
        return Err("word dict length mismatch".to_string());
    }
    Ok(out)
}

/// Fused single-pass `word_dict` + `unfold` inverse: expands dictionary tokens straight into `out`
/// via branchless 32-byte L1D slots and unfolds each wrapped line while hot (zero intermediate `body`!).
fn fold_dict_inverse_fused(
    t_body: &[u8],
    packed: &[u8],
    dm: &[u8],
    body_len: usize,
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    let (table, _, has_nl, max_tok) = parse_word_dict(dm)?;
    if has_nl || max_tok > 32 || table[b'\n' as usize].is_some() {
        let body = word_dict_inverse(t_body, dm, body_len)?;
        return unfold_single(&body, packed, expected_len);
    }
    let (slots, lens) = build_slot32(&table);

    let mut pi = 0usize;
    let mut zrun = 0usize;
    let mut out = vec![0u8; expected_len];
    let mut tmp_line = Vec::<u8>::with_capacity(2048);
    let mut op = 0usize;
    let mut expanded_len = 0usize;
    let mut line_start = 0usize;
    let mut i = 0usize;
    let tlen = t_body.len();

    #[inline]
    fn next_break_inline(packed: &[u8], pi: &mut usize, zrun: &mut usize) -> Result<u8, String> {
        if *zrun > 0 {
            *zrun -= 1;
            return Ok(0);
        }
        let b = *packed.get(*pi).ok_or_else(|| "fold breaks underrun".to_string())?;
        *pi += 1;
        if b == 0 {
            let z = *packed.get(*pi).ok_or_else(|| "fold zrun trunc".to_string())? as usize;
            *pi += 1;
            if z == 0 {
                return Err("fold zero zrun".to_string());
            }
            *zrun = z - 1;
            Ok(0)
        } else {
            Ok(b)
        }
    }

    #[inline]
    fn unfold_cur_line(
        out: &mut [u8],
        tmp: &mut Vec<u8>,
        line_start: usize,
        op: &mut usize,
        expected_len: usize,
        packed: &[u8],
        pi: &mut usize,
        zrun: &mut usize,
    ) -> Result<(), String> {
        let raw_len = *op - line_start;
        let line_crlf = raw_len > 0 && out[*op - 1] == b'\r';
        let end = if line_crlf { raw_len - 1 } else { raw_len };
        if end < MIN_FOLD_LINE {
            return Ok(());
        }
        let (pad, _) = indent_len(&out[line_start..line_start + end]);
        if pad >= MAX_INDENT {
            return Ok(());
        }
        let first_code = next_break_inline(packed, pi, zrun)?;
        if first_code == 0 {
            return Ok(());
        }
        tmp.clear();
        tmp.extend_from_slice(&out[line_start..line_start + raw_len]);
        let mut dst = line_start;
        let mut copied = 0usize;
        let mut text = pad;
        let mut code = first_code;
        loop {
            let is_crlf = (code & 0x80) != 0;
            let n = ((code & 0x7F) as usize) + 1;
            let at = text + n;
            let add_cr = usize::from(is_crlf);
            if !(MIN_FOLD_LINE..=MAX_FOLD_LINE).contains(&(n + pad))
                || at + 1 >= end
                || tmp[at] != b' '
                || (at - copied) + add_cr + 1 + pad > expected_len - dst
            {
                return Err("invalid fold break".to_string());
            }
            let seg = at - copied;
            out[dst..dst + seg].copy_from_slice(&tmp[copied..at]);
            dst += seg;
            if is_crlf {
                out[dst] = b'\r';
                dst += 1;
            }
            out[dst] = b'\n';
            dst += 1;
            out[dst..dst + pad].copy_from_slice(&tmp[..pad]);
            dst += pad;
            copied = at + 1;
            text = copied;
            if end - text + pad < MIN_FOLD_LINE {
                break;
            }
            code = next_break_inline(packed, pi, zrun)?;
            if code == 0 {
                break;
            }
        }
        let tail = raw_len - copied;
        if tail > expected_len - dst {
            return Err("invalid fold break".to_string());
        }
        out[dst..dst + tail].copy_from_slice(&tmp[copied..raw_len]);
        *op = dst + tail;
        Ok(())
    }

    // Fast path: hoist headroom checks (32B) and inline `next_break` (zero `dyn FnMut`).
    while i < tlen {
        let mut safe_steps = (expected_len - op).min(body_len - expanded_len) / 32;
        if safe_steps > 0 {
            let lim = (i + safe_steps).min(tlen);
            while i < lim {
                let b = t_body[i];
                i += 1;
                if b == b'\n' {
                    unfold_cur_line(&mut out, &mut tmp_line, line_start, &mut op, expected_len, packed, &mut pi, &mut zrun)?;
                    if op >= expected_len {
                        return Err("fold dict nl overrun".to_string());
                    }
                    out[op] = b'\n';
                    op += 1;
                    expanded_len += 1;
                    line_start = op;
                    break;
                }
                let bu = b as usize;
                out[op..op + 32].copy_from_slice(&slots[bu]);
                let el = lens[bu] as usize;
                op += el;
                expanded_len += el;
                safe_steps -= 1;
            }
            let _ = safe_steps;
            continue;
        }
        let b = t_body[i];
        i += 1;
        if b == b'\n' {
            unfold_cur_line(&mut out, &mut tmp_line, line_start, &mut op, expected_len, packed, &mut pi, &mut zrun)?;
            if expanded_len >= body_len || op >= expected_len {
                return Err("fold dict nl overrun".to_string());
            }
            out[op] = b'\n';
            op += 1;
            expanded_len += 1;
            line_start = op;
        } else {
            let bu = b as usize;
            let el = lens[bu] as usize;
            if el > body_len - expanded_len || el > expected_len - op {
                return Err("word dict exp overrun".to_string());
            }
            out[op..op + el].copy_from_slice(&slots[bu][..el]);
            op += el;
            expanded_len += el;
        }
    }
    if op > line_start {
        unfold_cur_line(&mut out, &mut tmp_line, line_start, &mut op, expected_len, packed, &mut pi, &mut zrun)?;
    }
    if expanded_len != body_len || zrun != 0 || pi != packed.len() || op != expected_len {
        return Err("fold size mismatch".to_string());
    }
    Ok(out)
}

// ---------- public API ----------
// Note: dictionary & fold-break side streams are appended to `transformed` so the outer
// compressor shrinks them for free, while `meta` stays ~5–16 bytes (zero second PZS frame!).

pub fn forward(input: &[u8], mode: u8) -> Option<(Vec<u8>, Vec<u8>)> {
    if input.len() < MIN_TEXT_LEN {
        return None;
    }
    match mode {
        MODE_UTF8 => utf8_forward(input),
        MODE_WORD_DICT => {
            let (mut out, dm) = word_dict_forward(input)?;
            let mut meta = Vec::with_capacity(8);
            meta.push(MODE_WORD_DICT);
            write_varint(&mut meta, dm.len() as u64);
            out.extend_from_slice(&dm);
            Some((out, meta))
        }
        MODE_FOLD => {
            let (mut body, packed) = fold_single(input)?;
            let mut meta = Vec::with_capacity(8);
            meta.push(MODE_FOLD);
            write_varint(&mut meta, packed.len() as u64);
            body.extend_from_slice(&packed);
            Some((body, meta))
        }
        MODE_FOLD_DICT => {
            let fold = fold_single(input);
            let (body_ref, packed) = match &fold {
                Some((b, p)) => (b.as_slice(), Some(p.as_slice())),
                None => (input, None),
            };
            let dict = word_dict_forward(body_ref);
            match (packed, dict) {
                (Some(p), Some((mut out, dm))) => {
                    let mut meta = Vec::with_capacity(20);
                    meta.push(MODE_FOLD_DICT);
                    write_varint(&mut meta, body_ref.len() as u64);
                    write_varint(&mut meta, p.len() as u64);
                    write_varint(&mut meta, dm.len() as u64);
                    out.extend_from_slice(p);
                    out.extend_from_slice(&dm);
                    Some((out, meta))
                }
                (Some(_), None) => {
                    let (mut body, p) = fold.unwrap();
                    let mut meta = Vec::with_capacity(8);
                    meta.push(MODE_FOLD);
                    write_varint(&mut meta, p.len() as u64);
                    body.extend_from_slice(&p);
                    Some((body, meta))
                }
                (None, Some((mut out, dm))) => {
                    let mut meta = Vec::with_capacity(8);
                    meta.push(MODE_WORD_DICT);
                    write_varint(&mut meta, dm.len() as u64);
                    out.extend_from_slice(&dm);
                    Some((out, meta))
                }
                (None, None) => None,
            }
        }
        _ => None,
    }
}

pub fn inverse(transformed: &[u8], meta: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mode = *meta.first().ok_or_else(|| "empty text_v2 meta".to_string())?;
    match mode {
        MODE_UTF8 => utf8_inverse(transformed, meta, expected_len),
        MODE_WORD_DICT => {
            let mut pos = 1usize;
            let dm_len = read_len(meta, &mut pos)?;
            if pos != meta.len() || dm_len > transformed.len() {
                return Err("word dict meta bounds".to_string());
            }
            let (body, dm) = transformed.split_at(transformed.len() - dm_len);
            word_dict_inverse(body, dm, expected_len)
        }
        MODE_FOLD => {
            let mut pos = 1usize;
            let p_len = read_len(meta, &mut pos)?;
            if pos != meta.len() || p_len > transformed.len() {
                return Err("fold meta bounds".to_string());
            }
            let (body, packed) = transformed.split_at(transformed.len() - p_len);
            unfold_single(body, packed, expected_len)
        }
        MODE_FOLD_DICT => {
            let mut pos = 1usize;
            let body_len = read_len(meta, &mut pos)?;
            if body_len > expected_len.saturating_add(16) {
                return Err("text_v2 body_len OOB".to_string());
            }
            let p_len = read_len(meta, &mut pos)?;
            let dm_len = read_len(meta, &mut pos)?;
            if pos != meta.len() {
                return Err("text_v2 trailing meta".to_string());
            }
            let side_len = p_len
                .checked_add(dm_len)
                .ok_or_else(|| "text_v2 side overflow".to_string())?;
            if side_len > transformed.len() {
                return Err("text_v2 side bounds".to_string());
            }
            let (t_body, side) = transformed.split_at(transformed.len() - side_len);
            let (packed, dm) = side.split_at(p_len);
            fold_dict_inverse_fused(t_body, packed, dm, body_len, expected_len)
        }
        _ => Err("unknown text_v2 mode".to_string()),
    }
}
