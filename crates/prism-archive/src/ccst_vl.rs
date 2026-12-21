#![forbid(unsafe_code)]

//! Exact byte-reversible variable-length CSV/TSV column-sort transform (`C09-VL` / `B04a`).
//!
//! Preserves exact line endings (`\n` / `\r\n` / none), RFC-4180 quotes verbatim, and
//! stores irregular-column-count or unclosed-quote lines in a verbatim patch list.
//! Core progressive zero-permutation-bit stable sort follows `RadixZip` (VLDB 2007)
//! / `PBWT` (2014); column order `σ` and sparse single parent selection are greedy
//! conditional-entropy driven, using collision-free exact byte-slice stable sorting.

use std::collections::BTreeMap;

use prism_isa::{read_varint, write_varint, IsaError};

const MAX_CCST_VL_BYTES: usize = 32 * 1024 * 1024;
const MAX_COLS: usize = 254;
const NO_PARENT: u8 = 0xFF;
const SAMPLE_ROWS: usize = 8192;

fn split_csv_fields(line: &[u8], delim: u8) -> Option<Vec<&[u8]>> {
    let mut fields = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < line.len() {
        let b = line[i];
        if b == b'"' {
            if in_quotes && i + 1 < line.len() && line[i + 1] == b'"' {
                i += 2;
                continue;
            }
            in_quotes = !in_quotes;
        } else if b == delim && !in_quotes {
            fields.push(&line[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    if in_quotes {
        return None;
    }
    fields.push(&line[start..]);
    Some(fields)
}

fn split_lines_exact(data: &[u8]) -> (Vec<&[u8]>, Vec<u8>) {
    let mut lines = Vec::new();
    let mut eols = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < data.len() {
        if data[i] == b'\n' {
            if i > start && data[i - 1] == b'\r' {
                lines.push(&data[start..i - 1]);
                eols.push(2u8); // \r\n
            } else {
                lines.push(&data[start..i]);
                eols.push(1u8); // \n
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < data.len() {
        lines.push(&data[start..]);
        eols.push(0u8); // no trailing newline
    }
    (lines, eols)
}

fn entropy_col(vals: &[&[u8]]) -> f64 {
    let mut freq: BTreeMap<&[u8], u32> = BTreeMap::new();
    for &v in vals {
        *freq.entry(v).or_insert(0) += 1;
    }
    let nf = vals.len() as f64;
    if nf == 0.0 {
        return 0.0;
    }
    let mut h = 0.0;
    for c in freq.values() {
        let p = *c as f64 / nf;
        h -= p * p.log2();
    }
    h
}

fn cond_entropy_col(target: &[&[u8]], parent: &[&[u8]]) -> f64 {
    let mut groups: BTreeMap<&[u8], BTreeMap<&[u8], u32>> = BTreeMap::new();
    let mut gtot: BTreeMap<&[u8], u32> = BTreeMap::new();
    for i in 0..target.len() {
        let g = groups.entry(parent[i]).or_default();
        *g.entry(target[i]).or_insert(0) += 1;
        *gtot.entry(parent[i]).or_insert(0) += 1;
    }
    let nf = target.len() as f64;
    if nf == 0.0 {
        return 0.0;
    }
    let mut h = 0.0;
    for (p, hist) in groups {
        let gt = gtot[p] as f64;
        if gt <= 1.0 {
            continue;
        }
        let mut gh = 0.0;
        for c in hist.values() {
            let q = *c as f64 / gt;
            gh -= q * q.log2();
        }
        h += (gt / nf) * gh;
    }
    h
}

fn try_delim(data: &[u8], delim: u8) -> Option<Vec<u8>> {
    let (lines, eols) = split_lines_exact(data);
    if lines.len() < 16 {
        return None;
    }
    // Detect dominant column count using the first 256 lines.
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &line in lines.iter().take(256) {
        if let Some(fs) = split_csv_fields(line, delim) {
            if fs.len() >= 2 && fs.len() <= MAX_COLS {
                *counts.entry(fs.len()).or_insert(0) += 1;
            }
        }
    }
    let (&n_cols, _) = counts.iter().max_by_key(|&(_, c)| *c)?;
    let mut regular_rows: Vec<Vec<&[u8]>> = Vec::with_capacity(lines.len());
    let mut irregular: Vec<(u32, &[u8])> = Vec::new();
    for (idx, &line) in lines.iter().enumerate() {
        match split_csv_fields(line, delim) {
            Some(fs) if fs.len() == n_cols => regular_rows.push(fs),
            _ => irregular.push((idx as u32, line)),
        }
    }
    let n_reg = regular_rows.len();
    if n_reg < 16 || n_reg * 4 < lines.len() * 3 {
        return None;
    }

    let mut cols: Vec<Vec<&[u8]>> = (0..n_cols).map(|_| Vec::with_capacity(n_reg)).collect();
    for row in &regular_rows {
        for c in 0..n_cols {
            cols[c].push(row[c]);
        }
    }
    // Reject if any field contains literal '\n' (impossible since split by '\n').
    let sample_n = n_reg.min(SAMPLE_ROWS);
    let step = (n_reg / sample_n).max(1);
    let scols: Vec<Vec<&[u8]>> = (0..n_cols)
        .map(|c| cols[c].iter().step_by(step).take(sample_n).copied().collect())
        .collect();

    let h0: Vec<f64> = (0..n_cols).map(|c| entropy_col(&scols[c])).collect();
    let mut rem: Vec<usize> = (0..n_cols).collect();
    let first_idx = (0..rem.len())
        .min_by(|&a, &b| h0[rem[a]].total_cmp(&h0[rem[b]]))
        .unwrap();
    let s0 = rem.remove(first_idx);
    let mut order = vec![s0 as u8];
    let mut parents = vec![NO_PARENT];
    let mut any_sorted = false;

    while !rem.is_empty() {
        let mut best: Option<(usize, u8, f64)> = None;
        for (ri, &cand) in rem.iter().enumerate() {
            let mut bp = NO_PARENT;
            let mut bh = h0[cand];
            for &p in &order {
                let ch = cond_entropy_col(&scols[cand], &scols[p as usize]);
                if ch + 0.05 < bh {
                    bh = ch;
                    bp = p;
                }
            }
            let gain = h0[cand] - bh;
            if best.as_ref().is_none_or(|b| gain > b.2) {
                best = Some((ri, bp, gain));
            }
        }
        let (ri, bp, _) = best.unwrap();
        if bp != NO_PARENT {
            any_sorted = true;
        }
        order.push(rem.remove(ri) as u8);
        parents.push(bp);
    }
    let _ = any_sorted;

    let eol_mode = if eols.iter().all(|&e| e == 1) {
        0u8
    } else if eols.iter().all(|&e| e == 2) {
        1u8
    } else if eols.len() > 1 && eols[..eols.len() - 1].iter().all(|&e| e == 1) && *eols.last().unwrap() == 0 {
        3u8 // all \n except no trailing newline
    } else {
        2u8
    };

    let mut out = Vec::with_capacity(data.len() + 256);
    out.push(delim);
    out.push(n_cols as u8);
    out.push(eol_mode);
    write_varint(lines.len() as u64, &mut out);
    if eol_mode == 2 {
        out.extend_from_slice(&eols);
    }
    write_varint(irregular.len() as u64, &mut out);
    let mut prev_idx = 0u32;
    for (ri, raw) in &irregular {
        write_varint((*ri - prev_idx) as u64, &mut out);
        prev_idx = *ri;
        write_varint(raw.len() as u64, &mut out);
        out.extend_from_slice(raw);
    }
    out.extend_from_slice(&order);
    out.extend_from_slice(&parents);

    let mut col_streams: Vec<Vec<u8>> = Vec::with_capacity(n_cols);
    let mut perm = vec![0usize; n_reg];
    for step_i in 0..n_cols {
        let c = order[step_i] as usize;
        let p = parents[step_i];
        let mut buf = Vec::new();
        if p == NO_PARENT {
            for (i, &val) in cols[c].iter().enumerate() {
                if i > 0 {
                    buf.push(b'\n');
                }
                buf.extend_from_slice(val);
            }
        } else {
            let pu = p as usize;
            for (i, slot) in perm.iter_mut().enumerate() {
                *slot = i;
            }
            let pcol = &cols[pu];
            perm.sort_by(|&a, &b| pcol[a].cmp(pcol[b]));
            for (i, &ri) in perm.iter().enumerate() {
                if i > 0 {
                    buf.push(b'\n');
                }
                buf.extend_from_slice(cols[c][ri]);
            }
        }
        col_streams.push(buf);
    }
    for buf in &col_streams {
        write_varint(buf.len() as u64, &mut out);
    }
    for buf in col_streams {
        out.extend_from_slice(&buf);
    }
    Some(out)
}

/// Try variable-length CCST on CSV (`','`) or TSV (`'\t'`).
pub fn try_encode_ccst_vl(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 1024 || data.len() > MAX_CCST_VL_BYTES {
        return None;
    }
    // Quick ASCII check so binary files bail out immediately.
    let probe = &data[..data.len().min(4096)];
    let bad = probe.iter().filter(|&&b| b == 0).count();
    if bad > 0 {
        return None;
    }
    let commas = probe.iter().filter(|&&b| b == b',').count();
    let tabs = probe.iter().filter(|&&b| b == b'\t').count();
    let delim = if tabs > commas && tabs >= 8 {
        b'\t'
    } else if commas >= 8 {
        b','
    } else {
        return None;
    };
    try_delim(data, delim)
}

/// Exact inverse of [`try_encode_ccst_vl`].
pub fn decode_ccst_vl(transformed: &[u8], orig_len: usize) -> Result<Vec<u8>, IsaError> {
    let mut cur = 0usize;
    if transformed.len() < 3 {
        return Err(IsaError::UnexpectedEof);
    }
    let delim = transformed[cur];
    let n_cols = transformed[cur + 1] as usize;
    let eol_mode = transformed[cur + 2];
    cur += 3;
    if !matches!(delim, b',' | b'\t') || n_cols < 2 || n_cols > MAX_COLS || eol_mode > 3 {
        return Err(IsaError::CorruptStream("invalid CCST-VL header"));
    }
    let n_lines = usize::try_from(read_varint(transformed, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("CCST-VL n_lines overflow"))?;
    if n_lines > orig_len + 1 {
        return Err(IsaError::CorruptStream("CCST-VL n_lines exceeds orig_len"));
    }
    let eols: Vec<u8> = match eol_mode {
        0 => vec![1u8; n_lines],
        1 => vec![2u8; n_lines],
        3 => {
            let mut v = vec![1u8; n_lines];
            if let Some(last) = v.last_mut() {
                *last = 0;
            }
            v
        }
        2 => {
            let end = cur.checked_add(n_lines).ok_or(IsaError::UnexpectedEof)?;
            if end > transformed.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let v = transformed[cur..end].to_vec();
            cur = end;
            v
        }
        _ => return Err(IsaError::CorruptStream("invalid CCST-VL eol_mode")),
    };

    let n_irreg = usize::try_from(read_varint(transformed, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("CCST-VL n_irreg overflow"))?;
    if n_irreg > n_lines {
        return Err(IsaError::CorruptStream("CCST-VL n_irreg > n_lines"));
    }
    let mut irreg: Vec<(usize, &[u8])> = Vec::with_capacity(n_irreg);
    let mut prev_idx = 0usize;
    for k in 0..n_irreg {
        let delta = usize::try_from(read_varint(transformed, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("CCST-VL irreg delta overflow"))?;
        let ri = if k == 0 {
            delta
        } else {
            prev_idx.checked_add(delta).ok_or(IsaError::CorruptStream("CCST-VL irreg idx overflow"))?
        };
        if ri >= n_lines || (k > 0 && ri <= prev_idx) {
            return Err(IsaError::CorruptStream("CCST-VL irreg idx invalid"));
        }
        prev_idx = ri;
        let len = usize::try_from(read_varint(transformed, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("CCST-VL irreg len overflow"))?;
        let end = cur.checked_add(len).ok_or(IsaError::UnexpectedEof)?;
        if end > transformed.len() {
            return Err(IsaError::UnexpectedEof);
        }
        irreg.push((ri, &transformed[cur..end]));
        cur = end;
    }

    let n_reg = n_lines - n_irreg;
    let op_end = cur
        .checked_add(n_cols * 2)
        .ok_or(IsaError::UnexpectedEof)?;
    if op_end > transformed.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let order = &transformed[cur..cur + n_cols];
    let parents = &transformed[cur + n_cols..op_end];
    cur = op_end;

    let mut seen = vec![false; n_cols];
    for i in 0..n_cols {
        let c = order[i] as usize;
        if c >= n_cols || seen[c] {
            return Err(IsaError::CorruptStream("invalid CCST-VL column order"));
        }
        let p = parents[i];
        if p != NO_PARENT && (p as usize >= n_cols || !seen[p as usize]) {
            return Err(IsaError::CorruptStream("invalid CCST-VL parent"));
        }
        seen[c] = true;
    }

    let mut stream_lens = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        let sl = usize::try_from(read_varint(transformed, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("CCST-VL stream len overflow"))?;
        stream_lens.push(sl);
    }
    let mut cols: Vec<Vec<&[u8]>> = vec![Vec::new(); n_cols];
    let mut perm = vec![0usize; n_reg];
    for step_i in 0..n_cols {
        let sl = stream_lens[step_i];
        let end = cur.checked_add(sl).ok_or(IsaError::UnexpectedEof)?;
        if end > transformed.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let raw_col = &transformed[cur..end];
        cur = end;
        let vals: Vec<&[u8]> = if n_reg == 0 {
            Vec::new()
        } else {
            raw_col.split(|&b| b == b'\n').collect()
        };
        if vals.len() != n_reg {
            return Err(IsaError::CorruptStream("CCST-VL column row count mismatch"));
        }
        let c = order[step_i] as usize;
        let p = parents[step_i];
        if p == NO_PARENT {
            cols[c] = vals;
        } else {
            for (i, slot) in perm.iter_mut().enumerate() {
                *slot = i;
            }
            let pcol = &cols[p as usize];
            perm.sort_by(|&a, &b| pcol[a].cmp(pcol[b]));
            let mut restored = vec![&b""[..]; n_reg];
            for (pos, &ri) in perm.iter().enumerate() {
                restored[ri] = vals[pos];
            }
            cols[c] = restored;
        }
    }
    if cur != transformed.len() {
        return Err(IsaError::CorruptStream("CCST-VL trailing bytes"));
    }

    let mut out = Vec::with_capacity(orig_len);
    let mut ir_ptr = 0usize;
    let mut reg_ptr = 0usize;
    for li in 0..n_lines {
        if ir_ptr < irreg.len() && irreg[ir_ptr].0 == li {
            out.extend_from_slice(irreg[ir_ptr].1);
            ir_ptr += 1;
        } else {
            for c in 0..n_cols {
                if c > 0 {
                    out.push(delim);
                }
                out.extend_from_slice(cols[c][reg_ptr]);
            }
            reg_ptr += 1;
        }
        match eols[li] {
            1 => out.push(b'\n'),
            2 => out.extend_from_slice(b"\r\n"),
            0 => {}
            _ => return Err(IsaError::CorruptStream("invalid CCST-VL eol value")),
        }
    }
    Ok(out)
}
