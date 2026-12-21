#![forbid(unsafe_code)]

//! Exact byte-reversible SQLite B-tree leaf page columnarizer (`B03` / `Page-CCST`).
//!
//! Excises ONLY parsed non-overflow table B-tree leaf (`0x0D`) cell record bodies
//! into CCST-sorted column planes grouped by `(n_cols)`. Page headers, free space,
//! cell pointers, rowids, serial-type headers, interior/index pages, and overflow
//! cells stay 100% verbatim in `gap_bytes`. Field lengths are recovered straight from
//! each cell's verbatim serial-type header on decode (zero per-cell length overhead).

use std::collections::BTreeMap;

use prism_isa::{read_varint, write_varint, IsaError};

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
const MAX_SQLITE_BYTES: usize = 64 * 1024 * 1024;
const MAX_COLS: usize = 64;
const NO_PARENT: u8 = 0xFF;

/// Read a SQLite big-endian Huffman-style varint (up to 9 bytes; 9th uses all 8 bits).
fn read_sqlite_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for i in 0..9 {
        let b = *buf.get(*pos)?;
        *pos += 1;
        if i == 8 {
            return Some((v << 8) | b as u64);
        }
        v = (v << 7) | (b & 0x7F) as u64;
        if (b & 0x80) == 0 {
            return Some(v);
        }
    }
    None
}

fn serial_type_len(st: u64) -> Option<usize> {
    match st {
        0 | 8 | 9 => Some(0),
        1 => Some(1),
        2 => Some(2),
        3 => Some(3),
        4 => Some(4),
        5 => Some(6),
        6 | 7 => Some(8),
        10 | 11 => None, // reserved/internal
        n if n >= 12 => Some(((n - 12) / 2) as usize),
        _ => None,
    }
}

/// Parse serial types from a SQLite record header `buf[0..hdr_len]` (starting AFTER hdr_len varint).
fn parse_col_lens_from_hdr(hdr: &[u8]) -> Option<Vec<usize>> {
    let mut p = 0usize;
    let mut lens = Vec::new();
    while p < hdr.len() {
        let st = read_sqlite_varint(hdr, &mut p)?;
        let len = serial_type_len(st)?;
        lens.push(len);
        if lens.len() > MAX_COLS {
            return None;
        }
    }
    Some(lens)
}

struct ParsedCell {
    cell_start: usize,
    body_start: usize,
    body_end: usize,
    hdr_len: usize,
    col_lens: Vec<usize>,
}

fn collect_leaf_cells(data: &[u8]) -> Option<Vec<ParsedCell>> {
    if data.len() < 1024 || data.len() > MAX_SQLITE_BYTES || !data.starts_with(SQLITE_MAGIC) {
        return None;
    }
    let raw_ps = u16::from_be_bytes([data[16], data[17]]) as usize;
    let page_size = if raw_ps == 1 { 65536 } else { raw_ps };
    if !(512..=65536).contains(&page_size) || !page_size.is_power_of_two() {
        return None;
    }
    if data.len() < page_size * 2 || data.len() % page_size != 0 {
        return None;
    }
    let max_local = page_size.checked_sub(35)?;
    let n_pages = data.len() / page_size;
    let mut cells = Vec::new();

    for p_idx in 0..n_pages {
        let p_off = p_idx * page_size;
        let base = if p_idx == 0 { 100 } else { 0 };
        let page = &data[p_off..p_off + page_size];
        if page[base] != 0x0D {
            continue; // not a table B-tree leaf page
        }
        let n_cells = u16::from_be_bytes([page[base + 3], page[base + 4]]) as usize;
        let ptr_start = base + 8;
        let ptr_end = ptr_start.checked_add(n_cells * 2)?;
        if ptr_end > page_size {
            continue;
        }
        for ci in 0..n_cells {
            let off = u16::from_be_bytes([page[ptr_start + ci * 2], page[ptr_start + ci * 2 + 1]]) as usize;
            if off < ptr_end || off >= page_size {
                continue;
            }
            let mut cur = off;
            let Some(payload_len_u64) = read_sqlite_varint(page, &mut cur) else { continue };
            let Some(_) = read_sqlite_varint(page, &mut cur) else { continue }; // rowid
            let payload_len = payload_len_u64 as usize;
            if payload_len == 0 || payload_len > max_local {
                continue; // skip overflow cells
            }
            let payload_start = cur;
            let Some(payload_end) = payload_start.checked_add(payload_len) else { continue };
            if payload_end > page_size {
                continue;
            }
            let mut hcur = payload_start;
            let Some(hdr_len_u64) = read_sqlite_varint(page, &mut hcur) else { continue };
            let hdr_len_total = hdr_len_u64 as usize;
            if hdr_len_total == 0 || hdr_len_total > payload_len || hcur > payload_start + hdr_len_total {
                continue;
            }
            let st_slice = &page[hcur..payload_start + hdr_len_total];
            let Some(col_lens) = parse_col_lens_from_hdr(st_slice) else { continue };
            if col_lens.len() < 2 {
                continue;
            }
            let sum_lens: usize = col_lens.iter().sum();
            if sum_lens == 0 || hdr_len_total + sum_lens != payload_len {
                continue;
            }
            cells.push(ParsedCell {
                cell_start: p_off + off,
                body_start: p_off + payload_start + hdr_len_total,
                body_end: p_off + payload_end,
                hdr_len: st_slice.len(),
                col_lens,
            });
        }
    }
    if cells.len() < 16 {
        return None;
    }
    cells.sort_unstable_by_key(|c| c.body_start);
    // Reject any overlapping cell spans (corrupt/crafted DB), including headers.
    for w in cells.windows(2) {
        if w[0].body_end > w[1].cell_start || w[0].body_end > w[1].body_start {
            return None;
        }
    }
    Some(cells)
}

fn entropy_vals(vals: &[&[u8]]) -> f64 {
    let mut freq: BTreeMap<&[u8], u32> = BTreeMap::new();
    for &v in vals {
        *freq.entry(v).or_insert(0) += 1;
    }
    let nf = vals.len() as f64;
    if nf == 0.0 {
        return 0.0;
    }
    freq.values()
        .map(|&c| {
            let p = c as f64 / nf;
            -p * p.log2()
        })
        .sum()
}

fn cond_entropy_vals(target: &[&[u8]], parent: &[&[u8]]) -> f64 {
    let mut groups: BTreeMap<&[u8], BTreeMap<&[u8], u32>> = BTreeMap::new();
    let mut gtot: BTreeMap<&[u8], u32> = BTreeMap::new();
    for i in 0..target.len() {
        *groups.entry(parent[i]).or_default().entry(target[i]).or_insert(0) += 1;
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
        let gh: f64 = hist
            .values()
            .map(|&c| {
                let q = c as f64 / gt;
                -q * q.log2()
            })
            .sum();
        h += (gt / nf) * gh;
    }
    h
}

/// Try lossless SQLite B-tree leaf page columnarization (`Page-CCST`).
pub fn try_encode_page_ccst(data: &[u8]) -> Option<Vec<u8>> {
    let all_cells = collect_leaf_cells(data)?;
    // Keep only column-count groups with >= 16 rows.
    let mut by_ncols: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, c) in all_cells.iter().enumerate() {
        by_ncols.entry(c.col_lens.len()).or_default().push(i);
    }
    let mut group_ncols: Vec<usize> = by_ncols
        .iter()
        .filter(|(_, rows)| rows.len() >= 16)
        .map(|(&k, _)| k)
        .collect();
    if group_ncols.is_empty() {
        return None;
    }
    group_ncols.sort_unstable();
    let mut ncol_to_gid: BTreeMap<usize, u8> = BTreeMap::new();
    for (gid, &nc) in group_ncols.iter().enumerate() {
        if gid > 250 {
            break;
        }
        ncol_to_gid.insert(nc, gid as u8);
    }
    let kept: Vec<&ParsedCell> = all_cells
        .iter()
        .filter(|c| ncol_to_gid.contains_key(&c.col_lens.len()))
        .collect();
    if kept.len() < 16 {
        return None;
    }

    let n_groups = ncol_to_gid.len();
    let mut gap_bytes = Vec::with_capacity(data.len());
    let mut group_cols: Vec<Vec<Vec<&[u8]>>> = group_ncols
        .iter()
        .take(n_groups)
        .map(|&nc| (0..nc).map(|_| Vec::new()).collect())
        .collect();
    // Side descriptors: (delta_gap_pos, group_idx, st_hdr_len).
    let mut descs: Vec<(usize, u8, usize)> = Vec::with_capacity(kept.len());

    let mut prev_end = 0usize;
    let mut prev_gap_pos = 0usize;
    for cell in &kept {
        gap_bytes.extend_from_slice(&data[prev_end..cell.body_start]);
        let gap_pos = gap_bytes.len();
        descs.push((gap_pos - prev_gap_pos, ncol_to_gid[&cell.col_lens.len()], cell.hdr_len));
        prev_gap_pos = gap_pos;
        let gid = ncol_to_gid[&cell.col_lens.len()] as usize;
        let mut off = cell.body_start;
        for (ci, &clen) in cell.col_lens.iter().enumerate() {
            group_cols[gid][ci].push(&data[off..off + clen]);
            off += clen;
        }
        prev_end = cell.body_end;
    }
    gap_bytes.extend_from_slice(&data[prev_end..]);

    let mut out = Vec::with_capacity(data.len() + 256);
    write_varint(n_groups as u64, &mut out);
    write_varint(kept.len() as u64, &mut out);
    write_varint(gap_bytes.len() as u64, &mut out);
    out.extend_from_slice(&gap_bytes);
    for &(dg, gid, hlen) in &descs {
        write_varint(dg as u64, &mut out);
        out.push(gid);
        write_varint(hlen as u64, &mut out);
    }

    for gid in 0..n_groups {
        let cols = &group_cols[gid];
        let nc = cols.len();
        let nr = cols[0].len();
        let sample_n = nr.min(4096);
        let step = (nr / sample_n).max(1);
        let scols: Vec<Vec<&[u8]>> = (0..nc)
            .map(|c| cols[c].iter().step_by(step).take(sample_n).copied().collect())
            .collect();
        let h0: Vec<f64> = (0..nc).map(|c| entropy_vals(&scols[c])).collect();
        let mut rem: Vec<usize> = (0..nc).collect();
        let first = (0..rem.len())
            .min_by(|&a, &b| h0[rem[a]].total_cmp(&h0[rem[b]]))
            .unwrap();
        let mut order = vec![rem.remove(first) as u8];
        let mut parents = vec![NO_PARENT];
        while !rem.is_empty() {
            let mut best: Option<(usize, u8, f64)> = None;
            for (ri, &cand) in rem.iter().enumerate() {
                let mut bp = NO_PARENT;
                let mut bh = h0[cand];
                for &p in &order {
                    let ch = cond_entropy_vals(&scols[cand], &scols[p as usize]);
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
            order.push(rem.remove(ri) as u8);
            parents.push(bp);
        }

        out.push(nc as u8);
        write_varint(nr as u64, &mut out);
        out.extend_from_slice(&order);
        out.extend_from_slice(&parents);
        let mut perm = vec![0usize; nr];
        for step_i in 0..nc {
            let c = order[step_i] as usize;
            let p = parents[step_i];
            if p == NO_PARENT {
                for &val in &cols[c] {
                    out.extend_from_slice(val);
                }
            } else {
                for (i, slot) in perm.iter_mut().enumerate() {
                    *slot = i;
                }
                let pcol = &cols[p as usize];
                perm.sort_by(|&a, &b| pcol[a].cmp(pcol[b]));
                for &ri in &perm {
                    out.extend_from_slice(cols[c][ri]);
                }
            }
        }
    }
    Some(out)
}

/// Exact inverse of [`try_encode_page_ccst`].
pub fn decode_page_ccst(transformed: &[u8], orig_len: usize) -> Result<Vec<u8>, IsaError> {
    let mut cur = 0usize;
    let n_groups = usize::try_from(read_varint(transformed, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("PageCCST n_groups overflow"))?;
    let n_cells = usize::try_from(read_varint(transformed, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("PageCCST n_cells overflow"))?;
    let gap_len = usize::try_from(read_varint(transformed, &mut cur)?)
        .map_err(|_| IsaError::CorruptStream("PageCCST gap_len overflow"))?;
    if n_groups == 0 || n_groups > 251 || gap_len > orig_len {
        return Err(IsaError::CorruptStream("invalid PageCCST header"));
    }
    let gap_end = cur.checked_add(gap_len).ok_or(IsaError::UnexpectedEof)?;
    if gap_end > transformed.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let gap_bytes = &transformed[cur..gap_end];
    cur = gap_end;

    // Parse cell descriptors and recover exact per-cell column lengths from verbatim serial headers.
    let mut descs: Vec<(usize, u8, Vec<usize>)> = Vec::with_capacity(n_cells.min(65536));
    let mut group_row_lens: Vec<Vec<Vec<usize>>> = vec![Vec::new(); n_groups];
    let mut prev_gap = 0usize;
    for _ in 0..n_cells {
        let dg = usize::try_from(read_varint(transformed, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("PageCCST dg overflow"))?;
        if cur >= transformed.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let gid = transformed[cur] as usize;
        cur += 1;
        let hlen = usize::try_from(read_varint(transformed, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("PageCCST hlen overflow"))?;
        let gap_pos = prev_gap
            .checked_add(dg)
            .ok_or(IsaError::CorruptStream("PageCCST gap_pos overflow"))?;
        if gid >= n_groups || gap_pos > gap_len || hlen > dg {
            return Err(IsaError::CorruptStream("PageCCST desc out of bounds"));
        }
        prev_gap = gap_pos;
        let col_lens = parse_col_lens_from_hdr(&gap_bytes[gap_pos - hlen..gap_pos])
            .ok_or(IsaError::CorruptStream("PageCCST invalid SQLite serial header"))?;
        group_row_lens[gid].push(col_lens.clone());
        descs.push((gap_pos, gid as u8, col_lens));
    }

    // Reconstruct every group's CCST-sorted columns in original row order.
    let mut group_cols: Vec<Vec<Vec<&[u8]>>> = Vec::with_capacity(n_groups);
    for gid in 0..n_groups {
        if cur >= transformed.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let nc = transformed[cur] as usize;
        cur += 1;
        let nr = usize::try_from(read_varint(transformed, &mut cur)?)
            .map_err(|_| IsaError::CorruptStream("PageCCST nr overflow"))?;
        if nc < 2 || nc > MAX_COLS || nr != group_row_lens[gid].len() {
            return Err(IsaError::CorruptStream("PageCCST group shape mismatch"));
        }
        for row_lens in &group_row_lens[gid] {
            if row_lens.len() != nc {
                return Err(IsaError::CorruptStream("PageCCST row col count mismatch"));
            }
        }
        let op_end = cur.checked_add(nc * 2).ok_or(IsaError::UnexpectedEof)?;
        if op_end > transformed.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let order = &transformed[cur..cur + nc];
        let parents = &transformed[cur + nc..op_end];
        cur = op_end;
        let mut seen = vec![false; nc];
        for i in 0..nc {
            let c = order[i] as usize;
            if c >= nc || seen[c] {
                return Err(IsaError::CorruptStream("invalid PageCCST order"));
            }
            let p = parents[i];
            if p != NO_PARENT && (p as usize >= nc || !seen[p as usize]) {
                return Err(IsaError::CorruptStream("invalid PageCCST parent"));
            }
            seen[c] = true;
        }
        let mut cols: Vec<Vec<&[u8]>> = vec![Vec::new(); nc];
        let mut perm = vec![0usize; nr];
        for step_i in 0..nc {
            let c = order[step_i] as usize;
            let p = parents[step_i];
            if p == NO_PARENT {
                let mut col = Vec::with_capacity(nr);
                for ri in 0..nr {
                    let l = group_row_lens[gid][ri][c];
                    let end = cur.checked_add(l).ok_or(IsaError::UnexpectedEof)?;
                    if end > transformed.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    col.push(&transformed[cur..end]);
                    cur = end;
                }
                cols[c] = col;
            } else {
                for (i, slot) in perm.iter_mut().enumerate() {
                    *slot = i;
                }
                let pcol = &cols[p as usize];
                perm.sort_by(|&a, &b| pcol[a].cmp(pcol[b]));
                let mut col = vec![&b""[..]; nr];
                for &ri in &perm {
                    let l = group_row_lens[gid][ri][c];
                    let end = cur.checked_add(l).ok_or(IsaError::UnexpectedEof)?;
                    if end > transformed.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    col[ri] = &transformed[cur..end];
                    cur = end;
                }
                cols[c] = col;
            }
        }
        group_cols.push(cols);
    }
    if cur != transformed.len() {
        return Err(IsaError::CorruptStream("PageCCST trailing bytes"));
    }

    // Splice restored cell bodies right back into `gap_bytes`.
    let mut out = Vec::with_capacity(orig_len);
    let mut gap_cur = 0usize;
    let mut row_ptrs = vec![0usize; n_groups];
    for (gap_pos, gid_u8, col_lens) in descs {
        out.extend_from_slice(&gap_bytes[gap_cur..gap_pos]);
        gap_cur = gap_pos;
        let gid = gid_u8 as usize;
        let ri = row_ptrs[gid];
        row_ptrs[gid] += 1;
        for ci in 0..col_lens.len() {
            out.extend_from_slice(group_cols[gid][ci][ri]);
        }
    }
    out.extend_from_slice(&gap_bytes[gap_cur..]);
    Ok(out)
}
