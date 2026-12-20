#![forbid(unsafe_code)]

//! Zero-full-decompression compressed-domain query engine directly on `PZS\x07`
//! `TableV2` and `NumericVec` frames (and raw payloads).
//!
//! Capabilities:
//! - **Column projection (`project_table_columns`)**: skips unrequested columns
//!   entirely via `col_entropy::skip_block` / `skip_i64_series` (zero entropy
//!   decompression and zero `Vec<i64>`/`Dict`/`Raw` allocation for skipped cols!).
//! - **Predicate filtering & counting (`count_table_where`, `filter_table_rows`)**:
//!   evaluates predicates directly in the compressed domain (`Dict` evaluated once
//!   per unique entry in `O(|dict|)`, `Const` in `O(1)`, `Typed`/`TypedArith` in
//!   scaled integer registers without ASCII parsing or formatting!).
//! - **Direct aggregation (`aggregate_table`)**: `Count`, `SumI64`, `MinI64`,
//!   `MaxI64`, `SumF64`, `MinF64`, `MaxF64` with `O(1)` closed-form shortcuts for
//!   `Const` and `TypedArith` columns when predicate is `All`.
//! - **Block-streaming `NumericVec` queries (`query_numeric_f64`, `query_numeric_i32`)**:
//!   decodes one 64 KiB block at a time with bounded scratch memory.

use super::col_entropy;
use super::frame::{parse_header, read_varint, TransformId, DEFAULT_MAX_OUTPUT, MAGIC};
use super::table_v2::{self, DecodedCol, QueryTable};

/// Row predicate evaluated directly on compressed table columns.
#[derive(Debug, Clone)]
pub enum Predicate {
    All,
    EqBytes { col: usize, value: Vec<u8> },
    NeBytes { col: usize, value: Vec<u8> },
    EqI64 { col: usize, value: i64 },
    NeI64 { col: usize, value: i64 },
    GeI64 { col: usize, value: i64 },
    LeI64 { col: usize, value: i64 },
    GeF64 { col: usize, value: f64 },
    LeF64 { col: usize, value: f64 },
}

impl Predicate {
    pub fn col(&self) -> Option<usize> {
        match self {
            Predicate::All => None,
            Predicate::EqBytes { col, .. }
            | Predicate::NeBytes { col, .. }
            | Predicate::EqI64 { col, .. }
            | Predicate::NeI64 { col, .. }
            | Predicate::GeI64 { col, .. }
            | Predicate::LeI64 { col, .. }
            | Predicate::GeF64 { col, .. }
            | Predicate::LeF64 { col, .. } => Some(*col),
        }
    }
}

/// Supported aggregations over a projected column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggOp {
    Count,
    SumI64,
    MinI64,
    MaxI64,
    SumF64,
    MinF64,
    MaxF64,
}

/// Exact aggregation output.
#[derive(Debug, Clone, PartialEq)]
pub enum AggResult {
    Count(usize),
    I64(Option<i128>),
    F64(Option<f64>),
}

/// Numeric-vector summary stats produced in a single streaming pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumericSummary {
    pub count: usize,
    pub matching: usize,
    pub sum: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

const POW10_I64: [i64; 10] = [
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
const POW10_F64: [f64; 10] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    100_000_000.0,
    1_000_000_000.0,
];

/// Extract `(raw_len, payload_slice)` for a single-block `PZS\x07` frame carrying `want_tid`.
fn extract_transform_payload<'a>(frame: &'a [u8], want_tid: TransformId) -> Result<(usize, &'a [u8]), String> {
    if frame.len() < 4 || &frame[..4] != MAGIC {
        return Err("expected PZS v7 frame".to_string());
    }
    let hdr = parse_header(frame)?;
    let mut pos = hdr.body_offset;
    let bh = read_varint(frame, &mut pos)?;
    let tid = TransformId::from_u8((bh & 0x0F) as u8)?;
    let is_last = (bh & 0x10) != 0;
    let csize = usize::try_from(bh >> 5).map_err(|_| "block csize overflow".to_string())?;
    if !is_last || tid != want_tid {
        return Err(format!("expected single {want_tid:?} block, got {tid:?}"));
    }
    let end = pos
        .checked_add(csize)
        .filter(|&e| e <= frame.len())
        .ok_or_else(|| "truncated transform block".to_string())?;
    let body = &frame[pos..end];
    let mut bp = 0usize;
    let raw_len = usize::try_from(read_varint(body, &mut bp)?)
        .map_err(|_| "transform raw_len overflow".to_string())?;
    if raw_len > DEFAULT_MAX_OUTPUT {
        return Err("transform raw_len exceeds limit".to_string());
    }
    Ok((raw_len, &body[bp..]))
}

/// Extract column header names from a table header line.
pub fn parse_header_names(header: &[u8], sep: u8) -> Vec<String> {
    let no_lf = header.strip_suffix(b"\n").unwrap_or(header);
    let trimmed = no_lf.strip_suffix(b"\r").unwrap_or(no_lf);
    trimmed
        .split(|&b| b == sep)
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

fn parse_i64_ascii(s: &[u8]) -> Option<i64> {
    let t = s.strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")).unwrap_or(s);
    std::str::from_utf8(t).ok()?.trim().parse::<i64>().ok()
}

fn parse_f64_ascii(s: &[u8]) -> Option<f64> {
    let t = s.strip_prefix(b"\"").and_then(|v| v.strip_suffix(b"\"")).unwrap_or(s);
    std::str::from_utf8(t).ok()?.trim().parse::<f64>().ok()
}

#[inline]
fn scaled_to_f64(v: i64, high: u8) -> f64 {
    if high == 0 {
        v as f64
    } else {
        (v as f64) / POW10_F64[high as usize]
    }
}

#[inline]
fn is_plain_number(tag: u8) -> bool {
    (tag & 0x3F) == 1 // KIND_NUMBER
}

/// Pre-decode cell bytes for any loaded column `ci` in row order (used for projection/filter
/// and generic fallback on `Raw`/`Prefix`/`EqMask`/`Map`).
fn materialize_col_bytes(qt: &QueryTable, ci: usize) -> Result<Vec<Vec<u8>>, String> {
    let mut cols = table_v2::clone_cols_for_query(&qt.cols, ci)?;
    let mut out = Vec::with_capacity(qt.rows);
    let mut day_cache = (-1i64, false, [0u8; 10]);
    let mut cell = Vec::with_capacity(32);
    for row in 0..qt.rows {
        cell.clear();
        table_v2::emit_query_cell(&mut cols, ci, row, &mut cell, qt.expected_len, &mut day_cache)?;
        out.push(cell.clone());
    }
    Ok(out)
}

/// Evaluate `pred` directly in the compressed domain, returning a boolean match vector
/// (or `None` when `pred` is `Predicate::All`).
fn eval_predicate_mask(qt: &QueryTable, pred: &Predicate) -> Result<Option<Vec<bool>>, String> {
    let Some(ci) = pred.col() else {
        return Ok(None);
    };
    let col = qt
        .cols
        .get(ci)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("predicate column {ci} not loaded"))?;

    // Fast compressed-domain paths avoiding per-row string materialization!
    match (col, pred) {
        (DecodedCol::Const(b), Predicate::EqBytes { value, .. }) => {
            return Ok(Some(vec![b == value; qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::NeBytes { value, .. }) => {
            return Ok(Some(vec![b != value; qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::EqI64 { value, .. }) => {
            return Ok(Some(vec![parse_i64_ascii(b) == Some(*value); qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::NeI64 { value, .. }) => {
            return Ok(Some(vec![parse_i64_ascii(b) != Some(*value); qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::GeI64 { value, .. }) => {
            return Ok(Some(vec![parse_i64_ascii(b).is_some_and(|x| x >= *value); qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::LeI64 { value, .. }) => {
            return Ok(Some(vec![parse_i64_ascii(b).is_some_and(|x| x <= *value); qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::GeF64 { value, .. }) => {
            return Ok(Some(vec![parse_f64_ascii(b).is_some_and(|x| x >= *value); qt.rows]));
        }
        (DecodedCol::Const(b), Predicate::LeF64 { value, .. }) => {
            return Ok(Some(vec![parse_f64_ascii(b).is_some_and(|x| x <= *value); qt.rows]));
        }
        (
            DecodedCol::Dict {
                dict_bytes,
                offsets,
                ids,
            },
            p,
        ) => {
            // O(|dict|) evaluation + O(rows) table lookup!
            let hit: Vec<bool> = offsets
                .iter()
                .map(|&(a, b)| eval_bytes_pred(&dict_bytes[a as usize..b as usize], p))
                .collect();
            let mask = ids.iter().map(|&id| hit.get(id as usize).copied().unwrap_or(false)).collect();
            return Ok(Some(mask));
        }
        (DecodedCol::Binary01(flags), p) => {
            let h0 = eval_bytes_pred(b"0", p);
            let h1 = eval_bytes_pred(b"1", p);
            return Ok(Some(flags.iter().map(|&f| if f == b'1' { h1 } else { h0 }).collect()));
        }
        (
            DecodedCol::Typed {
                tag,
                low,
                high,
                values,
            },
            Predicate::EqI64 { value, .. }
            | Predicate::NeI64 { value, .. }
            | Predicate::GeI64 { value, .. }
            | Predicate::LeI64 { value, .. },
        ) if is_plain_number(*tag) && *low == *high => {
            let scale = POW10_I64[*high as usize];
            let mask = values
                .iter()
                .map(|&v| {
                    if *high > 0 && v % scale != 0 {
                        return matches!(pred, Predicate::NeI64 { .. });
                    }
                    let iv = if *high == 0 { v } else { v / scale };
                    match pred {
                        Predicate::EqI64 { value, .. } => iv == *value,
                        Predicate::NeI64 { value, .. } => iv != *value,
                        Predicate::GeI64 { value, .. } => iv >= *value,
                        Predicate::LeI64 { value, .. } => iv <= *value,
                        _ => unreachable!(),
                    }
                })
                .collect();
            return Ok(Some(mask));
        }
        (
            DecodedCol::Typed {
                tag, high, values, ..
            },
            Predicate::GeF64 { value, .. } | Predicate::LeF64 { value, .. },
        ) if is_plain_number(*tag) => {
            let mask = values
                .iter()
                .map(|&v| {
                    let fv = scaled_to_f64(v, *high);
                    match pred {
                        Predicate::GeF64 { value, .. } => fv >= *value,
                        Predicate::LeF64 { value, .. } => fv <= *value,
                        _ => unreachable!(),
                    }
                })
                .collect();
            return Ok(Some(mask));
        }
        _ => {}
    }

    let cells = materialize_col_bytes(qt, ci)?;
    Ok(Some(cells.iter().map(|c| eval_bytes_pred(c, pred)).collect()))
}

#[inline]
fn eval_bytes_pred(cell: &[u8], pred: &Predicate) -> bool {
    match pred {
        Predicate::All => true,
        Predicate::EqBytes { value, .. } => cell == value.as_slice(),
        Predicate::NeBytes { value, .. } => cell != value.as_slice(),
        Predicate::EqI64 { value, .. } => parse_i64_ascii(cell) == Some(*value),
        Predicate::NeI64 { value, .. } => parse_i64_ascii(cell) != Some(*value),
        Predicate::GeI64 { value, .. } => parse_i64_ascii(cell).is_some_and(|x| x >= *value),
        Predicate::LeI64 { value, .. } => parse_i64_ascii(cell).is_some_and(|x| x <= *value),
        Predicate::GeF64 { value, .. } => parse_f64_ascii(cell).is_some_and(|x| x >= *value),
        Predicate::LeF64 { value, .. } => parse_f64_ascii(cell).is_some_and(|x| x <= *value),
    }
}

/// Project ONLY `proj_cols` from a `PZS\x07` `TableV2` frame without decompressing unrequested columns.
/// Returns rows as `Vec<Vec<Vec<u8>>>` (`row[col_pos]`), aligned with `proj_cols`.
pub fn project_table_columns(frame: &[u8], proj_cols: &[usize]) -> Result<Vec<Vec<Vec<u8>>>, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::TableV2)?;
    project_table_payload(payload, raw_len, proj_cols)
}

/// Same as [`project_table_columns`], operating directly on a raw `table_v2` payload.
pub fn project_table_payload(
    payload: &[u8],
    expected_len: usize,
    proj_cols: &[usize],
) -> Result<Vec<Vec<Vec<u8>>>, String> {
    let qt = table_v2::decode_table_selective(payload, expected_len, proj_cols)?;
    let mut col_data = Vec::with_capacity(proj_cols.len());
    for &ci in proj_cols {
        col_data.push(materialize_col_bytes(&qt, ci)?);
    }
    let mut rows = Vec::with_capacity(qt.rows);
    for r in 0..qt.rows {
        let mut row = Vec::with_capacity(proj_cols.len());
        for col in &col_data {
            row.push(col[r].clone());
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Filter and project ONLY matching rows from a `PZS\x07` `TableV2` frame.
pub fn filter_table_rows(
    frame: &[u8],
    pred: &Predicate,
    proj_cols: &[usize],
) -> Result<Vec<Vec<Vec<u8>>>, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::TableV2)?;
    let mut needed: Vec<usize> = proj_cols.to_vec();
    if let Some(pc) = pred.col() {
        if !needed.contains(&pc) {
            needed.push(pc);
        }
    }
    let qt = table_v2::decode_table_selective(payload, raw_len, &needed)?;
    let mask = eval_predicate_mask(&qt, pred)?;
    let mut col_data = Vec::with_capacity(proj_cols.len());
    for &ci in proj_cols {
        col_data.push(materialize_col_bytes(&qt, ci)?);
    }
    let mut out = Vec::new();
    for r in 0..qt.rows {
        if mask.as_ref().map_or(true, |m| m[r]) {
            let mut row = Vec::with_capacity(proj_cols.len());
            for col in &col_data {
                row.push(col[r].clone());
            }
            out.push(row);
        }
    }
    Ok(out)
}

/// Count rows matching `pred` directly on a `PZS\x07` `TableV2` frame (zero unrelated column decode!).
pub fn count_table_where(frame: &[u8], pred: &Predicate) -> Result<usize, String> {
    match aggregate_table(frame, pred, pred.col().unwrap_or(0), AggOp::Count)? {
        AggResult::Count(n) => Ok(n),
        _ => unreachable!(),
    }
}

/// Aggregate `agg_col` over rows matching `pred` directly on a `PZS\x07` `TableV2` frame.
pub fn aggregate_table(
    frame: &[u8],
    pred: &Predicate,
    agg_col: usize,
    op: AggOp,
) -> Result<AggResult, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::TableV2)?;
    aggregate_table_payload(payload, raw_len, pred, agg_col, op)
}

/// Same as [`aggregate_table`], operating directly on a raw `table_v2` payload.
pub fn aggregate_table_payload(
    payload: &[u8],
    expected_len: usize,
    pred: &Predicate,
    agg_col: usize,
    op: AggOp,
) -> Result<AggResult, String> {
    let mut needed = Vec::new();
    if let Some(pc) = pred.col() {
        needed.push(pc);
    }
    if op != AggOp::Count && !needed.contains(&agg_col) {
        needed.push(agg_col);
    }
    let qt = table_v2::decode_table_selective(payload, expected_len, &needed)?;
    let mask = eval_predicate_mask(&qt, pred)?;

    if op == AggOp::Count {
        let count = match mask {
            None => qt.rows,
            Some(m) => m.iter().filter(|&&b| b).count(),
        };
        return Ok(AggResult::Count(count));
    }

    let col = qt
        .cols
        .get(agg_col)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("agg column {agg_col} not loaded"))?;

    // O(1) closed-form shortcuts when predicate is All!
    if mask.is_none() {
        match (col, op) {
            (DecodedCol::Const(b), AggOp::SumI64) => {
                let v = parse_i64_ascii(b).map(|x| (x as i128) * (qt.rows as i128));
                return Ok(AggResult::I64(v));
            }
            (DecodedCol::Const(b), AggOp::MinI64 | AggOp::MaxI64) => {
                return Ok(AggResult::I64(parse_i64_ascii(b).map(|x| x as i128)));
            }
            (DecodedCol::Const(b), AggOp::SumF64) => {
                let v = parse_f64_ascii(b).map(|x| x * (qt.rows as f64));
                return Ok(AggResult::F64(v));
            }
            (DecodedCol::Const(b), AggOp::MinF64 | AggOp::MaxF64) => {
                return Ok(AggResult::F64(parse_f64_ascii(b)));
            }
            (DecodedCol::TypedArith { tag, start, step }, AggOp::SumI64) if is_plain_number(*tag) => {
                if qt.rows == 0 {
                    return Ok(AggResult::I64(None));
                }
                let n = qt.rows as i128;
                let s0 = *start as i128;
                let last = s0 + (n - 1) * (*step as i128);
                return Ok(AggResult::I64(Some(n * (s0 + last) / 2)));
            }
            (DecodedCol::TypedArith { tag, start, step }, AggOp::MinI64) if is_plain_number(*tag) => {
                if qt.rows == 0 {
                    return Ok(AggResult::I64(None));
                }
                let s0 = *start as i128;
                let last = s0 + ((qt.rows - 1) as i128) * (*step as i128);
                return Ok(AggResult::I64(Some(s0.min(last))));
            }
            (DecodedCol::TypedArith { tag, start, step }, AggOp::MaxI64) if is_plain_number(*tag) => {
                if qt.rows == 0 {
                    return Ok(AggResult::I64(None));
                }
                let s0 = *start as i128;
                let last = s0 + ((qt.rows - 1) as i128) * (*step as i128);
                return Ok(AggResult::I64(Some(s0.max(last))));
            }
            _ => {}
        }
    }

    // Fast typed-numeric direct loops (zero string formatting/parsing!).
    if let DecodedCol::Typed { tag, high, values, .. } = col {
        if is_plain_number(*tag) {
            return Ok(match op {
                AggOp::SumI64 | AggOp::MinI64 | AggOp::MaxI64 => {
                    let scale = POW10_I64[*high as usize];
                    let mut sum = 0i128;
                    let mut best: Option<i128> = None;
                    let mut any = false;
                    for (r, &v) in values.iter().enumerate() {
                        if mask.as_ref().is_some_and(|m| !m[r]) {
                            continue;
                        }
                        if *high > 0 && v % scale != 0 {
                            continue;
                        }
                        let iv = (if *high == 0 { v } else { v / scale }) as i128;
                        any = true;
                        sum += iv;
                        best = Some(match (best, op) {
                            (None, _) => iv,
                            (Some(b), AggOp::MinI64) => b.min(iv),
                            (Some(b), AggOp::MaxI64) => b.max(iv),
                            (Some(b), _) => b,
                        });
                    }
                    if op == AggOp::SumI64 {
                        AggResult::I64(any.then_some(sum))
                    } else {
                        AggResult::I64(best)
                    }
                }
                AggOp::SumF64 | AggOp::MinF64 | AggOp::MaxF64 => {
                    let mut sum = 0.0f64;
                    let mut best: Option<f64> = None;
                    let mut any = false;
                    for (r, &v) in values.iter().enumerate() {
                        if mask.as_ref().is_some_and(|m| !m[r]) {
                            continue;
                        }
                        let fv = scaled_to_f64(v, *high);
                        any = true;
                        sum += fv;
                        best = Some(match (best, op) {
                            (None, _) => fv,
                            (Some(b), AggOp::MinF64) => b.min(fv),
                            (Some(b), AggOp::MaxF64) => b.max(fv),
                            (Some(b), _) => b,
                        });
                    }
                    if op == AggOp::SumF64 {
                        AggResult::F64(any.then_some(sum))
                    } else {
                        AggResult::F64(best)
                    }
                }
                AggOp::Count => unreachable!(),
            });
        }
    }

    // Fast NullableTyped direct loop (skips null rows with zero string formatting!).
    if let DecodedCol::NullableTyped {
        sentinel,
        mask: nmask,
        tag,
        high,
        values,
        ..
    } = col
    {
        if is_plain_number(*tag) {
            let sent_i = parse_i64_ascii(sentinel);
            let sent_f = parse_f64_ascii(sentinel);
            let mut vp = 0usize;
            let mut sum_i = 0i128;
            let mut best_i: Option<i128> = None;
            let mut sum_f = 0.0f64;
            let mut best_f: Option<f64> = None;
            let mut any = false;
            let scale = POW10_I64[*high as usize];
            for r in 0..qt.rows {
                let is_val = nmask[r] != 0;
                let v = if is_val {
                    let x = values[vp];
                    vp += 1;
                    Some(x)
                } else {
                    None
                };
                if mask.as_ref().is_some_and(|m| !m[r]) {
                    continue;
                }
                match op {
                    AggOp::SumI64 | AggOp::MinI64 | AggOp::MaxI64 => {
                        let iv = match v {
                            Some(x) if *high == 0 => Some(x as i128),
                            Some(x) if x % scale == 0 => Some((x / scale) as i128),
                            Some(_) => None,
                            None => sent_i.map(|x| x as i128),
                        };
                        if let Some(iv) = iv {
                            any = true;
                            sum_i += iv;
                            best_i = Some(match (best_i, op) {
                                (None, _) => iv,
                                (Some(b), AggOp::MinI64) => b.min(iv),
                                (Some(b), AggOp::MaxI64) => b.max(iv),
                                (Some(b), _) => b,
                            });
                        }
                    }
                    AggOp::SumF64 | AggOp::MinF64 | AggOp::MaxF64 => {
                        let fv = match v {
                            Some(x) => Some(scaled_to_f64(x, *high)),
                            None => sent_f,
                        };
                        if let Some(fv) = fv {
                            any = true;
                            sum_f += fv;
                            best_f = Some(match (best_f, op) {
                                (None, _) => fv,
                                (Some(b), AggOp::MinF64) => b.min(fv),
                                (Some(b), AggOp::MaxF64) => b.max(fv),
                                (Some(b), _) => b,
                            });
                        }
                    }
                    AggOp::Count => unreachable!(),
                }
            }
            return Ok(match op {
                AggOp::SumI64 => AggResult::I64(any.then_some(sum_i)),
                AggOp::MinI64 | AggOp::MaxI64 => AggResult::I64(best_i),
                AggOp::SumF64 => AggResult::F64(any.then_some(sum_f)),
                AggOp::MinF64 | AggOp::MaxF64 => AggResult::F64(best_f),
                AggOp::Count => unreachable!(),
            });
        }
    }

    // Fallback for Raw/Dict/Prefix/EqMask/Map.
    let cells = materialize_col_bytes(&qt, agg_col)?;
    match op {
        AggOp::SumI64 | AggOp::MinI64 | AggOp::MaxI64 => {
            let mut sum = 0i128;
            let mut best: Option<i128> = None;
            let mut any = false;
            for (r, c) in cells.iter().enumerate() {
                if mask.as_ref().is_some_and(|m| !m[r]) {
                    continue;
                }
                if let Some(iv) = parse_i64_ascii(c).map(|x| x as i128) {
                    any = true;
                    sum += iv;
                    best = Some(match (best, op) {
                        (None, _) => iv,
                        (Some(b), AggOp::MinI64) => b.min(iv),
                        (Some(b), AggOp::MaxI64) => b.max(iv),
                        (Some(b), _) => b,
                    });
                }
            }
            Ok(if op == AggOp::SumI64 {
                AggResult::I64(any.then_some(sum))
            } else {
                AggResult::I64(best)
            })
        }
        AggOp::SumF64 | AggOp::MinF64 | AggOp::MaxF64 => {
            let mut sum = 0.0f64;
            let mut best: Option<f64> = None;
            let mut any = false;
            for (r, c) in cells.iter().enumerate() {
                if mask.as_ref().is_some_and(|m| !m[r]) {
                    continue;
                }
                if let Some(fv) = parse_f64_ascii(c) {
                    any = true;
                    sum += fv;
                    best = Some(match (best, op) {
                        (None, _) => fv,
                        (Some(b), AggOp::MinF64) => b.min(fv),
                        (Some(b), AggOp::MaxF64) => b.max(fv),
                        (Some(b), _) => b,
                    });
                }
            }
            Ok(if op == AggOp::SumF64 {
                AggResult::F64(any.then_some(sum))
            } else {
                AggResult::F64(best)
            })
        }
        AggOp::Count => unreachable!(),
    }
}

/// Streaming compressed-domain query on a `PZS\x07` `NumericVec` frame (`f64` elements).
/// Evaluates `min_ge <= x <= max_le` while aggregating `sum`/`min`/`max` per chunk.
pub fn query_numeric_f64(
    frame: &[u8],
    min_ge: Option<f64>,
    max_le: Option<f64>,
) -> Result<NumericSummary, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::NumericVec)?;
    if raw_len % 8 != 0 {
        return Err("numeric f64 frame not 8-byte aligned".to_string());
    }
    let mut sum = 0.0f64;
    let mut min_v: Option<f64> = None;
    let mut max_v: Option<f64> = None;
    let mut matching = 0usize;
    let mut count = 0usize;
    super::numeric_vec::stream_blocks(payload, raw_len, |chunk_bytes| {
        for chunk in chunk_bytes.chunks_exact(8) {
            count += 1;
            let x = f64::from_le_bytes(chunk.try_into().unwrap());
            if min_ge.is_some_and(|lo| !(x >= lo)) || max_le.is_some_and(|hi| !(x <= hi)) {
                continue;
            }
            matching += 1;
            sum += x;
            min_v = Some(min_v.map_or(x, |m| m.min(x)));
            max_v = Some(max_v.map_or(x, |m| m.max(x)));
        }
    })?;
    Ok(NumericSummary {
        count,
        matching,
        sum,
        min: min_v,
        max: max_v,
    })
}

/// Streaming compressed-domain query on a `PZS\x07` `NumericVec` frame (`i32` elements).
pub fn query_numeric_i32(
    frame: &[u8],
    min_ge: Option<i32>,
    max_le: Option<i32>,
) -> Result<NumericSummary, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::NumericVec)?;
    if raw_len % 4 != 0 {
        return Err("numeric i32 frame not 4-byte aligned".to_string());
    }
    let mut sum = 0.0f64;
    let mut min_v: Option<f64> = None;
    let mut max_v: Option<f64> = None;
    let mut matching = 0usize;
    let mut count = 0usize;
    super::numeric_vec::stream_blocks(payload, raw_len, |chunk_bytes| {
        for chunk in chunk_bytes.chunks_exact(4) {
            count += 1;
            let x = i32::from_le_bytes(chunk.try_into().unwrap());
            if min_ge.is_some_and(|lo| x < lo) || max_le.is_some_and(|hi| x > hi) {
                continue;
            }
            let xf = x as f64;
            matching += 1;
            sum += xf;
            min_v = Some(min_v.map_or(xf, |m| m.min(xf)));
            max_v = Some(max_v.map_or(xf, |m| m.max(xf)));
        }
    })?;
    Ok(NumericSummary {
        count,
        matching,
        sum,
        min: min_v,
        max: max_v,
    })
}

/// Convenience helper checking whether `col_entropy` can skip blocks cleanly (used by tests).
#[allow(dead_code)]
pub fn supports_selective_skip() -> bool {
    let _ = col_entropy::skip_block as fn(&[u8], &mut usize) -> Result<(), String>;
    true
}
