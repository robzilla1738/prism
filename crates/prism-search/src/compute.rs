#![forbid(unsafe_code)]

//! Expanded compressed-domain computation engine over `PZS\x07` `TableV2`, `Records`,
//! and `NumericVec` frames with zero unnecessary column decompression.
//!
//! Capabilities:
//! - Compound predicate filtering (`AND` / `OR` / `NOT`, equality, range, prefix, substring).
//! - `GROUP BY` aggregation directly over dictionary IDs / `DictRle` runs without decoding strings
//!   until constructing final output rows.
//! - `ORDER BY` sorting & Top-K partial sort over dictionary ranks / numeric registers.
//! - Compressed-domain Hash/Dictionary Joins (`Inner`, `Left`) via dictionary-ID remapping.
//! - Exact statistics: count, sum, mean, Welford variance/stddev, min, max, exact quantiles.
//! - Mathematical `O(1)` shortcuts on `Const` and `TypedArith` columns.
//! - Selective field retrieval over `Records` (JSONL/log) frames and streaming `NumericVec` stats.

use std::collections::HashMap;

use prism_lzx::v7::col_entropy::{
    self, decode_blob, decode_i64_series, decode_i64_series_compact, skip_block, skip_i64_series,
    IntSeries,
};
use prism_lzx::v7::frame::{parse_header, read_varint, TransformId, DEFAULT_MAX_OUTPUT, MAGIC};

const MAX_COLUMNS: usize = 255;
const MAX_ROWS: usize = 1 << 21;
const MAX_CELLS: usize = 1 << 24;
const MAX_DICT_ENTRIES: usize = 65535;
const MIN_ROWS: usize = 16;

const FLAG_FIXED_WIDTH: u8 = 4;

const COL_RAW: u8 = 0;
const COL_CONST: u8 = 1;
const COL_COPY: u8 = 2;
const COL_PREFIX: u8 = 3;
const COL_EQ_MASK: u8 = 4;
const COL_TYPED: u8 = 5;
const COL_NULLABLE_TYPED: u8 = 6;
const COL_DICT: u8 = 7;
const COL_DICT_RLE: u8 = 8;
const COL_SPLIT: u8 = 9;
const COL_MAP: u8 = 10;
const COL_DICT_RLE_SPLIT: u8 = 11;

const KIND_NUMBER: u8 = 1;
const KIND_DATE: u8 = 2;
const KIND_SECOND: u8 = 3;
const KIND_MINUTE: u8 = 4;
const KIND_ISO_T: u8 = 5;
const KIND_ISO_SPACE: u8 = 6;
const KIND_QUOTED: u8 = 128;
const KIND_REAL_CAL: u8 = 64;

const REC_MODE_JSONL: u8 = 1;
const REC_MODE_LOG: u8 = 2;
const REC_MAX_SCHEMAS: usize = 64;
const REC_MAX_SLOTS: usize = 64;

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
const POW10_F64: [f64; 16] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];
const INV10_F64: [f64; 16] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15,
];
const POW10_F32: [f32; 8] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7];
const INV10_F32: [f32; 8] = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];

static DIGIT_PAIRS: [[u8; 2]; 100] = {
    let mut t = [[0u8; 2]; 100];
    let mut i = 0;
    while i < 100 {
        t[i] = [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8];
        i += 1;
    }
    t
};

/// Exact accounting of compressed-domain query work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ComputeStats {
    pub columns_total: usize,
    pub columns_decoded: usize,
    pub columns_skipped: usize,
    pub compressed_bytes_total: usize,
    pub compressed_bytes_read: usize,
    pub o1_shortcuts_used: usize,
    pub rows_scanned: usize,
    pub rows_matched: usize,
}

/// Compound predicate AST evaluated directly over compressed columns.
#[derive(Debug, Clone)]
pub enum Expr {
    All,
    EqBytes { col: usize, value: Vec<u8> },
    NeBytes { col: usize, value: Vec<u8> },
    PrefixBytes { col: usize, prefix: Vec<u8> },
    ContainsBytes { col: usize, needle: Vec<u8> },
    EqI64 { col: usize, value: i64 },
    NeI64 { col: usize, value: i64 },
    GtI64 { col: usize, value: i64 },
    GeI64 { col: usize, value: i64 },
    LtI64 { col: usize, value: i64 },
    LeI64 { col: usize, value: i64 },
    BetweenI64 { col: usize, lo: i64, hi: i64 },
    GeF64 { col: usize, value: f64 },
    LeF64 { col: usize, value: f64 },
    BetweenF64 { col: usize, lo: f64, hi: f64 },
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
}

impl Expr {
    pub fn needed_cols(&self, out: &mut Vec<usize>) {
        match self {
            Expr::All => {}
            Expr::EqBytes { col, .. }
            | Expr::NeBytes { col, .. }
            | Expr::PrefixBytes { col, .. }
            | Expr::ContainsBytes { col, .. }
            | Expr::EqI64 { col, .. }
            | Expr::NeI64 { col, .. }
            | Expr::GtI64 { col, .. }
            | Expr::GeI64 { col, .. }
            | Expr::LtI64 { col, .. }
            | Expr::LeI64 { col, .. }
            | Expr::BetweenI64 { col, .. }
            | Expr::GeF64 { col, .. }
            | Expr::LeF64 { col, .. }
            | Expr::BetweenF64 { col, .. } => {
                if !out.contains(col) {
                    out.push(*col);
                }
            }
            Expr::And(a, b) | Expr::Or(a, b) => {
                a.needed_cols(out);
                b.needed_cols(out);
            }
            Expr::Not(a) => a.needed_cols(out),
        }
    }
}

/// Aggregation specification for `GROUP BY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggSpec {
    Count,
    SumI64(usize),
    MinI64(usize),
    MaxI64(usize),
    SumF64(usize),
    MeanF64(usize),
    MinF64(usize),
    MaxF64(usize),
    VariancePopF64(usize),
    StdDevPopF64(usize),
}

impl AggSpec {
    fn col(&self) -> Option<usize> {
        match *self {
            AggSpec::Count => None,
            AggSpec::SumI64(c)
            | AggSpec::MinI64(c)
            | AggSpec::MaxI64(c)
            | AggSpec::SumF64(c)
            | AggSpec::MeanF64(c)
            | AggSpec::MinF64(c)
            | AggSpec::MaxF64(c)
            | AggSpec::VariancePopF64(c)
            | AggSpec::StdDevPopF64(c) => Some(c),
        }
    }
}

/// Output cell of a `GROUP BY` aggregation.
#[derive(Debug, Clone, PartialEq)]
pub enum AggValue {
    Count(usize),
    I64(Option<i128>),
    F64(Option<f64>),
}

/// One output row of `group_by`.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupRow {
    pub keys: Vec<Vec<u8>>,
    pub values: Vec<AggValue>,
}

/// Join semantics for compressed-domain joins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinType {
    Inner,
    Left,
}

/// Identifies which input table a column belongs to inside [`hash_join_agg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinSide {
    Left,
    Right,
}

/// Aggregation specification for [`hash_join_agg`], referencing a column on either join side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JoinAggSpec {
    pub side: JoinSide,
    pub agg: AggSpec,
}

/// Exact statistical summary computed via Welford's online algorithm.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnStats {
    pub count: usize,
    pub null_count: usize,
    pub sum: f64,
    pub mean: Option<f64>,
    pub variance_pop: Option<f64>,
    pub variance_sample: Option<f64>,
    pub stddev_pop: Option<f64>,
    pub stddev_sample: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// Linearly interpolated exact quantiles aligned with requested `qs`.
    pub quantiles: Vec<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Welford {
    n: usize,
    sum: f64,
    mean: f64,
    m2: f64,
    min: Option<f64>,
    max: Option<f64>,
}

impl Welford {
    #[inline]
    fn push(&mut self, x: f64) {
        self.n += 1;
        self.sum += x;
        let delta = x - self.mean;
        self.mean += delta / (self.n as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        self.min = Some(self.min.map_or(x, |m| m.min(x)));
        self.max = Some(self.max.map_or(x, |m| m.max(x)));
    }

    fn variance_pop(&self) -> Option<f64> {
        (self.n > 0).then_some((self.m2 / (self.n as f64)).max(0.0))
    }

    fn variance_sample(&self) -> Option<f64> {
        (self.n > 1).then_some((self.m2 / ((self.n - 1) as f64)).max(0.0))
    }
}

#[derive(Debug, Clone)]
enum ColData {
    Const(Vec<u8>),
    Copy(usize),
    Prefix { src: usize, c_quoted: bool, s_quoted: bool, len: usize },
    EqMask { src: usize, mask: Vec<u8>, diff: Box<ColData> },
    Typed { tag: u8, low: u8, high: u8, values: Vec<i64> },
    TypedArith { tag: u8, start: i64, step: i64 },
    Binary01(Vec<u8>),
    NullableTyped { sentinel: Vec<u8>, mask: Vec<u8>, tag: u8, low: u8, high: u8, values: Vec<i64> },
    Dict { dict_bytes: Vec<u8>, offsets: Vec<(u32, u32)>, ids: Vec<u32> },
    DictRle { dict_bytes: Vec<u8>, offsets: Vec<(u32, u32)>, rvals: Vec<u32>, rruns: Vec<usize> },
    Split { parts: Vec<ColData> },
    Map { src: usize, table: HashMap<Vec<u8>, Vec<u8>>, exc_mask: Vec<u8>, exc_col: Option<Box<ColData>> },
    Raw { data: Vec<u8>, line_offs: Vec<(usize, usize)> },
}

impl ColData {
    fn dict_slice(&self, id: usize) -> Option<&[u8]> {
        match self {
            ColData::Dict { dict_bytes, offsets, .. }
            | ColData::DictRle { dict_bytes, offsets, .. } => {
                offsets.get(id).map(|&(a, b)| &dict_bytes[a as usize..b as usize])
            }
            _ => None,
        }
    }

    fn expand_dict_ids(&self) -> Option<Vec<u32>> {
        match self {
            ColData::Dict { ids, .. } => Some(ids.clone()),
            ColData::DictRle { rvals, rruns, .. } => {
                let total: usize = rruns.iter().sum();
                let mut out = Vec::with_capacity(total);
                for (&v, &run) in rvals.iter().zip(rruns.iter()) {
                    out.resize(out.len() + run, v);
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn dict_count(&self) -> Option<usize> {
        match self {
            ColData::Dict { offsets, .. } | ColData::DictRle { offsets, .. } => Some(offsets.len()),
            _ => None,
        }
    }
}

/// Handle to a `PZS\x07` `TableV2` frame or payload enabling zero-full-decompression queries.
#[derive(Debug, Clone)]
pub struct CompressedTable<'a> {
    payload: &'a [u8],
    expected_len: usize,
    sep: u8,
    header_names: Vec<String>,
    rows: usize,
    ncols: usize,
    col_offs: Vec<usize>,
    col_lens: Vec<usize>,
    col_srcs: Vec<Option<usize>>,
    col_kinds: Vec<u8>,
}

fn extract_transform_payload<'a>(
    frame: &'a [u8],
    want_tid: TransformId,
) -> Result<(usize, &'a [u8]), String> {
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

impl<'a> CompressedTable<'a> {
    /// Open a `PZS\x07` `TableV2` frame without decompressing any column body!
    pub fn open_frame(frame: &'a [u8]) -> Result<Self, String> {
        let (expected_len, payload) = extract_transform_payload(frame, TransformId::TableV2)?;
        Self::open_payload(payload, expected_len)
    }

    /// Open a raw `table_v2` payload (indexes column byte offsets in O(ncols), zero decompression).
    pub fn open_payload(payload: &'a [u8], expected_len: usize) -> Result<Self, String> {
        if payload.len() < 4 {
            return Err("truncated table_v2 payload".to_string());
        }
        let mut pos = 0usize;
        let flags = payload[pos];
        let sep = payload[pos + 1];
        pos += 2;
        if flags > 7 {
            return Err("invalid table flags".to_string());
        }
        let is_fixed = flags & FLAG_FIXED_WIDTH != 0;
        let hdr_len = usize::try_from(read_varint(payload, &mut pos)?)
            .map_err(|_| "header len overflow".to_string())?;
        let hdr_end = pos
            .checked_add(hdr_len)
            .filter(|&e| e <= payload.len())
            .ok_or_else(|| "truncated table header".to_string())?;
        let header_bytes = &payload[pos..hdr_end];
        let header_names = parse_header_names(header_bytes, sep);
        pos = hdr_end;

        let rows = usize::try_from(read_varint(payload, &mut pos)?)
            .map_err(|_| "rows overflow".to_string())?;
        let ncols = *payload
            .get(pos)
            .ok_or_else(|| "truncated col count".to_string())? as usize;
        pos += 1;
        if !(2..=MAX_COLUMNS).contains(&ncols)
            || !(MIN_ROWS..=MAX_ROWS).contains(&rows)
            || rows.saturating_mul(ncols) > MAX_CELLS.min(expected_len.saturating_add(ncols))
        {
            return Err("table dimensions out of bounds".to_string());
        }
        if is_fixed {
            for _ in 0..ncols {
                let _ = read_varint(payload, &mut pos)?;
            }
        }

        let mut col_offs = Vec::with_capacity(ncols);
        let mut col_lens = Vec::with_capacity(ncols);
        let mut col_srcs = Vec::with_capacity(ncols);
        let mut col_kinds = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            let start = pos;
            let (kind, src) = skip_table_column(payload, &mut pos, rows, true)?;
            col_offs.push(start);
            col_lens.push(pos - start);
            col_srcs.push(src);
            col_kinds.push(kind);
        }
        if pos != payload.len() {
            return Err("trailing bytes in table_v2 payload".to_string());
        }
        Ok(Self {
            payload,
            expected_len,
            sep,
            header_names,
            rows,
            ncols,
            col_offs,
            col_lens,
            col_srcs,
            col_kinds,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn header_names(&self) -> &[String] {
        &self.header_names
    }

    pub fn sep(&self) -> u8 {
        self.sep
    }

    pub fn col_kind(&self, ci: usize) -> Option<u8> {
        self.col_kinds.get(ci).copied()
    }

    fn decode_selective(&self, needed: &[usize]) -> Result<(Vec<Option<ColData>>, ComputeStats), String> {
        for &ci in needed {
            if ci >= self.ncols {
                return Err(format!("column {ci} out of range (ncols={})", self.ncols));
            }
        }
        let mut keep = vec![false; self.ncols];
        for &ci in needed {
            keep[ci] = true;
        }
        for ci in (0..self.ncols).rev() {
            if keep[ci] {
                if let Some(s) = self.col_srcs[ci] {
                    if s >= ci {
                        return Err("invalid forward column reference".to_string());
                    }
                    keep[s] = true;
                }
            }
        }
        let mut cols = vec![None; self.ncols];
        let mut decoded = 0usize;
        let mut bytes_read = 0usize;
        for ci in 0..self.ncols {
            if keep[ci] {
                let mut cp = self.col_offs[ci];
                cols[ci] = Some(decode_table_column(
                    self.payload,
                    &mut cp,
                    self.rows,
                    self.ncols,
                    self.expected_len,
                    true,
                )?);
                decoded += 1;
                bytes_read += self.col_lens[ci];
            }
        }
        let stats = ComputeStats {
            columns_total: self.ncols,
            columns_decoded: decoded,
            columns_skipped: self.ncols - decoded,
            compressed_bytes_total: self.payload.len(),
            compressed_bytes_read: bytes_read,
            o1_shortcuts_used: 0,
            rows_scanned: 0,
            rows_matched: 0,
        };
        Ok((cols, stats))
    }

    /// Filter rows by compound `Expr` and project ONLY `proj_cols`.
    pub fn filter_project(
        &self,
        expr: &Expr,
        proj_cols: &[usize],
    ) -> Result<(Vec<Vec<Vec<u8>>>, ComputeStats), String> {
        let mut needed: Vec<usize> = proj_cols.to_vec();
        expr.needed_cols(&mut needed);
        let (cols, mut stats) = self.decode_selective(&needed)?;
        let mask = eval_expr_mask(&cols, self.rows, expr, &mut stats)?;
        let matched_rows: Vec<usize> = match &mask {
            None => (0..self.rows).collect(),
            Some(m) => m.iter().enumerate().filter_map(|(r, &b)| b.then_some(r)).collect(),
        };
        stats.rows_matched = matched_rows.len();
        let proj_data: Vec<Vec<Vec<u8>>> = proj_cols
            .iter()
            .map(|&ci| materialize_col_rows(&cols, ci, &matched_rows, self.expected_len))
            .collect::<Result<_, _>>()?;
        let mut out = Vec::with_capacity(matched_rows.len());
        for i in 0..matched_rows.len() {
            let mut row = Vec::with_capacity(proj_cols.len());
            for c in &proj_data {
                row.push(c[i].clone());
            }
            out.push(row);
        }
        Ok((out, stats))
    }

    /// Count rows matching `expr` (uses O(1) math shortcuts on `All`, `Const`, and `TypedArith`!).
    pub fn count_where(&self, expr: &Expr) -> Result<(usize, ComputeStats), String> {
        if matches!(expr, Expr::All) {
            return Ok((
                self.rows,
                ComputeStats {
                    columns_total: self.ncols,
                    columns_decoded: 0,
                    columns_skipped: self.ncols,
                    compressed_bytes_total: self.payload.len(),
                    compressed_bytes_read: 0,
                    o1_shortcuts_used: 1,
                    rows_scanned: 0,
                    rows_matched: self.rows,
                },
            ));
        }
        let mut needed = Vec::new();
        expr.needed_cols(&mut needed);
        let (cols, mut stats) = self.decode_selective(&needed)?;
        if let Some(cnt) = try_o1_count(&cols, self.rows, expr) {
            stats.o1_shortcuts_used += 1;
            stats.rows_matched = cnt;
            return Ok((cnt, stats));
        }
        let mask = eval_expr_mask(&cols, self.rows, expr, &mut stats)?;
        let cnt = match mask {
            None => self.rows,
            Some(m) => m.iter().filter(|&&b| b).count(),
        };
        stats.rows_matched = cnt;
        Ok((cnt, stats))
    }

    /// `GROUP BY` directly over dictionary IDs / `DictRle` runs without decoding row strings!
    pub fn group_by(
        &self,
        expr: &Expr,
        key_cols: &[usize],
        aggs: &[AggSpec],
    ) -> Result<(Vec<GroupRow>, ComputeStats), String> {
        if key_cols.is_empty() {
            return Err("group_by requires at least one key column".to_string());
        }
        let mut needed: Vec<usize> = key_cols.to_vec();
        expr.needed_cols(&mut needed);
        for a in aggs {
            if let Some(c) = a.col() {
                if !needed.contains(&c) {
                    needed.push(c);
                }
            }
        }
        let (cols, mut stats) = self.decode_selective(&needed)?;
        let mask = eval_expr_mask(&cols, self.rows, expr, &mut stats)?;

        // Prepare numeric accessors for each AggSpec once.
        let agg_sources: Vec<Option<NumAccessor>> = aggs
            .iter()
            .map(|a| match a.col() {
                None => Ok(None),
                Some(ci) => Ok(Some(NumAccessor::from_col(&cols, ci, self.rows, self.expected_len)?)),
            })
            .collect::<Result<Vec<_>, String>>()?;

        // Fast path: single Dict / DictRle key -> flat Vec indexed directly by dictionary ID!
        if key_cols.len() == 1 {
            let kc = key_cols[0];
            if let Some(col_k) = cols[kc].as_ref() {
                if let Some(n_dict) = col_k.dict_count() {
                    let mut buckets: Vec<Option<Vec<GroupAcc>>> = vec![None; n_dict];
                    match col_k {
                        ColData::Dict { ids, .. } => {
                            stats.rows_scanned = self.rows;
                            for (r, &did) in ids.iter().enumerate() {
                                if mask.as_ref().is_some_and(|m| !m[r]) {
                                    continue;
                                }
                                stats.rows_matched += 1;
                                let accs = buckets[did as usize]
                                    .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()]);
                                update_accs(accs, aggs, &agg_sources, r);
                            }
                        }
                        ColData::DictRle { rvals, rruns, .. } => {
                            let mut r = 0usize;
                            for (&did, &run) in rvals.iter().zip(rruns.iter()) {
                                if mask.is_none() && aggs.iter().all(|a| matches!(a, AggSpec::Count)) {
                                    // O(n_runs) count shortcut!
                                    stats.o1_shortcuts_used += 1;
                                    let accs = buckets[did as usize]
                                        .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()]);
                                    for acc in accs.iter_mut() {
                                        acc.count += run;
                                    }
                                    stats.rows_matched += run;
                                    r += run;
                                    continue;
                                }
                                for row in r..(r + run) {
                                    if mask.as_ref().is_some_and(|m| !m[row]) {
                                        continue;
                                    }
                                    stats.rows_matched += 1;
                                    let accs = buckets[did as usize]
                                        .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()]);
                                    update_accs(accs, aggs, &agg_sources, row);
                                }
                                r += run;
                            }
                            stats.rows_scanned = r;
                        }
                        _ => unreachable!(),
                    }
                    let mut out = Vec::new();
                    for (did, opt) in buckets.into_iter().enumerate() {
                        if let Some(accs) = opt {
                            let key = col_k.dict_slice(did).unwrap_or(&[]).to_vec();
                            let values = finalize_accs(&accs, aggs);
                            out.push(GroupRow {
                                keys: vec![key],
                                values,
                            });
                        }
                    }
                    return Ok((out, stats));
                }
            }
        }

        // General multi-column / mixed-type compressed-domain key grouping.
        let key_accs: Vec<KeyAccessor> = key_cols
            .iter()
            .map(|&ci| KeyAccessor::from_col(&cols, ci, self.rows, self.expected_len))
            .collect::<Result<_, _>>()?;
        let mut map: HashMap<Vec<CompactKey>, Vec<GroupAcc>> = HashMap::new();
        stats.rows_scanned = self.rows;
        for r in 0..self.rows {
            if mask.as_ref().is_some_and(|m| !m[r]) {
                continue;
            }
            stats.rows_matched += 1;
            let k: Vec<CompactKey> = key_accs.iter().map(|ka| ka.key_at(r)).collect();
            let accs = map
                .entry(k)
                .or_insert_with(|| vec![GroupAcc::default(); aggs.len()]);
            update_accs(accs, aggs, &agg_sources, r);
        }
        let mut out = Vec::with_capacity(map.len());
        for (ck, accs) in map {
            let keys: Vec<Vec<u8>> = ck
                .iter()
                .zip(key_accs.iter())
                .map(|(k, ka)| ka.decode_key(k))
                .collect();
            out.push(GroupRow {
                keys,
                values: finalize_accs(&accs, aggs),
            });
        }
        Ok((out, stats))
    }

    /// `ORDER BY` + Top-K partial sort over dictionary ranks or numeric registers.
    /// Set `numeric = true` to sort numeric strings stored inside `Dict` columns numerically.
    pub fn order_by_top_k(
        &self,
        expr: &Expr,
        sort_col: usize,
        descending: bool,
        numeric: bool,
        limit: usize,
        proj_cols: &[usize],
    ) -> Result<(Vec<Vec<Vec<u8>>>, ComputeStats), String> {
        let mut needed: Vec<usize> = proj_cols.to_vec();
        if !needed.contains(&sort_col) {
            needed.push(sort_col);
        }
        expr.needed_cols(&mut needed);
        let (cols, mut stats) = self.decode_selective(&needed)?;
        let mask = eval_expr_mask(&cols, self.rows, expr, &mut stats)?;
        let mut rows: Vec<usize> = match &mask {
            None => (0..self.rows).collect(),
            Some(m) => m.iter().enumerate().filter_map(|(r, &b)| b.then_some(r)).collect(),
        };
        stats.rows_matched = rows.len();
        if limit == 0 || rows.is_empty() {
            return Ok((Vec::new(), stats));
        }
        let k = limit.min(rows.len());

        // Fast compressed-domain order key comparison!
        match cols[sort_col].as_ref().unwrap() {
            ColData::Const(_) => {
                stats.o1_shortcuts_used += 1;
            }
            ColData::Dict { dict_bytes, offsets, ids } => {
                let mut order: Vec<usize> = (0..offsets.len()).collect();
                if numeric {
                    let parsed: Vec<Option<f64>> = offsets
                        .iter()
                        .map(|&(a, b)| parse_f64_ascii(&dict_bytes[a as usize..b as usize]))
                        .collect();
                    order.sort_unstable_by(|&a, &b| match (parsed[a], parsed[b]) {
                        (Some(xa), Some(xb)) => xa.total_cmp(&xb),
                        (Some(_), None) => core::cmp::Ordering::Less,
                        (None, Some(_)) => core::cmp::Ordering::Greater,
                        (None, None) => {
                            let sa = &dict_bytes[offsets[a].0 as usize..offsets[a].1 as usize];
                            let sb = &dict_bytes[offsets[b].0 as usize..offsets[b].1 as usize];
                            sa.cmp(sb)
                        }
                    });
                } else {
                    order.sort_unstable_by(|&a, &b| {
                        let sa = &dict_bytes[offsets[a].0 as usize..offsets[a].1 as usize];
                        let sb = &dict_bytes[offsets[b].0 as usize..offsets[b].1 as usize];
                        sa.cmp(sb)
                    });
                }
                let mut rank = vec![0u32; offsets.len()];
                for (rk, &id) in order.iter().enumerate() {
                    rank[id] = rk as u32;
                }
                let cmp = |&a: &usize, &b: &usize| {
                    let c = rank[ids[a] as usize].cmp(&rank[ids[b] as usize]).then_with(|| a.cmp(&b));
                    if descending { c.reverse() } else { c }
                };
                if k < rows.len() {
                    rows.select_nth_unstable_by(k - 1, cmp);
                    rows.truncate(k);
                }
                rows.sort_unstable_by(cmp);
            }
            ColData::Typed { tag, values, .. } if is_plain_number(*tag) => {
                let cmp = |&a: &usize, &b: &usize| {
                    let c = values[a].cmp(&values[b]).then_with(|| a.cmp(&b));
                    if descending { c.reverse() } else { c }
                };
                if k < rows.len() {
                    rows.select_nth_unstable_by(k - 1, cmp);
                    rows.truncate(k);
                }
                rows.sort_unstable_by(cmp);
            }
            ColData::TypedArith { tag, start, step } if is_plain_number(*tag) => {
                let _ = start;
                stats.o1_shortcuts_used += 1;
                if *step == 0 || !descending {
                    if *step < 0 {
                        rows.reverse();
                    }
                } else if *step > 0 {
                    rows.reverse();
                }
                rows.truncate(k);
            }
            _ => {
                let key_cells = materialize_col_rows(&cols, sort_col, &rows, self.expected_len)?;
                let mut idxs: Vec<usize> = (0..rows.len()).collect();
                let parsed: Vec<Option<f64>> = if numeric {
                    key_cells.iter().map(|c| parse_f64_ascii(c)).collect()
                } else {
                    Vec::new()
                };
                let cmp = |&a: &usize, &b: &usize| {
                    let c = if numeric {
                        match (parsed[a], parsed[b]) {
                            (Some(xa), Some(xb)) => xa.total_cmp(&xb),
                            (Some(_), None) => core::cmp::Ordering::Less,
                            (None, Some(_)) => core::cmp::Ordering::Greater,
                            (None, None) => key_cells[a].cmp(&key_cells[b]),
                        }
                    } else {
                        key_cells[a].cmp(&key_cells[b])
                    }
                    .then_with(|| rows[a].cmp(&rows[b]));
                    if descending { c.reverse() } else { c }
                };
                if k < idxs.len() {
                    idxs.select_nth_unstable_by(k - 1, cmp);
                    idxs.truncate(k);
                }
                idxs.sort_unstable_by(cmp);
                rows = idxs.into_iter().map(|i| rows[i]).collect();
            }
        }
        rows.truncate(k);

        let proj_data: Vec<Vec<Vec<u8>>> = proj_cols
            .iter()
            .map(|&ci| materialize_col_rows(&cols, ci, &rows, self.expected_len))
            .collect::<Result<_, _>>()?;
        let mut out = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            let mut rvec = Vec::with_capacity(proj_cols.len());
            for c in &proj_data {
                rvec.push(c[i].clone());
            }
            out.push(rvec);
        }
        Ok((out, stats))
    }

    /// Exact statistics (Welford variance/stddev + exact quantiles) with O(1) `Const`/`TypedArith` shortcuts!
    pub fn column_stats(
        &self,
        expr: &Expr,
        col: usize,
        quantiles: &[f64],
    ) -> Result<(ColumnStats, ComputeStats), String> {
        let mut needed = vec![col];
        expr.needed_cols(&mut needed);
        let (cols, mut stats) = self.decode_selective(&needed)?;
        let mask = eval_expr_mask(&cols, self.rows, expr, &mut stats)?;

        // O(1) exact mathematical shortcuts when predicate is All!
        if mask.is_none() {
            match cols[col].as_ref().unwrap() {
                ColData::Const(b) => {
                    if let Some(v) = parse_f64_ascii(b) {
                        stats.o1_shortcuts_used += 1;
                        let n = self.rows;
                        let qs = quantiles.iter().map(|_| v).collect();
                        return Ok((
                            ColumnStats {
                                count: n,
                                null_count: 0,
                                sum: v * (n as f64),
                                mean: Some(v),
                                variance_pop: Some(0.0),
                                variance_sample: (n > 1).then_some(0.0),
                                stddev_pop: Some(0.0),
                                stddev_sample: (n > 1).then_some(0.0),
                                min: Some(v),
                                max: Some(v),
                                quantiles: qs,
                            },
                            stats,
                        ));
                    }
                }
                ColData::TypedArith { tag, start, step } if is_plain_number(*tag) => {
                    stats.o1_shortcuts_used += 1;
                    let n = self.rows;
                    let n_f = n as f64;
                    let s0 = *start as f64;
                    let d = *step as f64;
                    let last = s0 + (n.saturating_sub(1) as f64) * d;
                    let mean = (s0 + last) * 0.5;
                    let sum = mean * n_f;
                    // Exact variance of arithmetic progression: d^2 * (n^2 - 1) / 12.
                    let var_pop = d * d * (n_f * n_f - 1.0) / 12.0;
                    let var_samp = if n > 1 {
                        Some(var_pop * n_f / (n_f - 1.0))
                    } else {
                        None
                    };
                    let (lo, hi) = (s0.min(last), s0.max(last));
                    let qs = quantiles
                        .iter()
                        .map(|&q| {
                            let qc = q.clamp(0.0, 1.0);
                            lo + qc * (hi - lo)
                        })
                        .collect();
                    return Ok((
                        ColumnStats {
                            count: n,
                            null_count: 0,
                            sum,
                            mean: Some(mean),
                            variance_pop: Some(var_pop),
                            variance_sample: var_samp,
                            stddev_pop: Some(var_pop.sqrt()),
                            stddev_sample: var_samp.map(|v| v.sqrt()),
                            min: Some(lo),
                            max: Some(hi),
                            quantiles: qs,
                        },
                        stats,
                    ));
                }
                _ => {}
            }
        }

        let acc = NumAccessor::from_col(&cols, col, self.rows, self.expected_len)?;
        let mut wf = Welford::default();
        let mut null_count = 0usize;
        let mut vals = if quantiles.is_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(self.rows)
        };
        stats.rows_scanned = self.rows;
        for r in 0..self.rows {
            if mask.as_ref().is_some_and(|m| !m[r]) {
                continue;
            }
            stats.rows_matched += 1;
            match acc.get_f64(r) {
                Some(x) => {
                    wf.push(x);
                    if !quantiles.is_empty() {
                        vals.push(x);
                    }
                }
                None => null_count += 1,
            }
        }
        let q_out = compute_quantiles(&mut vals, quantiles);
        let vp = wf.variance_pop();
        let vs = wf.variance_sample();
        Ok((
            ColumnStats {
                count: wf.n,
                null_count,
                sum: wf.sum,
                mean: (wf.n > 0).then_some(wf.mean),
                variance_pop: vp,
                variance_sample: vs,
                stddev_pop: vp.map(|v| v.sqrt()),
                stddev_sample: vs.map(|v| v.sqrt()),
                min: wf.min,
                max: wf.max,
                quantiles: q_out,
            },
            stats,
        ))
    }
}

/// Compressed-domain Hash/Dictionary Join across two `TableV2` tables!
/// When both join keys are `Dict`/`DictRle`, matches rows purely via `u32` dictionary-ID remapping
/// without decoding row strings!
pub fn hash_join(
    left: &CompressedTable<'_>,
    left_key: usize,
    right: &CompressedTable<'_>,
    right_key: usize,
    join_type: JoinType,
    left_proj: &[usize],
    right_proj: &[usize],
) -> Result<(Vec<Vec<Vec<u8>>>, ComputeStats, ComputeStats), String> {
    let mut l_need = left_proj.to_vec();
    if !l_need.contains(&left_key) {
        l_need.push(left_key);
    }
    let mut r_need = right_proj.to_vec();
    if !r_need.contains(&right_key) {
        r_need.push(right_key);
    }
    let (l_cols, mut l_stats) = left.decode_selective(&l_need)?;
    let (r_cols, mut r_stats) = right.decode_selective(&r_need)?;

    let mut matched_pairs: Vec<(usize, Option<usize>)> = Vec::new();
    let lk = l_cols[left_key].as_ref().unwrap();
    let rk = r_cols[right_key].as_ref().unwrap();

    if let (Some(ld), Some(rd)) = (lk.dict_count(), rk.dict_count()) {
        // O(|right_dict| + |left_dict| + rows) dictionary-ID remapping fast path!
        let mut r_bytes_to_id: HashMap<&[u8], u32> = HashMap::with_capacity(rd);
        for id in 0..rd {
            r_bytes_to_id.insert(rk.dict_slice(id).unwrap(), id as u32);
        }
        let mut l_to_r: Vec<Option<u32>> = vec![None; ld];
        for id in 0..ld {
            l_to_r[id] = r_bytes_to_id.get(lk.dict_slice(id).unwrap()).copied();
        }
        let r_ids = rk.expand_dict_ids().unwrap();
        let mut r_buckets: Vec<Vec<usize>> = vec![Vec::new(); rd];
        for (rr, &rid) in r_ids.iter().enumerate() {
            r_buckets[rid as usize].push(rr);
        }
        let l_ids = lk.expand_dict_ids().unwrap();
        l_stats.rows_scanned = left.rows;
        r_stats.rows_scanned = right.rows;
        for (lr, &lid) in l_ids.iter().enumerate() {
            if let Some(rid) = l_to_r[lid as usize] {
                let hits = &r_buckets[rid as usize];
                if !hits.is_empty() {
                    for &rr in hits {
                        matched_pairs.push((lr, Some(rr)));
                    }
                    continue;
                }
            }
            if join_type == JoinType::Left {
                matched_pairs.push((lr, None));
            }
        }
    } else {
        // General byte-key hash join fallback.
        let r_rows: Vec<usize> = (0..right.rows).collect();
        let r_keys = materialize_col_rows(&r_cols, right_key, &r_rows, right.expected_len)?;
        let mut r_map: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
        for (rr, k) in r_keys.into_iter().enumerate() {
            r_map.entry(k).or_default().push(rr);
        }
        let l_rows: Vec<usize> = (0..left.rows).collect();
        let l_keys = materialize_col_rows(&l_cols, left_key, &l_rows, left.expected_len)?;
        l_stats.rows_scanned = left.rows;
        r_stats.rows_scanned = right.rows;
        for (lr, k) in l_keys.into_iter().enumerate() {
            if let Some(hits) = r_map.get(&k) {
                for &rr in hits {
                    matched_pairs.push((lr, Some(rr)));
                }
            } else if join_type == JoinType::Left {
                matched_pairs.push((lr, None));
            }
        }
    }

    l_stats.rows_matched = matched_pairs.len();
    r_stats.rows_matched = matched_pairs.iter().filter(|p| p.1.is_some()).count();

    let l_idx: Vec<usize> = matched_pairs.iter().map(|p| p.0).collect();
    let r_idx_present: Vec<usize> = matched_pairs.iter().filter_map(|p| p.1).collect();

    let l_mat: Vec<Vec<Vec<u8>>> = left_proj
        .iter()
        .map(|&ci| materialize_col_rows(&l_cols, ci, &l_idx, left.expected_len))
        .collect::<Result<_, _>>()?;
    let r_mat: Vec<Vec<Vec<u8>>> = right_proj
        .iter()
        .map(|&ci| materialize_col_rows(&r_cols, ci, &r_idx_present, right.expected_len))
        .collect::<Result<_, _>>()?;

    let mut out = Vec::with_capacity(matched_pairs.len());
    let mut rp_cursor = 0usize;
    for (i, &(_, ropt)) in matched_pairs.iter().enumerate() {
        let mut row = Vec::with_capacity(left_proj.len() + right_proj.len());
        for lc in &l_mat {
            row.push(lc[i].clone());
        }
        if ropt.is_some() {
            for rc in &r_mat {
                row.push(rc[rp_cursor].clone());
            }
            rp_cursor += 1;
        } else {
            for _ in right_proj {
                row.push(Vec::new());
            }
        }
        out.push(row);
    }
    Ok((out, l_stats, r_stats))
}

enum DictIdStream<'a> {
    Borrowed(&'a [u32]),
    Owned(Vec<u32>),
}

impl<'a> DictIdStream<'a> {
    fn from_col(col: &'a ColData) -> Option<Self> {
        match col {
            ColData::Dict { ids, .. } => Some(Self::Borrowed(ids)),
            ColData::DictRle { .. } => col.expand_dict_ids().map(Self::Owned),
            _ => None,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Compressed-domain streaming hash/dictionary join + aggregation with ZERO row materialization.
///
/// Matches join keys directly via `u32` dictionary-ID remapping when both keys are `Dict`/`DictRle`
/// (with byte-key fallback), groups directly in flat dict-ID buckets (or one global bucket when
/// `group_by` is `None`), and evaluates `aggs` without allocating intermediate joined row vectors.
pub fn hash_join_agg(
    left: &CompressedTable<'_>,
    left_key: usize,
    right: &CompressedTable<'_>,
    right_key: usize,
    join_type: JoinType,
    group_by: Option<(JoinSide, usize)>,
    aggs: &[JoinAggSpec],
) -> Result<(Vec<GroupRow>, ComputeStats, ComputeStats), String> {
    let mut l_need = vec![left_key];
    let mut r_need = vec![right_key];
    if let Some((side, gcol)) = group_by {
        let target = match side {
            JoinSide::Left => &mut l_need,
            JoinSide::Right => &mut r_need,
        };
        if !target.contains(&gcol) {
            target.push(gcol);
        }
    }
    for spec in aggs {
        if let Some(c) = spec.agg.col() {
            let target = match spec.side {
                JoinSide::Left => &mut l_need,
                JoinSide::Right => &mut r_need,
            };
            if !target.contains(&c) {
                target.push(c);
            }
        }
    }

    let (l_cols, mut l_stats) = left.decode_selective(&l_need)?;
    let (r_cols, mut r_stats) = right.decode_selective(&r_need)?;
    let plain_aggs: Vec<AggSpec> = aggs.iter().map(|s| s.agg).collect();
    let agg_sources: Vec<Option<NumAccessor>> = aggs
        .iter()
        .map(|s| match s.agg.col() {
            None => Ok(None),
            Some(ci) => Ok(Some(match s.side {
                JoinSide::Left => NumAccessor::from_col(&l_cols, ci, left.rows, left.expected_len)?,
                JoinSide::Right => NumAccessor::from_col(&r_cols, ci, right.rows, right.expected_len)?,
            })),
        })
        .collect::<Result<Vec<_>, String>>()?;

    let update_pair = |accs: &mut [GroupAcc], lr: usize, ropt: Option<usize>| {
        for ((acc, spec), src) in accs.iter_mut().zip(aggs.iter()).zip(agg_sources.iter()) {
            match spec.side {
                JoinSide::Left => update_acc_at(acc, &spec.agg, src.as_ref(), lr),
                JoinSide::Right => {
                    if let Some(rr) = ropt {
                        update_acc_at(acc, &spec.agg, src.as_ref(), rr);
                    }
                }
            }
        }
    };

    let lk = l_cols[left_key].as_ref().unwrap();
    let rk = r_cols[right_key].as_ref().unwrap();
    l_stats.rows_scanned = left.rows;
    r_stats.rows_scanned = right.rows;

    // Fast path: dict-ID join keys + flat bucket array.
    // Supports `None` (global), `Left` Dict/DictRle, and ANY `Right` column (mapped in O(right.rows)
    // so star-schema joins on numeric/string dimension attributes never hash/materialize left rows!).
    enum FastGroup<'a> {
        Global,
        LeftDict(&'a ColData, Option<DictIdStream<'a>>),
        RightMapped { r_row_to_bid: Vec<u32>, keys: Vec<Vec<u8>> },
    }

    let fast_group: Option<FastGroup<'_>> = match group_by {
        None => Some(FastGroup::Global),
        Some((JoinSide::Left, gcol)) => {
            let col = l_cols[gcol].as_ref().unwrap();
            col.dict_count().map(|_| {
                let stream = (gcol != left_key).then(|| DictIdStream::from_col(col).unwrap());
                FastGroup::LeftDict(col, stream)
            })
        }
        Some((JoinSide::Right, gcol)) => {
            let col = r_cols[gcol].as_ref().unwrap();
            if let Some(rd) = col.dict_count() {
                let r_gids = DictIdStream::from_col(col).unwrap();
                let mut keys = Vec::with_capacity(rd);
                for id in 0..rd {
                    keys.push(col.dict_slice(id).unwrap_or(&[]).to_vec());
                }
                Some(FastGroup::RightMapped {
                    r_row_to_bid: r_gids.as_slice().to_vec(),
                    keys,
                })
            } else {
                let r_rows: Vec<usize> = (0..right.rows).collect();
                let r_cells = materialize_col_rows(&r_cols, gcol, &r_rows, right.expected_len)?;
                let mut key_to_bid: HashMap<Vec<u8>, u32> = HashMap::new();
                let mut keys = Vec::new();
                let mut r_row_to_bid = Vec::with_capacity(right.rows);
                for cell in r_cells {
                    let bid = match key_to_bid.get(&cell) {
                        Some(&id) => id,
                        None => {
                            let id = keys.len() as u32;
                            keys.push(cell.clone());
                            key_to_bid.insert(cell, id);
                            id
                        }
                    };
                    r_row_to_bid.push(bid);
                }
                Some(FastGroup::RightMapped { r_row_to_bid, keys })
            }
        }
    };

    // Primary fast path: whenever the FACT (left) join key is `Dict`/`DictRle`, remap each
    // distinct left dictionary entry once against the RIGHT key column (of ANY encoding —
    // dimension primary keys are typically unique so `table_v2` stores them as `COL_RAW`/`COL_TYPED`,
    // NOT `COL_DICT`!). Zero left-key materialization and zero per-row hashing!
    if let (Some(ld), Some(fg)) = (lk.dict_count(), fast_group) {
        let mut l_to_r_rows: Vec<Vec<usize>> = vec![Vec::new(); ld];
        if let Some(rd) = rk.dict_count() {
            let mut r_bytes_to_id: HashMap<&[u8], u32> = HashMap::with_capacity(rd);
            for id in 0..rd {
                r_bytes_to_id.insert(rk.dict_slice(id).unwrap(), id as u32);
            }
            let r_ids_stream = DictIdStream::from_col(rk).unwrap();
            let mut r_buckets: Vec<Vec<usize>> = vec![Vec::new(); rd];
            for (rr, &rid) in r_ids_stream.as_slice().iter().enumerate() {
                r_buckets[rid as usize].push(rr);
            }
            for id in 0..ld {
                if let Some(&rid) = r_bytes_to_id.get(lk.dict_slice(id).unwrap()) {
                    l_to_r_rows[id].extend_from_slice(&r_buckets[rid as usize]);
                }
            }
        } else {
            let r_rows: Vec<usize> = (0..right.rows).collect();
            let r_keys = materialize_col_rows(&r_cols, right_key, &r_rows, right.expected_len)?;
            let mut r_map: HashMap<Vec<u8>, Vec<usize>> = HashMap::with_capacity(right.rows);
            for (rr, k) in r_keys.into_iter().enumerate() {
                r_map.entry(k).or_default().push(rr);
            }
            for id in 0..ld {
                if let Some(hits) = r_map.get(lk.dict_slice(id).unwrap()) {
                    l_to_r_rows[id].extend_from_slice(hits);
                }
            }
        }
        let l_ids_stream = DictIdStream::from_col(lk).unwrap();
        let l_ids = l_ids_stream.as_slice();

        let n_buckets = match &fg {
            FastGroup::Global => 1,
            FastGroup::LeftDict(c, _) => c.dict_count().unwrap(),
            FastGroup::RightMapped { keys, .. } => keys.len(),
        };
        let mut buckets: Vec<Option<Vec<GroupAcc>>> = vec![None; n_buckets];
        let mut null_bucket: Option<Vec<GroupAcc>> = None;

        for (lr, &lid) in l_ids.iter().enumerate() {
            let hits = &l_to_r_rows[lid as usize];
            if !hits.is_empty() {
                for &rr in hits {
                    let bid = match &fg {
                        FastGroup::Global => 0usize,
                        FastGroup::LeftDict(_, st) => match st {
                            Some(s) => s.as_slice()[lr] as usize,
                            None => lid as usize,
                        },
                        FastGroup::RightMapped { r_row_to_bid, .. } => r_row_to_bid[rr] as usize,
                    };
                    let accs = buckets[bid]
                        .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()]);
                    update_pair(accs, lr, Some(rr));
                    l_stats.rows_matched += 1;
                    r_stats.rows_matched += 1;
                }
            } else if join_type == JoinType::Left {
                let accs = match &fg {
                    FastGroup::Global => buckets[0]
                        .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()]),
                    FastGroup::LeftDict(_, st) => {
                        let bid = match st {
                            Some(s) => s.as_slice()[lr] as usize,
                            None => lid as usize,
                        };
                        buckets[bid]
                            .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()])
                    }
                    FastGroup::RightMapped { .. } => null_bucket
                        .get_or_insert_with(|| vec![GroupAcc::default(); aggs.len()]),
                };
                update_pair(accs, lr, None);
                l_stats.rows_matched += 1;
            }
        }

        let mut out = Vec::new();
        for (bid, opt) in buckets.into_iter().enumerate() {
            if let Some(accs) = opt {
                let keys = match &fg {
                    FastGroup::Global => Vec::new(),
                    FastGroup::LeftDict(c, _) => vec![c.dict_slice(bid).unwrap_or(&[]).to_vec()],
                    FastGroup::RightMapped { keys, .. } => vec![keys[bid].clone()],
                };
                out.push(GroupRow {
                    keys,
                    values: finalize_accs(&accs, &plain_aggs),
                });
            }
        }
        if let Some(accs) = null_bucket {
            out.push(GroupRow {
                keys: vec![Vec::new()],
                values: finalize_accs(&accs, &plain_aggs),
            });
        }
        return Ok((out, l_stats, r_stats));
    }

    // General streaming byte-key fallback (still zero joined-row materialization).
    let r_rows: Vec<usize> = (0..right.rows).collect();
    let r_keys = materialize_col_rows(&r_cols, right_key, &r_rows, right.expected_len)?;
    let mut r_map: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
    for (rr, k) in r_keys.into_iter().enumerate() {
        r_map.entry(k).or_default().push(rr);
    }
    let l_rows: Vec<usize> = (0..left.rows).collect();
    let l_keys = materialize_col_rows(&l_cols, left_key, &l_rows, left.expected_len)?;
    let l_gkeys = match group_by {
        Some((JoinSide::Left, gcol)) => {
            Some(materialize_col_rows(&l_cols, gcol, &l_rows, left.expected_len)?)
        }
        _ => None,
    };
    let r_gkeys = match group_by {
        Some((JoinSide::Right, gcol)) => {
            Some(materialize_col_rows(&r_cols, gcol, &r_rows, right.expected_len)?)
        }
        _ => None,
    };

    let mut groups: HashMap<Vec<u8>, Vec<GroupAcc>> = HashMap::new();
    for (lr, k) in l_keys.into_iter().enumerate() {
        if let Some(hits) = r_map.get(&k) {
            for &rr in hits {
                let gk = if let Some(ref lg) = l_gkeys {
                    lg[lr].as_slice()
                } else if let Some(ref rg) = r_gkeys {
                    rg[rr].as_slice()
                } else {
                    &[]
                };
                let accs = match groups.get_mut(gk) {
                    Some(v) => v,
                    None => groups
                        .entry(gk.to_vec())
                        .or_insert_with(|| vec![GroupAcc::default(); aggs.len()]),
                };
                update_pair(accs, lr, Some(rr));
                l_stats.rows_matched += 1;
                r_stats.rows_matched += 1;
            }
        } else if join_type == JoinType::Left {
            let gk = if let Some(ref lg) = l_gkeys {
                lg[lr].as_slice()
            } else {
                &[]
            };
            let accs = match groups.get_mut(gk) {
                Some(v) => v,
                None => groups
                    .entry(gk.to_vec())
                    .or_insert_with(|| vec![GroupAcc::default(); aggs.len()]),
            };
            update_pair(accs, lr, None);
            l_stats.rows_matched += 1;
        }
    }

    let out = groups
        .into_iter()
        .map(|(gk, accs)| GroupRow {
            keys: if group_by.is_some() { vec![gk] } else { Vec::new() },
            values: finalize_accs(&accs, &plain_aggs),
        })
        .collect();
    Ok((out, l_stats, r_stats))
}

// ---------- Compressed Records (JSONL / structured log) selective field engine ----------

#[derive(Debug, Clone)]
pub struct CompressedRecords<'a> {
    payload: &'a [u8],
    expected_len: usize,
    total_lines: usize,
    schema_ids: Vec<u8>,
    schemas: Vec<RecordSchemaMeta>,
}

#[derive(Debug, Clone)]
struct RecordSchemaMeta {
    ncols: usize,
    rows: usize,
    literals: Vec<Vec<u8>>,
    col_offs: Vec<usize>,
    col_lens: Vec<usize>,
}

impl<'a> CompressedRecords<'a> {
    pub fn open_frame(frame: &'a [u8]) -> Result<Self, String> {
        let (expected_len, payload) = extract_transform_payload(frame, TransformId::Records)?;
        Self::open_payload(payload, expected_len)
    }

    pub fn open_payload(payload: &'a [u8], expected_len: usize) -> Result<Self, String> {
        let mut pos = 0usize;
        let mode = *payload.get(pos).ok_or_else(|| "truncated record mode".to_string())?;
        let flags = *payload.get(pos + 1).ok_or_else(|| "truncated record flags".to_string())?;
        pos += 2;
        if !matches!(mode, REC_MODE_JSONL | REC_MODE_LOG) || flags > 3 {
            return Err("invalid record header".to_string());
        }
        let total_lines = usize::try_from(read_varint(payload, &mut pos)?)
            .map_err(|_| "lines overflow".to_string())?;
        let nschemas = *payload.get(pos).ok_or_else(|| "truncated nschemas".to_string())? as usize;
        pos += 1;
        if nschemas == 0 || nschemas > REC_MAX_SCHEMAS {
            return Err("invalid record nschemas".to_string());
        }
        let schema_ids = col_entropy::read_block(payload, &mut pos, total_lines)?;
        let verb_raw_len = usize::try_from(read_varint(payload, &mut pos)?)
            .map_err(|_| "verb len overflow".to_string())?;
        if verb_raw_len > 0 {
            let plen = usize::try_from(read_varint(payload, &mut pos)?)
                .map_err(|_| "verb plen overflow".to_string())?;
            pos = pos
                .checked_add(plen)
                .filter(|&e| e <= payload.len())
                .ok_or_else(|| "truncated verb blob".to_string())?;
        }
        let mut schemas = Vec::with_capacity(nschemas);
        for _ in 0..nschemas {
            let ncols = *payload.get(pos).ok_or_else(|| "truncated schema ncols".to_string())? as usize;
            pos += 1;
            let rows = usize::try_from(read_varint(payload, &mut pos)?)
                .map_err(|_| "schema rows overflow".to_string())?;
            if ncols == 0 || ncols > REC_MAX_SLOTS {
                return Err("invalid schema ncols".to_string());
            }
            let tlen = usize::try_from(read_varint(payload, &mut pos)?)
                .map_err(|_| "tpl len overflow".to_string())?;
            let tend = pos
                .checked_add(tlen)
                .filter(|&e| e <= payload.len())
                .ok_or_else(|| "truncated tpl".to_string())?;
            let tpl = &payload[pos..tend];
            pos = tend;
            let mut tp = 0usize;
            let mut literals = Vec::with_capacity(ncols + 1);
            for _ in 0..(ncols + 1) {
                let l = usize::try_from(read_varint(tpl, &mut tp)?)
                    .map_err(|_| "lit overflow".to_string())?;
                let e = tp
                    .checked_add(l)
                    .filter(|&e| e <= tpl.len())
                    .ok_or_else(|| "truncated lit".to_string())?;
                literals.push(tpl[tp..e].to_vec());
                tp = e;
            }
            let mut col_offs = Vec::with_capacity(ncols);
            let mut col_lens = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                let s = pos;
                skip_record_col(payload, &mut pos, rows)?;
                col_offs.push(s);
                col_lens.push(pos - s);
            }
            schemas.push(RecordSchemaMeta {
                ncols,
                rows,
                literals,
                col_offs,
                col_lens,
            });
        }
        if pos != payload.len() {
            return Err("trailing bytes in records payload".to_string());
        }
        Ok(Self {
            payload,
            expected_len,
            total_lines,
            schema_ids,
            schemas,
        })
    }

    pub fn total_lines(&self) -> usize {
        self.total_lines
    }

    pub fn schema_count(&self) -> usize {
        self.schemas.len()
    }

    pub fn schema_rows(&self, schema_idx: usize) -> Option<usize> {
        self.schemas.get(schema_idx).map(|s| s.rows)
    }

    pub fn schema_literals(&self, schema_idx: usize) -> Option<&[Vec<u8>]> {
        self.schemas.get(schema_idx).map(|s| s.literals.as_slice())
    }

    /// Count matching lines in `schema_idx` where slot `col` equals `value`, skipping all other slots!
    pub fn count_slot_eq(
        &self,
        schema_idx: usize,
        col: usize,
        value: &[u8],
    ) -> Result<(usize, ComputeStats), String> {
        let _ = &self.schema_ids;
        let sd = self
            .schemas
            .get(schema_idx)
            .ok_or_else(|| "schema index out of bounds".to_string())?;
        if col >= sd.ncols {
            return Err("slot index out of bounds".to_string());
        }
        let mut pos = sd.col_offs[col];
        let mut stats = ComputeStats {
            columns_total: sd.ncols,
            columns_decoded: 1,
            columns_skipped: sd.ncols - 1,
            compressed_bytes_total: self.payload.len(),
            compressed_bytes_read: sd.col_lens[col],
            o1_shortcuts_used: 0,
            rows_scanned: sd.rows,
            rows_matched: 0,
        };
        let tag = *self.payload.get(pos).ok_or_else(|| "truncated slot tag".to_string())?;
        pos += 1;
        let count = match tag {
            1 => {
                // COL_CONST
                let l = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "const len overflow".to_string())?;
                let end = pos + l;
                stats.o1_shortcuts_used = 1;
                if &self.payload[pos..end] == value {
                    sd.rows
                } else {
                    0
                }
            }
            5 | 6 => {
                // COL_DICT_BYTE | COL_DICT_RLE
                let raw_len = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "dict raw overflow".to_string())?;
                let plen = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "dict plen overflow".to_string())?;
                let end = pos + plen;
                let dict_bytes = decode_blob(&self.payload[pos..end], raw_len)?;
                pos = end;
                let mut dp = 0usize;
                let cnt = usize::try_from(read_varint(&dict_bytes, &mut dp)?)
                    .map_err(|_| "dict cnt overflow".to_string())?;
                let mut match_id: Option<i64> = None;
                for id in 0..cnt {
                    let l = usize::try_from(read_varint(&dict_bytes, &mut dp)?)
                        .map_err(|_| "dict entry overflow".to_string())?;
                    if &dict_bytes[dp..dp + l] == value {
                        match_id = Some(id as i64);
                    }
                    dp += l;
                }
                let Some(mid) = match_id else {
                    return Ok((0, stats));
                };
                if tag == 5 {
                    let ids = col_entropy::read_block(self.payload, &mut pos, sd.rows)?;
                    ids.iter().filter(|&&id| id as i64 == mid).count()
                } else {
                    let nruns = usize::try_from(read_varint(self.payload, &mut pos)?)
                        .map_err(|_| "rle runs overflow".to_string())?;
                    let rv = decode_i64_series(self.payload, &mut pos, nruns)?;
                    let rr = decode_i64_series(self.payload, &mut pos, nruns)?;
                    let mut sum = 0usize;
                    for (v, rm1) in rv.into_iter().zip(rr.into_iter()) {
                        if v == mid {
                            sum += (rm1 as usize) + 1;
                        }
                    }
                    sum
                }
            }
            2 => {
                // COL_INT_SERIES
                let Some(want) = parse_i64_ascii(value) else {
                    return Ok((0, stats));
                };
                match decode_i64_series_compact(self.payload, &mut pos, sd.rows)? {
                    IntSeries::Const(v) => {
                        stats.o1_shortcuts_used = 1;
                        if v == want { sd.rows } else { 0 }
                    }
                    IntSeries::Arith { start, step } => {
                        stats.o1_shortcuts_used = 1;
                        count_arith_eq(start, step, sd.rows, want)
                    }
                    IntSeries::Values(vs) => vs.iter().filter(|&&v| v == want).count(),
                }
            }
            _ => {
                let cells = self.decode_slot_bytes(schema_idx, col)?;
                cells.iter().filter(|c| c.as_slice() == value).count()
            }
        };
        stats.rows_matched = count;
        Ok((count, stats))
    }

    pub fn decode_slot_bytes(&self, schema_idx: usize, col: usize) -> Result<Vec<Vec<u8>>, String> {
        let sd = self
            .schemas
            .get(schema_idx)
            .ok_or_else(|| "schema index out of bounds".to_string())?;
        let mut pos = sd.col_offs[col];
        let tag = *self.payload.get(pos).ok_or_else(|| "truncated slot tag".to_string())?;
        pos += 1;
        match tag {
            1 => {
                let l = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "const len overflow".to_string())?;
                Ok(vec![self.payload[pos..pos + l].to_vec(); sd.rows])
            }
            2 => {
                let vs = decode_i64_series(self.payload, &mut pos, sd.rows)?;
                Ok(vs.into_iter().map(|v| v.to_string().into_bytes()).collect())
            }
            3 => {
                let low = self.payload[pos];
                let high = self.payload[pos + 1];
                pos += 2;
                let vs = decode_i64_series(self.payload, &mut pos, sd.rows)?;
                Ok(vs
                    .into_iter()
                    .map(|v| {
                        let mut buf = Vec::with_capacity(24);
                        write_decimal_fast(&mut buf, v, low, high);
                        buf
                    })
                    .collect())
            }
            5 | 6 => {
                let raw_len = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "dict raw overflow".to_string())?;
                let plen = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "dict plen overflow".to_string())?;
                let dict_bytes = decode_blob(&self.payload[pos..pos + plen], raw_len)?;
                pos += plen;
                let mut dp = 0usize;
                let cnt = usize::try_from(read_varint(&dict_bytes, &mut dp)?)
                    .map_err(|_| "dict cnt overflow".to_string())?;
                let mut offs = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    let l = usize::try_from(read_varint(&dict_bytes, &mut dp)?)
                        .map_err(|_| "dict entry overflow".to_string())?;
                    offs.push((dp, dp + l));
                    dp += l;
                }
                let ids: Vec<usize> = if tag == 5 {
                    col_entropy::read_block(self.payload, &mut pos, sd.rows)?
                        .into_iter()
                        .map(|v| v as usize)
                        .collect()
                } else {
                    let nruns = usize::try_from(read_varint(self.payload, &mut pos)?)
                        .map_err(|_| "rle runs overflow".to_string())?;
                    let rv = decode_i64_series(self.payload, &mut pos, nruns)?;
                    let rr = decode_i64_series(self.payload, &mut pos, nruns)?;
                    let mut out = Vec::with_capacity(sd.rows);
                    for (v, rm1) in rv.into_iter().zip(rr.into_iter()) {
                        out.resize(out.len() + rm1 as usize + 1, v as usize);
                    }
                    out
                };
                Ok(ids.into_iter().map(|id| dict_bytes[offs[id].0..offs[id].1].to_vec()).collect())
            }
            0 => {
                let raw_len = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "raw len overflow".to_string())?;
                let plen = usize::try_from(read_varint(self.payload, &mut pos)?)
                    .map_err(|_| "raw plen overflow".to_string())?;
                let bytes = decode_blob(&self.payload[pos..pos + plen], raw_len)?;
                let mut bp = 0usize;
                let mut out = Vec::with_capacity(sd.rows);
                for _ in 0..sd.rows {
                    let l = usize::try_from(read_varint(&bytes, &mut bp)?)
                        .map_err(|_| "cell len overflow".to_string())?;
                    out.push(bytes[bp..bp + l].to_vec());
                    bp += l;
                }
                Ok(out)
            }
            7 => {
                let src = self.payload[pos] as usize;
                let _ = self.expected_len;
                self.decode_slot_bytes(schema_idx, src)
            }
            _ => Err(format!("unsupported record slot tag {tag} for decode_slot_bytes")),
        }
    }
}

fn skip_record_col(data: &[u8], pos: &mut usize, rows: usize) -> Result<(), String> {
    let tag = *data.get(*pos).ok_or_else(|| "truncated record col tag".to_string())?;
    *pos += 1;
    let skip_b = |data: &[u8], pos: &mut usize, n: usize| -> Result<(), String> {
        *pos = pos
            .checked_add(n)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated record col bytes".to_string())?;
        Ok(())
    };
    match tag {
        0 => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?)
                .map_err(|_| "record raw plen overflow".to_string())?;
            skip_b(data, pos, plen)
        }
        1 => {
            let l = usize::try_from(read_varint(data, pos)?)
                .map_err(|_| "record const len overflow".to_string())?;
            skip_b(data, pos, l)
        }
        2 => skip_i64_series(data, pos, rows),
        3 => {
            skip_b(data, pos, 2)?;
            skip_i64_series(data, pos, rows)
        }
        4 => {
            skip_b(data, pos, 1)?;
            skip_i64_series(data, pos, rows)
        }
        5 => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?)
                .map_err(|_| "record dict plen overflow".to_string())?;
            skip_b(data, pos, plen)?;
            skip_block(data, pos)
        }
        6 => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?)
                .map_err(|_| "record dict plen overflow".to_string())?;
            skip_b(data, pos, plen)?;
            let nruns = usize::try_from(read_varint(data, pos)?)
                .map_err(|_| "record rle runs overflow".to_string())?;
            skip_i64_series(data, pos, nruns)?;
            skip_i64_series(data, pos, nruns)
        }
        7 => skip_b(data, pos, 1),
        8 => skip_i64_series(data, pos, rows),
        _ => Err(format!("unknown record col tag {tag}")),
    }
}

// ---------- Streaming NumericVec stats (Welford variance/stddev + quantiles) ----------

/// Stream a `PZS\x07` `NumericVec` frame of `f64` elements computing exact Welford stats and quantiles.
pub fn query_numeric_stats_f64(
    frame: &[u8],
    min_ge: Option<f64>,
    max_le: Option<f64>,
    quantiles: &[f64],
) -> Result<ColumnStats, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::NumericVec)?;
    if raw_len % 8 != 0 {
        return Err("numeric f64 frame not 8-byte aligned".to_string());
    }
    let mut wf = Welford::default();
    let mut vals = Vec::new();
    stream_numeric_blocks(payload, raw_len, |chunk| {
        for c in chunk.chunks_exact(8) {
            let x = f64::from_le_bytes(c.try_into().unwrap());
            if min_ge.is_some_and(|lo| !(x >= lo)) || max_le.is_some_and(|hi| !(x <= hi)) {
                continue;
            }
            wf.push(x);
            if !quantiles.is_empty() {
                vals.push(x);
            }
        }
    })?;
    let q_out = compute_quantiles(&mut vals, quantiles);
    let vp = wf.variance_pop();
    let vs = wf.variance_sample();
    Ok(ColumnStats {
        count: wf.n,
        null_count: 0,
        sum: wf.sum,
        mean: (wf.n > 0).then_some(wf.mean),
        variance_pop: vp,
        variance_sample: vs,
        stddev_pop: vp.map(|v| v.sqrt()),
        stddev_sample: vs.map(|v| v.sqrt()),
        min: wf.min,
        max: wf.max,
        quantiles: q_out,
    })
}

/// Stream a `PZS\x07` `NumericVec` frame of `i32` elements computing exact Welford stats and quantiles.
pub fn query_numeric_stats_i32(
    frame: &[u8],
    min_ge: Option<i32>,
    max_le: Option<i32>,
    quantiles: &[f64],
) -> Result<ColumnStats, String> {
    let (raw_len, payload) = extract_transform_payload(frame, TransformId::NumericVec)?;
    if raw_len % 4 != 0 {
        return Err("numeric i32 frame not 4-byte aligned".to_string());
    }
    let mut wf = Welford::default();
    let mut vals = Vec::new();
    stream_numeric_blocks(payload, raw_len, |chunk| {
        for c in chunk.chunks_exact(4) {
            let x = i32::from_le_bytes(c.try_into().unwrap());
            if min_ge.is_some_and(|lo| x < lo) || max_le.is_some_and(|hi| x > hi) {
                continue;
            }
            let xf = x as f64;
            wf.push(xf);
            if !quantiles.is_empty() {
                vals.push(xf);
            }
        }
    })?;
    let q_out = compute_quantiles(&mut vals, quantiles);
    let vp = wf.variance_pop();
    let vs = wf.variance_sample();
    Ok(ColumnStats {
        count: wf.n,
        null_count: 0,
        sum: wf.sum,
        mean: (wf.n > 0).then_some(wf.mean),
        variance_pop: vp,
        variance_sample: vs,
        stddev_pop: vp.map(|v| v.sqrt()),
        stddev_sample: vs.map(|v| v.sqrt()),
        min: wf.min,
        max: wf.max,
        quantiles: q_out,
    })
}

fn stream_numeric_blocks<F: FnMut(&[u8])>(
    payload: &[u8],
    expected_len: usize,
    mut on_chunk: F,
) -> Result<(), String> {
    const BLOCK_BYTES: usize = 65536;
    let first = *payload.first().ok_or_else(|| "truncated numeric width".to_string())?;
    if first == 0x84 || first == 0x88 {
        let width = if first == 0x88 { 8 } else { 4 };
        return stream_alp_blocks(width, payload, expected_len, on_chunk);
    }
    if first == 0x90 {
        let buf = prism_lzx::v7::numeric_vec::decompress(payload, expected_len)?;
        on_chunk(&buf);
        return Ok(());
    }
    let width = first as usize;
    if !matches!(width, 2 | 4 | 8) {
        return Err("invalid numeric width".to_string());
    }
    let mut pos = 1usize;
    let tail_len = usize::try_from(read_varint(payload, &mut pos)?)
        .map_err(|_| "numeric tail overflow".to_string())?;
    let tend = pos
        .checked_add(tail_len)
        .filter(|&e| e <= payload.len())
        .ok_or_else(|| "truncated numeric tail".to_string())?;
    let tail = &payload[pos..tend];
    pos = tend;
    let body_len = expected_len - tail_len;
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
            let end = pos + chunk_len;
            dst.copy_from_slice(&payload[pos..end]);
            pos = end;
        } else {
            let sidx = (mode >> 5) as usize;
            let base_mode = mode & 0x1F;
            let stride = 1usize << sidx;
            planes.clear();
            for _ in 0..width {
                col_entropy::read_block_into(payload, &mut pos, chunk_elems, &mut planes)?;
            }
            inverse_numeric_strided(&planes, width, base_mode, stride, dst);
        }
        on_chunk(dst);
        offset += chunk_len;
    }
    if !tail.is_empty() {
        on_chunk(tail);
    }
    Ok(())
}

fn stream_alp_blocks<F: FnMut(&[u8])>(
    width: usize,
    payload: &[u8],
    expected_len: usize,
    mut on_chunk: F,
) -> Result<(), String> {
    const BLOCK_BYTES: usize = 65536;
    let mut pos = 1usize;
    let ch = *payload.get(pos).ok_or_else(|| "truncated alp ch".to_string())? as usize;
    let dmask = *payload.get(pos + 1).ok_or_else(|| "truncated alp dmask".to_string())?;
    pos += 2;
    let mut exps = [0u8; 8];
    for c in 0..ch {
        exps[c] = payload[pos + c];
    }
    pos += ch;
    let tail_len = usize::try_from(read_varint(payload, &mut pos)?)
        .map_err(|_| "alp tail overflow".to_string())?;
    let tail = &payload[pos..pos + tail_len];
    pos += tail_len;
    let body_len = expected_len - tail_len;
    let elems_per_block = BLOCK_BYTES / width;
    let mut chunk_buf = vec![0u8; BLOCK_BYTES.min(body_len)];
    let mut planes = vec![0u8; BLOCK_BYTES];
    let mut p0 = Vec::with_capacity(elems_per_block);
    let cmask = ch - 1;
    let mut offset = 0usize;
    while offset < body_len {
        let chunk_elems = elems_per_block.min((body_len - offset) / width);
        let chunk_len = chunk_elems * width;
        let bmode = payload[pos];
        pos += 1;
        let dst = &mut chunk_buf[..chunk_len];
        if bmode == 0xFF {
            dst.copy_from_slice(&payload[pos..pos + chunk_len]);
            pos += chunk_len;
            on_chunk(dst);
            offset += chunk_len;
            continue;
        }
        let pmask = payload[pos];
        pos += 1;
        for p in 0..width {
            let sl = &mut planes[p * chunk_elems..(p + 1) * chunk_elems];
            if (pmask & (1u8 << p)) != 0 {
                p0.clear();
                col_entropy::read_block_into(payload, &mut pos, chunk_elems, &mut p0)?;
                sl.copy_from_slice(&p0);
            } else {
                sl.fill(0);
            }
        }
        let mut prev_q = [0i64; 8];
        if width == 8 {
            for (i, c) in dst.chunks_exact_mut(8).enumerate() {
                let s = i & cmask;
                let z = u64::from_le_bytes([
                    planes[i],
                    planes[chunk_elems + i],
                    planes[2 * chunk_elems + i],
                    planes[3 * chunk_elems + i],
                    planes[4 * chunk_elems + i],
                    planes[5 * chunk_elems + i],
                    planes[6 * chunk_elems + i],
                    planes[7 * chunk_elems + i],
                ]);
                let q = prev_q[s].wrapping_add(unzig64(z) as i64);
                prev_q[s] = q;
                let e = exps[s] as usize;
                let v = if (dmask & (1u8 << s)) != 0 {
                    (q as f64) / POW10_F64[e]
                } else {
                    (q as f64) * INV10_F64[e]
                };
                c.copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                let s = i & cmask;
                let z = u32::from_le_bytes([
                    planes[i],
                    planes[chunk_elems + i],
                    planes[2 * chunk_elems + i],
                    planes[3 * chunk_elems + i],
                ]);
                let q = (prev_q[s] as i32).wrapping_add(unzig32(z) as i32);
                prev_q[s] = q as i64;
                let e = exps[s] as usize;
                let v = if (dmask & (1u8 << s)) != 0 {
                    (q as f32) / POW10_F32[e]
                } else {
                    (q as f32) * INV10_F32[e]
                };
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        let n_exc = usize::try_from(read_varint(payload, &mut pos)?)
            .map_err(|_| "alp exc overflow".to_string())?;
        let idx_sl = &payload[pos..pos + n_exc * 2];
        pos += n_exc * 2;
        let val_sl = &payload[pos..pos + n_exc * width];
        pos += n_exc * width;
        for ei in 0..n_exc {
            let idx = u16::from_le_bytes([idx_sl[ei * 2], idx_sl[ei * 2 + 1]]) as usize;
            dst[idx * width..(idx + 1) * width]
                .copy_from_slice(&val_sl[ei * width..(ei + 1) * width]);
        }
        on_chunk(dst);
        offset += chunk_len;
    }
    if !tail.is_empty() {
        on_chunk(tail);
    }
    Ok(())
}

#[inline(always)]
fn unzig16(z: u16) -> u16 { (z >> 1) ^ 0u16.wrapping_sub(z & 1) }
#[inline(always)]
fn unzig32(z: u32) -> u32 { (z >> 1) ^ 0u32.wrapping_sub(z & 1) }
#[inline(always)]
fn unzig64(z: u64) -> u64 { (z >> 1) ^ 0u64.wrapping_sub(z & 1) }
#[inline(always)]
fn unord32(o: u32) -> u32 { if (o & 0x8000_0000) != 0 { o ^ 0x8000_0000 } else { !o } }
#[inline(always)]
fn unord64(o: u64) -> u64 { if (o & 0x8000_0000_0000_0000) != 0 { o ^ 0x8000_0000_0000_0000 } else { !o } }

fn inverse_numeric_strided(planes: &[u8], width: usize, mode: u8, stride: usize, dst: &mut [u8]) {
    let count = dst.len() / width;
    let mask = stride - 1;
    match width {
        2 => {
            let (mut p1, mut p2) = ([0u16; 8], [0u16; 8]);
            for (i, c) in dst.chunks_exact_mut(2).enumerate() {
                let s = i & mask;
                let v = u16::from_le_bytes([planes[i], planes[count + i]]);
                let w = match mode {
                    1 => v.wrapping_add(p1[s]),
                    2 => v.wrapping_add(p1[s]).wrapping_add(p2[s]),
                    3 => v ^ p1[s],
                    5 => unzig16(v).wrapping_add(p1[s]),
                    6 => unzig16(v).wrapping_add(p1[s]).wrapping_add(p2[s]),
                    _ => v,
                };
                p2[s] = w.wrapping_sub(p1[s]);
                p1[s] = w;
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        4 => {
            let (mut p1, mut p2) = ([0u32; 8], [0u32; 8]);
            for (i, c) in dst.chunks_exact_mut(4).enumerate() {
                let s = i & mask;
                let v = u32::from_le_bytes([
                    planes[i],
                    planes[count + i],
                    planes[2 * count + i],
                    planes[3 * count + i],
                ]);
                let w = match mode {
                    1 => { let w = v.wrapping_add(p1[s]); p1[s] = w; w }
                    2 => { let d1 = v.wrapping_add(p2[s]); let w = d1.wrapping_add(p1[s]); p2[s] = d1; p1[s] = w; w }
                    3 => { let w = v ^ p1[s]; p1[s] = w; w }
                    4 => { let r = v ^ p1[s]; p1[s] = r; r.rotate_right(1) }
                    5 => { let w = unzig32(v).wrapping_add(p1[s]); p1[s] = w; w }
                    6 => { let d1 = unzig32(v).wrapping_add(p2[s]); let w = d1.wrapping_add(p1[s]); p2[s] = d1; p1[s] = w; w }
                    7 => { let d1 = unzig32(v).wrapping_add(p2[s]); let o = d1.wrapping_add(p1[s]); p2[s] = d1; p1[s] = o; unord32(o) }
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
                    planes[i],
                    planes[count + i],
                    planes[2 * count + i],
                    planes[3 * count + i],
                    planes[4 * count + i],
                    planes[5 * count + i],
                    planes[6 * count + i],
                    planes[7 * count + i],
                ]);
                let w = match mode {
                    1 => { let w = v.wrapping_add(p1[s]); p1[s] = w; w }
                    2 => { let d1 = v.wrapping_add(p2[s]); let w = d1.wrapping_add(p1[s]); p2[s] = d1; p1[s] = w; w }
                    3 => { let w = v ^ p1[s]; p1[s] = w; w }
                    4 => { let r = v ^ p1[s]; p1[s] = r; r.rotate_right(1) }
                    5 => { let w = unzig64(v).wrapping_add(p1[s]); p1[s] = w; w }
                    6 => { let d1 = unzig64(v).wrapping_add(p2[s]); let w = d1.wrapping_add(p1[s]); p2[s] = d1; p1[s] = w; w }
                    7 => { let d1 = unzig64(v).wrapping_add(p2[s]); let o = d1.wrapping_add(p1[s]); p2[s] = d1; p1[s] = o; unord64(o) }
                    _ => v,
                };
                c.copy_from_slice(&w.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
}

// ---------- Internal helpers: TableV2 skip/decode, expressions, group_by ----------

fn parse_header_names(header: &[u8], sep: u8) -> Vec<String> {
    let no_lf = header.strip_suffix(b"\n").unwrap_or(header);
    let trimmed = no_lf.strip_suffix(b"\r").unwrap_or(no_lf);
    trimmed
        .split(|&b| b == sep)
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

fn skip_table_column(
    data: &[u8],
    pos: &mut usize,
    rows: usize,
    allow_nested: bool,
) -> Result<(u8, Option<usize>), String> {
    let kind = *data.get(*pos).ok_or_else(|| "truncated col tag".to_string())?;
    *pos += 1;
    let skip_b = |data: &[u8], pos: &mut usize, n: usize| -> Result<(), String> {
        *pos = pos
            .checked_add(n)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated col bytes".to_string())?;
        Ok(())
    };
    match kind {
        COL_CONST => {
            let l = usize::try_from(read_varint(data, pos)?).map_err(|_| "const overflow".to_string())?;
            skip_b(data, pos, l)?;
            Ok((kind, None))
        }
        COL_COPY => {
            let src = *data.get(*pos).ok_or_else(|| "copy src".to_string())? as usize;
            *pos += 1;
            Ok((kind, Some(src)))
        }
        COL_PREFIX => {
            let src = *data.get(*pos).ok_or_else(|| "prefix src".to_string())? as usize;
            skip_b(data, pos, 2)?;
            let _ = read_varint(data, pos)?;
            Ok((kind, Some(src)))
        }
        COL_EQ_MASK => {
            if !allow_nested {
                return Err("nested eq_mask".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "eq src".to_string())? as usize;
            *pos += 1;
            let mask = col_entropy::read_block(data, pos, rows)?;
            let diffs = mask.iter().filter(|&&b| b != 0).count();
            let _ = skip_table_column(data, pos, diffs, false)?;
            Ok((kind, Some(src)))
        }
        COL_TYPED => {
            skip_b(data, pos, 3)?;
            skip_i64_series(data, pos, rows)?;
            Ok((kind, None))
        }
        COL_NULLABLE_TYPED => {
            let slen = usize::try_from(read_varint(data, pos)?).map_err(|_| "sentinel overflow".to_string())?;
            skip_b(data, pos, slen)?;
            skip_block(data, pos)?;
            skip_b(data, pos, 3)?;
            skip_i64_series(data, pos, rows)?;
            Ok((kind, None))
        }
        COL_DICT => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict overflow".to_string())?;
            skip_b(data, pos, plen)?;
            let id_mode = *data.get(*pos).ok_or_else(|| "id mode".to_string())?;
            *pos += 1;
            match id_mode {
                0 => skip_block(data, pos)?,
                1 => skip_i64_series(data, pos, rows)?,
                _ => return Err("unknown dict id mode".to_string()),
            }
            Ok((kind, None))
        }
        COL_DICT_RLE => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict overflow".to_string())?;
            skip_b(data, pos, plen)?;
            let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle overflow".to_string())?;
            skip_i64_series(data, pos, nruns)?;
            skip_i64_series(data, pos, nruns)?;
            Ok((kind, None))
        }
        COL_DICT_RLE_SPLIT => {
            if !allow_nested {
                return Err("nested split dict".to_string());
            }
            let count = usize::try_from(read_varint(data, pos)?).map_err(|_| "split dict overflow".to_string())?;
            let nparts = *data.get(*pos).ok_or_else(|| "nparts".to_string())? as usize;
            *pos += 1;
            for _ in 0..nparts {
                let _ = skip_table_column(data, pos, count, false)?;
            }
            let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle overflow".to_string())?;
            skip_i64_series(data, pos, nruns)?;
            skip_i64_series(data, pos, nruns)?;
            Ok((kind, None))
        }
        COL_SPLIT => {
            if !allow_nested {
                return Err("nested split".to_string());
            }
            let nparts = *data.get(*pos).ok_or_else(|| "nparts".to_string())? as usize;
            *pos += 1;
            for _ in 0..nparts {
                let _ = skip_table_column(data, pos, rows, false)?;
            }
            Ok((kind, None))
        }
        COL_MAP => {
            if !allow_nested {
                return Err("nested map".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "map src".to_string())? as usize;
            *pos += 1;
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "map overflow".to_string())?;
            skip_b(data, pos, plen)?;
            let exc_mask = col_entropy::read_block(data, pos, rows)?;
            let n_exc = exc_mask.iter().filter(|&&b| b == 1).count();
            if n_exc > 0 {
                let _ = skip_table_column(data, pos, n_exc, false)?;
            }
            Ok((kind, Some(src)))
        }
        COL_RAW => {
            let _ = read_varint(data, pos)?;
            let plen = usize::try_from(read_varint(data, pos)?).map_err(|_| "raw overflow".to_string())?;
            skip_b(data, pos, plen)?;
            Ok((kind, None))
        }
        _ => Err(format!("unknown table_v2 col tag {kind}")),
    }
}

fn decode_table_column(
    data: &[u8],
    pos: &mut usize,
    rows: usize,
    col_count: usize,
    expected_len: usize,
    allow_nested: bool,
) -> Result<ColData, String> {
    let kind = *data.get(*pos).ok_or_else(|| "truncated col tag".to_string())?;
    *pos += 1;
    match kind {
        COL_CONST => {
            let l = usize::try_from(read_varint(data, pos)?).map_err(|_| "const overflow".to_string())?;
            let end = pos.checked_add(l).filter(|&e| e <= data.len()).ok_or_else(|| "const oob".to_string())?;
            let v = data[*pos..end].to_vec();
            *pos = end;
            Ok(ColData::Const(v))
        }
        COL_COPY => {
            let src = *data.get(*pos).ok_or_else(|| "copy src".to_string())? as usize;
            *pos += 1;
            if src >= col_count {
                return Err("copy src OOB".to_string());
            }
            Ok(ColData::Copy(src))
        }
        COL_PREFIX => {
            let src = *data.get(*pos).ok_or_else(|| "prefix src".to_string())? as usize;
            let pflags = *data.get(*pos + 1).ok_or_else(|| "prefix flags".to_string())?;
            *pos += 2;
            let len = usize::try_from(read_varint(data, pos)?).map_err(|_| "prefix len".to_string())?;
            Ok(ColData::Prefix {
                src,
                c_quoted: pflags & 1 != 0,
                s_quoted: pflags & 2 != 0,
                len,
            })
        }
        COL_EQ_MASK => {
            if !allow_nested {
                return Err("nested eq_mask".to_string());
            }
            let src = *data.get(*pos).ok_or_else(|| "eq src".to_string())? as usize;
            *pos += 1;
            let mask = col_entropy::read_block(data, pos, rows)?;
            let diffs = mask.iter().filter(|&&b| b != 0).count();
            let diff = decode_table_column(data, pos, diffs, col_count, expected_len, false)?;
            Ok(ColData::EqMask {
                src,
                mask,
                diff: Box::new(diff),
            })
        }
        COL_TYPED => {
            let (tag, low, high) = (data[*pos], data[*pos + 1], data[*pos + 2]);
            *pos += 3;
            if tag == KIND_NUMBER && low == 0 && high == 0 {
                if let Some(flags) = col_entropy::try_decode_i64_binary01(data, pos, rows)? {
                    return Ok(ColData::Binary01(flags));
                }
            }
            match decode_i64_series_compact(data, pos, rows)? {
                IntSeries::Arith { start, step } if low == 0 && high == 0 => {
                    Ok(ColData::TypedArith { tag, start, step })
                }
                IntSeries::Const(v) if low == 0 && high == 0 => {
                    Ok(ColData::TypedArith { tag, start: v, step: 0 })
                }
                IntSeries::Const(v) => Ok(ColData::Typed {
                    tag,
                    low,
                    high,
                    values: vec![v; rows],
                }),
                IntSeries::Arith { start, step } => {
                    let mut values = Vec::with_capacity(rows);
                    let mut cur = start;
                    for _ in 0..rows {
                        values.push(cur);
                        cur = cur.wrapping_add(step);
                    }
                    Ok(ColData::Typed { tag, low, high, values })
                }
                IntSeries::Values(values) => Ok(ColData::Typed { tag, low, high, values }),
            }
        }
        COL_NULLABLE_TYPED => {
            let slen = usize::try_from(read_varint(data, pos)?).map_err(|_| "sentinel".to_string())?;
            let sentinel = data[*pos..*pos + slen].to_vec();
            *pos += slen;
            let mask = col_entropy::read_block(data, pos, rows)?;
            let non_null = mask.iter().filter(|&&b| b == 1).count();
            let (tag, low, high) = (data[*pos], data[*pos + 1], data[*pos + 2]);
            *pos += 3;
            let values = decode_i64_series(data, pos, non_null)?;
            Ok(ColData::NullableTyped {
                sentinel,
                mask,
                tag,
                low,
                high,
                values,
            })
        }
        COL_DICT | COL_DICT_RLE => {
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict raw".to_string())?;
            let packed_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "dict packed".to_string())?;
            let dict_bytes = decode_blob(&data[*pos..*pos + packed_len], raw_len)?;
            *pos += packed_len;
            let mut dp = 0usize;
            let count = usize::try_from(read_varint(&dict_bytes, &mut dp)?).map_err(|_| "dict count".to_string())?;
            if count == 0 || count > MAX_DICT_ENTRIES {
                return Err("invalid dict count".to_string());
            }
            let mut offsets = Vec::with_capacity(count);
            for _ in 0..count {
                let l = usize::try_from(read_varint(&dict_bytes, &mut dp)?).map_err(|_| "dict entry".to_string())?;
                offsets.push((dp as u32, (dp + l) as u32));
                dp += l;
            }
            if kind == COL_DICT_RLE {
                let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle runs".to_string())?;
                let rv = decode_i64_series(data, pos, nruns)?;
                let rr = decode_i64_series(data, pos, nruns)?;
                let rvals = rv.into_iter().map(|v| v as u32).collect();
                let rruns = rr.into_iter().map(|r| r as usize + 1).collect();
                Ok(ColData::DictRle {
                    dict_bytes,
                    offsets,
                    rvals,
                    rruns,
                })
            } else {
                let id_mode = data[*pos];
                *pos += 1;
                let ids = match id_mode {
                    0 => col_entropy::read_block(data, pos, rows)?
                        .into_iter()
                        .map(|v| v as u32)
                        .collect(),
                    1 => decode_i64_series(data, pos, rows)?
                        .into_iter()
                        .map(|v| v as u32)
                        .collect(),
                    _ => return Err("unknown dict id mode".to_string()),
                };
                Ok(ColData::Dict {
                    dict_bytes,
                    offsets,
                    ids,
                })
            }
        }
        COL_DICT_RLE_SPLIT => {
            if !allow_nested {
                return Err("nested split dict".to_string());
            }
            let count = usize::try_from(read_varint(data, pos)?).map_err(|_| "split dict count".to_string())?;
            let nparts = data[*pos] as usize;
            *pos += 1;
            let mut parts = Vec::with_capacity(nparts);
            for _ in 0..nparts {
                parts.push(Some(decode_table_column(data, pos, count, 1, expected_len, false)?));
            }
            let mut dict_bytes = Vec::with_capacity(count * 8);
            let mut offsets = Vec::with_capacity(count);
            let all_idx: Vec<usize> = (0..count).collect();
            let part_rows: Vec<Vec<Vec<u8>>> = (0..nparts)
                .map(|pi| materialize_col_rows(&parts, pi, &all_idx, expected_len))
                .collect::<Result<_, _>>()?;
            for r in 0..count {
                let s = dict_bytes.len();
                for pr in &part_rows {
                    dict_bytes.extend_from_slice(&pr[r]);
                }
                offsets.push((s as u32, dict_bytes.len() as u32));
            }
            let nruns = usize::try_from(read_varint(data, pos)?).map_err(|_| "rle runs".to_string())?;
            let rv = decode_i64_series(data, pos, nruns)?;
            let rr = decode_i64_series(data, pos, nruns)?;
            Ok(ColData::DictRle {
                dict_bytes,
                offsets,
                rvals: rv.into_iter().map(|v| v as u32).collect(),
                rruns: rr.into_iter().map(|r| r as usize + 1).collect(),
            })
        }
        COL_SPLIT => {
            if !allow_nested {
                return Err("nested split".to_string());
            }
            let nparts = data[*pos] as usize;
            *pos += 1;
            let mut parts = Vec::with_capacity(nparts);
            for _ in 0..nparts {
                parts.push(decode_table_column(data, pos, rows, 1, expected_len, false)?);
            }
            Ok(ColData::Split { parts })
        }
        COL_MAP => {
            if !allow_nested {
                return Err("nested map".to_string());
            }
            let src = data[*pos] as usize;
            *pos += 1;
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "map raw".to_string())?;
            let packed_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "map packed".to_string())?;
            let map_bytes = decode_blob(&data[*pos..*pos + packed_len], raw_len)?;
            *pos += packed_len;
            let mut mp = 0usize;
            let count = usize::try_from(read_varint(&map_bytes, &mut mp)?).map_err(|_| "map count".to_string())?;
            let mut table = HashMap::with_capacity(count);
            for _ in 0..count {
                let kl = usize::try_from(read_varint(&map_bytes, &mut mp)?).map_err(|_| "mk".to_string())?;
                let k = map_bytes[mp..mp + kl].to_vec();
                mp += kl;
                let vl = usize::try_from(read_varint(&map_bytes, &mut mp)?).map_err(|_| "mv".to_string())?;
                let v = map_bytes[mp..mp + vl].to_vec();
                mp += vl;
                table.insert(k, v);
            }
            let exc_mask = col_entropy::read_block(data, pos, rows)?;
            let n_exc = exc_mask.iter().filter(|&&b| b == 1).count();
            let exc_col = if n_exc > 0 {
                Some(Box::new(decode_table_column(
                    data,
                    pos,
                    n_exc,
                    1,
                    expected_len,
                    false,
                )?))
            } else {
                None
            };
            Ok(ColData::Map {
                src,
                table,
                exc_mask,
                exc_col,
            })
        }
        COL_RAW => {
            let raw_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "raw len".to_string())?;
            let packed_len = usize::try_from(read_varint(data, pos)?).map_err(|_| "raw packed".to_string())?;
            let raw = decode_blob(&data[*pos..*pos + packed_len], raw_len)?;
            *pos += packed_len;
            let mut line_offs = Vec::with_capacity(rows);
            let mut s = 0usize;
            for (i, &b) in raw.iter().enumerate() {
                if b == b'\n' {
                    line_offs.push((s, i));
                    s = i + 1;
                }
            }
            Ok(ColData::Raw {
                data: raw,
                line_offs,
            })
        }
        _ => Err(format!("unknown table_v2 tag {kind}")),
    }
}

#[inline]
fn is_plain_number(tag: u8) -> bool {
    (tag & 0x3F) == KIND_NUMBER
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
    if high == 0 { v as f64 } else { (v as f64) / POW10_F64[high as usize] }
}

fn write_decimal_fast(out: &mut Vec<u8>, x: i64, low: u8, high: u8) {
    if x < 0 {
        out.push(b'-');
    }
    let mut n = x.unsigned_abs();
    let mut scale = high as usize;
    while scale > low as usize && n % 10 == 0 {
        scale -= 1;
        n /= 10;
    }
    let mut buf = [0u8; 22];
    let mut pos = buf.len();
    for _ in 0..scale {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if scale > 0 {
        pos -= 1;
        buf[pos] = b'.';
    }
    loop {
        if n >= 100 {
            pos -= 2;
            let p = DIGIT_PAIRS[(n % 100) as usize];
            buf[pos] = p[0];
            buf[pos + 1] = p[1];
            n /= 100;
        } else if n >= 10 {
            pos -= 2;
            let p = DIGIT_PAIRS[n as usize];
            buf[pos] = p[0];
            buf[pos + 1] = p[1];
            break;
        } else {
            pos -= 1;
            buf[pos] = b'0' + n as u8;
            break;
        }
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z - 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    (y + i64::from(m <= 2), m, d)
}

fn format_typed_cell(x: i64, tag: u8, low: u8, high: u8, out: &mut Vec<u8>) {
    let base = tag & 0x3F;
    let quoted = tag & KIND_QUOTED != 0;
    let real_cal = tag & KIND_REAL_CAL != 0;
    if quoted {
        out.push(b'"');
    }
    match base {
        KIND_NUMBER => write_decimal_fast(out, x, low, high),
        KIND_SECOND => {
            let h = DIGIT_PAIRS[(x / 3600) as usize];
            let m = DIGIT_PAIRS[((x / 60) % 60) as usize];
            let s = DIGIT_PAIRS[(x % 60) as usize];
            out.extend_from_slice(&[h[0], h[1], b':', m[0], m[1], b':', s[0], s[1]]);
        }
        KIND_DATE | KIND_MINUTE | KIND_ISO_T | KIND_ISO_SPACE => {
            let day = match base {
                KIND_DATE => x,
                KIND_MINUTE => x.div_euclid(1440),
                _ => x.div_euclid(86400),
            };
            let (y, m, d) = if real_cal {
                civil_from_days(day)
            } else {
                (day / 372, (day / 31) % 12 + 1, day % 31 + 1)
            };
            let y = y as usize;
            let [a, b] = DIGIT_PAIRS[(y / 100) % 100];
            let [c, dd] = DIGIT_PAIRS[y % 100];
            let [e, f] = DIGIT_PAIRS[m as usize];
            let [g, h] = DIGIT_PAIRS[d as usize];
            out.extend_from_slice(&[a, b, c, dd, b'-', e, f, b'-', g, h]);
            if base == KIND_MINUTE {
                let rem = x.rem_euclid(1440);
                let hh = DIGIT_PAIRS[(rem / 60) as usize];
                let mm = DIGIT_PAIRS[(rem % 60) as usize];
                out.extend_from_slice(&[b' ', hh[0], hh[1], b':', mm[0], mm[1]]);
            } else if matches!(base, KIND_ISO_T | KIND_ISO_SPACE) {
                let rem = x.rem_euclid(86400);
                let sep = if base == KIND_ISO_T { b'T' } else { b' ' };
                let hh = DIGIT_PAIRS[(rem / 3600) as usize];
                let mm = DIGIT_PAIRS[((rem / 60) % 60) as usize];
                let ss = DIGIT_PAIRS[(rem % 60) as usize];
                out.extend_from_slice(&[sep, hh[0], hh[1], b':', mm[0], mm[1], b':', ss[0], ss[1]]);
            }
        }
        _ => {}
    }
    if quoted {
        out.push(b'"');
    }
}

fn materialize_col_rows(
    cols: &[Option<ColData>],
    ci: usize,
    row_indices: &[usize],
    expected_len: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let col = cols[ci].as_ref().ok_or_else(|| format!("col {ci} not loaded"))?;
    let mut out = Vec::with_capacity(row_indices.len());
    match col {
        ColData::Const(b) => {
            for _ in row_indices {
                out.push(b.clone());
            }
        }
        ColData::Copy(src) => return materialize_col_rows(cols, *src, row_indices, expected_len),
        ColData::Prefix { src, c_quoted, s_quoted, len } => {
            let src_vals = materialize_col_rows(cols, *src, row_indices, expected_len)?;
            for sv in src_vals {
                let is = usize::from(*s_quoted);
                let ie = sv.len().saturating_sub(usize::from(*s_quoted));
                let slice = &sv[is.min(ie)..(is + *len).min(ie)];
                let mut cell = Vec::with_capacity(slice.len() + 2);
                if *c_quoted { cell.push(b'"'); }
                cell.extend_from_slice(slice);
                if *c_quoted { cell.push(b'"'); }
                out.push(cell);
            }
        }
        ColData::Binary01(flags) => {
            for &r in row_indices {
                out.push(vec![flags[r]]);
            }
        }
        ColData::Typed { tag, low, high, values } => {
            let mut buf = Vec::with_capacity(32);
            for &r in row_indices {
                buf.clear();
                format_typed_cell(values[r], *tag, *low, *high, &mut buf);
                out.push(buf.clone());
            }
        }
        ColData::TypedArith { tag, start, step } => {
            let mut buf = Vec::with_capacity(32);
            for &r in row_indices {
                buf.clear();
                let x = start.wrapping_add((r as i64).wrapping_mul(*step));
                format_typed_cell(x, *tag, 0, 0, &mut buf);
                out.push(buf.clone());
            }
        }
        ColData::NullableTyped { sentinel, mask, tag, low, high, values } => {
            // Build non-null prefix positions once.
            let mut prefix = Vec::with_capacity(mask.len());
            let mut acc = 0usize;
            for &m in mask {
                prefix.push(acc);
                if m != 0 { acc += 1; }
            }
            let mut buf = Vec::with_capacity(32);
            for &r in row_indices {
                if mask[r] == 0 {
                    out.push(sentinel.clone());
                } else {
                    buf.clear();
                    format_typed_cell(values[prefix[r]], *tag, *low, *high, &mut buf);
                    out.push(buf.clone());
                }
            }
        }
        ColData::Dict { dict_bytes, offsets, ids } => {
            for &r in row_indices {
                let (a, b) = offsets[ids[r] as usize];
                out.push(dict_bytes[a as usize..b as usize].to_vec());
            }
        }
        ColData::DictRle { .. } => {
            let ids = col.expand_dict_ids().unwrap();
            for &r in row_indices {
                out.push(col.dict_slice(ids[r] as usize).unwrap().to_vec());
            }
        }
        ColData::Raw { data, line_offs } => {
            for &r in row_indices {
                let (a, b) = line_offs[r];
                out.push(data[a..b].to_vec());
            }
        }
        ColData::Split { parts } => {
            let part_opts: Vec<Option<ColData>> = parts.iter().cloned().map(Some).collect();
            let mats: Vec<Vec<Vec<u8>>> = (0..parts.len())
                .map(|pi| materialize_col_rows(&part_opts, pi, row_indices, expected_len))
                .collect::<Result<_, _>>()?;
            for i in 0..row_indices.len() {
                let mut cell = Vec::new();
                for m in &mats {
                    cell.extend_from_slice(&m[i]);
                }
                out.push(cell);
            }
        }
        ColData::EqMask { src, mask, diff } => {
            let src_vals = materialize_col_rows(cols, *src, row_indices, expected_len)?;
            let mut prefix = Vec::with_capacity(mask.len());
            let mut acc = 0usize;
            for &m in mask {
                prefix.push(acc);
                if m != 0 { acc += 1; }
            }
            let diff_opt = [Some((**diff).clone())];
            for (i, &r) in row_indices.iter().enumerate() {
                if mask[r] == 0 {
                    out.push(src_vals[i].clone());
                } else {
                    let v = materialize_col_rows(&diff_opt, 0, &[prefix[r]], expected_len)?;
                    out.push(v.into_iter().next().unwrap());
                }
            }
        }
        ColData::Map { src, table, exc_mask, exc_col } => {
            let src_vals = materialize_col_rows(cols, *src, row_indices, expected_len)?;
            let mut prefix = Vec::with_capacity(exc_mask.len());
            let mut acc = 0usize;
            for &m in exc_mask {
                prefix.push(acc);
                if m != 0 { acc += 1; }
            }
            let exc_opt = exc_col.as_ref().map(|e| (**e).clone());
            for (i, &r) in row_indices.iter().enumerate() {
                if exc_mask[r] == 0 {
                    let v = table.get(&src_vals[i]).ok_or_else(|| "missing map key".to_string())?;
                    out.push(v.clone());
                } else {
                    let eo = [exc_opt.clone()];
                    let v = materialize_col_rows(&eo, 0, &[prefix[r]], expected_len)?;
                    out.push(v.into_iter().next().unwrap());
                }
            }
        }
    }
    Ok(out)
}

fn eval_bytes_leaf(cell: &[u8], expr: &Expr) -> bool {
    match expr {
        Expr::All => true,
        Expr::EqBytes { value, .. } => cell == value.as_slice(),
        Expr::NeBytes { value, .. } => cell != value.as_slice(),
        Expr::PrefixBytes { prefix, .. } => cell.starts_with(prefix),
        Expr::ContainsBytes { needle, .. } => {
            needle.is_empty() || cell.windows(needle.len()).any(|w| w == needle.as_slice())
        }
        Expr::EqI64 { value, .. } => parse_i64_ascii(cell) == Some(*value),
        Expr::NeI64 { value, .. } => parse_i64_ascii(cell) != Some(*value),
        Expr::GtI64 { value, .. } => parse_i64_ascii(cell).is_some_and(|x| x > *value),
        Expr::GeI64 { value, .. } => parse_i64_ascii(cell).is_some_and(|x| x >= *value),
        Expr::LtI64 { value, .. } => parse_i64_ascii(cell).is_some_and(|x| x < *value),
        Expr::LeI64 { value, .. } => parse_i64_ascii(cell).is_some_and(|x| x <= *value),
        Expr::BetweenI64 { lo, hi, .. } => parse_i64_ascii(cell).is_some_and(|x| x >= *lo && x <= *hi),
        Expr::GeF64 { value, .. } => parse_f64_ascii(cell).is_some_and(|x| x >= *value),
        Expr::LeF64 { value, .. } => parse_f64_ascii(cell).is_some_and(|x| x <= *value),
        Expr::BetweenF64 { lo, hi, .. } => parse_f64_ascii(cell).is_some_and(|x| x >= *lo && x <= *hi),
        _ => unreachable!(),
    }
}

fn leaf_col(expr: &Expr) -> Option<usize> {
    match expr {
        Expr::EqBytes { col, .. }
        | Expr::NeBytes { col, .. }
        | Expr::PrefixBytes { col, .. }
        | Expr::ContainsBytes { col, .. }
        | Expr::EqI64 { col, .. }
        | Expr::NeI64 { col, .. }
        | Expr::GtI64 { col, .. }
        | Expr::GeI64 { col, .. }
        | Expr::LtI64 { col, .. }
        | Expr::LeI64 { col, .. }
        | Expr::BetweenI64 { col, .. }
        | Expr::GeF64 { col, .. }
        | Expr::LeF64 { col, .. }
        | Expr::BetweenF64 { col, .. } => Some(*col),
        _ => None,
    }
}

fn count_arith_eq(start: i64, step: i64, rows: usize, target: i64) -> usize {
    if rows == 0 {
        return 0;
    }
    if step == 0 {
        return if start == target { rows } else { 0 };
    }
    let diff = (target as i128) - (start as i128);
    let st = step as i128;
    if diff % st != 0 {
        return 0;
    }
    let idx = diff / st;
    if idx >= 0 && idx < rows as i128 { 1 } else { 0 }
}

fn count_arith_range(start: i64, step: i64, rows: usize, lo: i64, hi: i64) -> usize {
    if rows == 0 || lo > hi {
        return 0;
    }
    if step == 0 {
        return if start >= lo && start <= hi { rows } else { 0 };
    }
    let (s, d) = if step > 0 {
        (start as i128, step as i128)
    } else {
        (start as i128 + (rows as i128 - 1) * (step as i128), -(step as i128))
    };
    let last = s + (rows as i128 - 1) * d;
    let lo128 = (lo as i128).max(s);
    let hi128 = (hi as i128).min(last);
    if lo128 > hi128 {
        return 0;
    }
    let first_k = (lo128 - s + d - 1).div_euclid(d);
    let last_k = (hi128 - s).div_euclid(d);
    if first_k > last_k {
        0
    } else {
        (last_k - first_k + 1) as usize
    }
}

fn try_o1_count(cols: &[Option<ColData>], rows: usize, expr: &Expr) -> Option<usize> {
    let ci = leaf_col(expr)?;
    let col = cols[ci].as_ref()?;
    match col {
        ColData::Const(b) => Some(if eval_bytes_leaf(b, expr) { rows } else { 0 }),
        ColData::TypedArith { tag, start, step } if is_plain_number(*tag) => match *expr {
            Expr::EqI64 { value, .. } => Some(count_arith_eq(*start, *step, rows, value)),
            Expr::NeI64 { value, .. } => Some(rows - count_arith_eq(*start, *step, rows, value)),
            Expr::GeI64 { value, .. } => Some(count_arith_range(*start, *step, rows, value, i64::MAX)),
            Expr::GtI64 { value, .. } => {
                if value == i64::MAX { Some(0) } else { Some(count_arith_range(*start, *step, rows, value + 1, i64::MAX)) }
            }
            Expr::LeI64 { value, .. } => Some(count_arith_range(*start, *step, rows, i64::MIN, value)),
            Expr::LtI64 { value, .. } => {
                if value == i64::MIN { Some(0) } else { Some(count_arith_range(*start, *step, rows, i64::MIN, value - 1)) }
            }
            Expr::BetweenI64 { lo, hi, .. } => Some(count_arith_range(*start, *step, rows, lo, hi)),
            _ => None,
        },
        ColData::DictRle { dict_bytes, offsets, rvals, rruns } => {
            let hit: Vec<bool> = offsets
                .iter()
                .map(|&(a, b)| eval_bytes_leaf(&dict_bytes[a as usize..b as usize], expr))
                .collect();
            let mut sum = 0usize;
            for (&v, &run) in rvals.iter().zip(rruns.iter()) {
                if hit[v as usize] {
                    sum += run;
                }
            }
            Some(sum)
        }
        _ => None,
    }
}

fn eval_expr_mask(
    cols: &[Option<ColData>],
    rows: usize,
    expr: &Expr,
    stats: &mut ComputeStats,
) -> Result<Option<Vec<bool>>, String> {
    match expr {
        Expr::All => Ok(None),
        Expr::Not(inner) => match eval_expr_mask(cols, rows, inner, stats)? {
            None => Ok(Some(vec![false; rows])),
            Some(m) => Ok(Some(m.into_iter().map(|b| !b).collect())),
        },
        Expr::And(a, b) => {
            let ma = eval_expr_mask(cols, rows, a, stats)?;
            let mb = eval_expr_mask(cols, rows, b, stats)?;
            Ok(match (ma, mb) {
                (None, x) | (x, None) => x,
                (Some(mut va), Some(vb)) => {
                    for (x, y) in va.iter_mut().zip(vb.iter()) {
                        *x = *x && *y;
                    }
                    Some(va)
                }
            })
        }
        Expr::Or(a, b) => {
            let ma = eval_expr_mask(cols, rows, a, stats)?;
            let mb = eval_expr_mask(cols, rows, b, stats)?;
            Ok(match (ma, mb) {
                (None, _) | (_, None) => None,
                (Some(mut va), Some(vb)) => {
                    for (x, y) in va.iter_mut().zip(vb.iter()) {
                        *x = *x || *y;
                    }
                    Some(va)
                }
            })
        }
        leaf => {
            let ci = leaf_col(leaf).unwrap();
            let col = cols[ci].as_ref().ok_or_else(|| format!("col {ci} not loaded"))?;
            stats.rows_scanned = rows;
            match col {
                ColData::Const(b) => {
                    stats.o1_shortcuts_used += 1;
                    Ok(Some(vec![eval_bytes_leaf(b, leaf); rows]))
                }
                ColData::Dict { dict_bytes, offsets, ids } => {
                    let hit: Vec<bool> = offsets
                        .iter()
                        .map(|&(a, b)| eval_bytes_leaf(&dict_bytes[a as usize..b as usize], leaf))
                        .collect();
                    Ok(Some(ids.iter().map(|&id| hit[id as usize]).collect()))
                }
                ColData::DictRle { dict_bytes, offsets, rvals, rruns } => {
                    let hit: Vec<bool> = offsets
                        .iter()
                        .map(|&(a, b)| eval_bytes_leaf(&dict_bytes[a as usize..b as usize], leaf))
                        .collect();
                    let mut mask = Vec::with_capacity(rows);
                    for (&v, &run) in rvals.iter().zip(rruns.iter()) {
                        mask.resize(mask.len() + run, hit[v as usize]);
                    }
                    Ok(Some(mask))
                }
                ColData::Binary01(flags) => {
                    let h0 = eval_bytes_leaf(b"0", leaf);
                    let h1 = eval_bytes_leaf(b"1", leaf);
                    Ok(Some(flags.iter().map(|&f| if f == b'1' { h1 } else { h0 }).collect()))
                }
                ColData::Typed { tag, low, high, values } if is_plain_number(*tag) => {
                    let mut mask = Vec::with_capacity(rows);
                    let scale = POW10_I64[*high as usize];
                    for &v in values {
                        let ok = match *leaf {
                            Expr::EqI64 { value, .. } => (*low == *high && (*high == 0 || v % scale == 0)) && (if *high == 0 { v } else { v / scale }) == value,
                            Expr::NeI64 { value, .. } => (*low == *high && (*high > 0 && v % scale != 0)) || (if *high == 0 { v } else { v / scale }) != value,
                            Expr::GtI64 { value, .. } => (v as i128) > (value as i128) * (scale as i128),
                            Expr::GeI64 { value, .. } => (v as i128) >= (value as i128) * (scale as i128),
                            Expr::LtI64 { value, .. } => (v as i128) < (value as i128) * (scale as i128),
                            Expr::LeI64 { value, .. } => (v as i128) <= (value as i128) * (scale as i128),
                            Expr::BetweenI64 { lo, hi, .. } => {
                                let vi = v as i128;
                                vi >= (lo as i128) * (scale as i128) && vi <= (hi as i128) * (scale as i128)
                            }
                            Expr::GeF64 { value, .. } => scaled_to_f64(v, *high) >= value,
                            Expr::LeF64 { value, .. } => scaled_to_f64(v, *high) <= value,
                            Expr::BetweenF64 { lo, hi, .. } => {
                                let fv = scaled_to_f64(v, *high);
                                fv >= lo && fv <= hi
                            }
                            _ => {
                                let mut buf = Vec::with_capacity(24);
                                format_typed_cell(v, *tag, *low, *high, &mut buf);
                                eval_bytes_leaf(&buf, leaf)
                            }
                        };
                        mask.push(ok);
                    }
                    Ok(Some(mask))
                }
                ColData::TypedArith { tag, start, step } if is_plain_number(*tag) => {
                    let mut mask = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let v = start.wrapping_add((r as i64).wrapping_mul(*step));
                        let ok = match *leaf {
                            Expr::EqI64 { value, .. } => v == value,
                            Expr::NeI64 { value, .. } => v != value,
                            Expr::GtI64 { value, .. } => v > value,
                            Expr::GeI64 { value, .. } => v >= value,
                            Expr::LtI64 { value, .. } => v < value,
                            Expr::LeI64 { value, .. } => v <= value,
                            Expr::BetweenI64 { lo, hi, .. } => v >= lo && v <= hi,
                            Expr::GeF64 { value, .. } => (v as f64) >= value,
                            Expr::LeF64 { value, .. } => (v as f64) <= value,
                            Expr::BetweenF64 { lo, hi, .. } => {
                                let fv = v as f64;
                                fv >= lo && fv <= hi
                            }
                            _ => eval_bytes_leaf(v.to_string().as_bytes(), leaf),
                        };
                        mask.push(ok);
                    }
                    Ok(Some(mask))
                }
                _ => {
                    let all_idx: Vec<usize> = (0..rows).collect();
                    let cells = materialize_col_rows(cols, ci, &all_idx, rows * 64 + 4096)?;
                    Ok(Some(cells.iter().map(|c| eval_bytes_leaf(c, leaf)).collect()))
                }
            }
        }
    }
}

enum NumAccessor {
    Const(Option<i64>, Option<f64>),
    Typed { high: u8, values: Vec<i64> },
    TypedArith { start: i64, step: i64 },
    Bytes(Vec<Vec<u8>>),
}

impl NumAccessor {
    fn from_col(cols: &[Option<ColData>], ci: usize, rows: usize, expected_len: usize) -> Result<Self, String> {
        let col = cols[ci].as_ref().ok_or_else(|| format!("col {ci} not loaded"))?;
        Ok(match col {
            ColData::Const(b) => Self::Const(parse_i64_ascii(b), parse_f64_ascii(b)),
            ColData::Typed { tag, high, values, .. } if is_plain_number(*tag) => {
                Self::Typed { high: *high, values: values.clone() }
            }
            ColData::TypedArith { tag, start, step } if is_plain_number(*tag) => {
                Self::TypedArith { start: *start, step: *step }
            }
            _ => {
                let all_idx: Vec<usize> = (0..rows).collect();
                Self::Bytes(materialize_col_rows(cols, ci, &all_idx, expected_len)?)
            }
        })
    }

    #[inline]
    fn get_i64(&self, r: usize) -> Option<i64> {
        match self {
            Self::Const(i, _) => *i,
            Self::Typed { high, values } => {
                let v = values[r];
                if *high == 0 {
                    Some(v)
                } else {
                    let scale = POW10_I64[*high as usize];
                    (v % scale == 0).then_some(v / scale)
                }
            }
            Self::TypedArith { start, step } => Some(start.wrapping_add((r as i64).wrapping_mul(*step))),
            Self::Bytes(bs) => parse_i64_ascii(&bs[r]),
        }
    }

    #[inline]
    fn get_f64(&self, r: usize) -> Option<f64> {
        match self {
            Self::Const(_, f) => *f,
            Self::Typed { high, values } => Some(scaled_to_f64(values[r], *high)),
            Self::TypedArith { start, step } => Some(start.wrapping_add((r as i64).wrapping_mul(*step)) as f64),
            Self::Bytes(bs) => parse_f64_ascii(&bs[r]),
        }
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
enum CompactKey {
    Id(u32),
    I64(i64),
    Bytes(Vec<u8>),
}

enum KeyAccessor {
    Dict { dict_bytes: Vec<u8>, offsets: Vec<(u32, u32)>, ids: Vec<u32> },
    Typed { tag: u8, low: u8, high: u8, values: Vec<i64> },
    TypedArith { start: i64, step: i64 },
    Const(Vec<u8>),
    Bytes(Vec<Vec<u8>>),
}

impl KeyAccessor {
    fn from_col(cols: &[Option<ColData>], ci: usize, rows: usize, expected_len: usize) -> Result<Self, String> {
        let col = cols[ci].as_ref().ok_or_else(|| format!("col {ci} not loaded"))?;
        Ok(match col {
            ColData::Dict { dict_bytes, offsets, ids } => Self::Dict {
                dict_bytes: dict_bytes.clone(),
                offsets: offsets.clone(),
                ids: ids.clone(),
            },
            ColData::DictRle { dict_bytes, offsets, .. } => Self::Dict {
                dict_bytes: dict_bytes.clone(),
                offsets: offsets.clone(),
                ids: col.expand_dict_ids().unwrap(),
            },
            ColData::Typed { tag, low, high, values } => Self::Typed {
                tag: *tag,
                low: *low,
                high: *high,
                values: values.clone(),
            },
            ColData::TypedArith { tag, start, step } if is_plain_number(*tag) => {
                Self::TypedArith { start: *start, step: *step }
            }
            ColData::Const(b) => Self::Const(b.clone()),
            _ => {
                let all_idx: Vec<usize> = (0..rows).collect();
                Self::Bytes(materialize_col_rows(cols, ci, &all_idx, expected_len)?)
            }
        })
    }

    fn key_at(&self, r: usize) -> CompactKey {
        match self {
            Self::Dict { ids, .. } => CompactKey::Id(ids[r]),
            Self::Typed { values, .. } => CompactKey::I64(values[r]),
            Self::TypedArith { start, step } => CompactKey::I64(start.wrapping_add((r as i64).wrapping_mul(*step))),
            Self::Const(_) => CompactKey::Id(0),
            Self::Bytes(bs) => CompactKey::Bytes(bs[r].clone()),
        }
    }

    fn decode_key(&self, k: &CompactKey) -> Vec<u8> {
        match (self, k) {
            (Self::Dict { dict_bytes, offsets, .. }, CompactKey::Id(id)) => {
                let (a, b) = offsets[*id as usize];
                dict_bytes[a as usize..b as usize].to_vec()
            }
            (Self::Typed { tag, low, high, .. }, CompactKey::I64(v)) => {
                let mut buf = Vec::with_capacity(24);
                format_typed_cell(*v, *tag, *low, *high, &mut buf);
                buf
            }
            (Self::TypedArith { .. }, CompactKey::I64(v)) => v.to_string().into_bytes(),
            (Self::Const(b), _) => b.clone(),
            (_, CompactKey::Bytes(b)) => b.clone(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct GroupAcc {
    count: usize,
    sum_i: i128,
    min_i: Option<i128>,
    max_i: Option<i128>,
    wf: Welford,
}

#[inline]
fn update_acc_at(acc: &mut GroupAcc, spec: &AggSpec, src: Option<&NumAccessor>, r: usize) {
    match spec {
        AggSpec::Count => acc.count += 1,
        AggSpec::SumI64(_) | AggSpec::MinI64(_) | AggSpec::MaxI64(_) => {
            if let Some(iv) = src.unwrap().get_i64(r) {
                let v = iv as i128;
                acc.count += 1;
                acc.sum_i += v;
                acc.min_i = Some(acc.min_i.map_or(v, |m| m.min(v)));
                acc.max_i = Some(acc.max_i.map_or(v, |m| m.max(v)));
            }
        }
        AggSpec::SumF64(_)
        | AggSpec::MeanF64(_)
        | AggSpec::MinF64(_)
        | AggSpec::MaxF64(_)
        | AggSpec::VariancePopF64(_)
        | AggSpec::StdDevPopF64(_) => {
            if let Some(fv) = src.unwrap().get_f64(r) {
                acc.wf.push(fv);
            }
        }
    }
}

fn update_accs(accs: &mut [GroupAcc], aggs: &[AggSpec], sources: &[Option<NumAccessor>], r: usize) {
    for ((acc, spec), src) in accs.iter_mut().zip(aggs.iter()).zip(sources.iter()) {
        update_acc_at(acc, spec, src.as_ref(), r);
    }
}

fn finalize_accs(accs: &[GroupAcc], aggs: &[AggSpec]) -> Vec<AggValue> {
    accs.iter()
        .zip(aggs.iter())
        .map(|(acc, spec)| match spec {
            AggSpec::Count => AggValue::Count(acc.count),
            AggSpec::SumI64(_) => AggValue::I64((acc.count > 0).then_some(acc.sum_i)),
            AggSpec::MinI64(_) => AggValue::I64(acc.min_i),
            AggSpec::MaxI64(_) => AggValue::I64(acc.max_i),
            AggSpec::SumF64(_) => AggValue::F64((acc.wf.n > 0).then_some(acc.wf.sum)),
            AggSpec::MeanF64(_) => AggValue::F64((acc.wf.n > 0).then_some(acc.wf.mean)),
            AggSpec::MinF64(_) => AggValue::F64(acc.wf.min),
            AggSpec::MaxF64(_) => AggValue::F64(acc.wf.max),
            AggSpec::VariancePopF64(_) => AggValue::F64(acc.wf.variance_pop()),
            AggSpec::StdDevPopF64(_) => AggValue::F64(acc.wf.variance_pop().map(|v| v.sqrt())),
        })
        .collect()
}

fn compute_quantiles(vals: &mut [f64], qs: &[f64]) -> Vec<f64> {
    if qs.is_empty() || vals.is_empty() {
        return Vec::new();
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    qs.iter()
        .map(|&q| {
            let qc = q.clamp(0.0, 1.0);
            let pos = qc * ((n - 1) as f64);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - (lo as f64);
            vals[lo] * (1.0 - frac) + vals[hi] * frac
        })
        .collect()
}
