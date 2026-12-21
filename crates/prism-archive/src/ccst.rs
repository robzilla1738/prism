#![forbid(unsafe_code)]

//! Blind fixed-stride Causal Column-Sort Transform (`C09` / `C09+Δ1`).
//!
//! Note: core zero-permutation-bit progressive column-by-column stable sorting
//! matches prior art (`RadixZip` VLDB 2007 / `US 8,010,510 B1` / `PBWT` 2014).
//! This implementation adds blind stride/offset discovery, greedy conditional-
//! entropy column scheduling `σ`, sparse non-adjacent parents (`0..=2`), and
//! optional within-tie-group `Δ1` residual coding (strictly MDL-gated).

use prism_isa::IsaError;

const CANDIDATE_STRIDES: [usize; 10] = [2, 3, 4, 5, 6, 8, 9, 10, 12, 16];
const MAX_SAMPLE_ROWS: usize = 32_768;
const MAX_CCST_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug)]
struct CcstPlan {
    stride: usize,
    lead: usize,
    order: Vec<u8>,
    parents: Vec<Vec<u8>>,
    gain_bits_per_row: f64,
}

fn entropy_o0(counts: &[u32; 256], n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let mut h = 0.0;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / nf;
            h -= p * p.log2();
        }
    }
    h
}

fn col_o0_entropy(cols: &[Vec<u8>], c: usize) -> f64 {
    let mut counts = [0u32; 256];
    for &b in &cols[c] {
        counts[b as usize] += 1;
    }
    entropy_o0(&counts, cols[c].len())
}

/// Conditional entropy `H(cols[target] | cols[parent])` on sampled rows.
fn cond_entropy_1(cols: &[Vec<u8>], target: usize, parent: usize) -> f64 {
    let n = cols[target].len();
    if n == 0 {
        return 0.0;
    }
    // Count joint pairs using a compact flat table (256 * 256 = 65536 u16s -> 128 KiB).
    let mut joint = vec![0u32; 256 * 256];
    let mut p_tot = [0u32; 256];
    let tp = &cols[target];
    let pp = &cols[parent];
    for i in 0..n {
        let pv = pp[i] as usize;
        p_tot[pv] += 1;
        joint[(pv << 8) | (tp[i] as usize)] += 1;
    }
    let nf = n as f64;
    let mut h = 0.0;
    for p in 0..256 {
        let pt = p_tot[p];
        if pt == 0 {
            continue;
        }
        let ptf = pt as f64;
        let row = &joint[p * 256..(p + 1) * 256];
        let mut rh = 0.0;
        for &c in row {
            if c > 0 {
                let q = c as f64 / ptf;
                rh -= q * q.log2();
            }
        }
        h += (ptf / nf) * rh;
    }
    h
}

/// Conditional entropy of target under a 2-parent key `(p0, p1)` (sampled hash bucketed only for scoring).
fn cond_entropy_2(cols: &[Vec<u8>], target: usize, p0: usize, p1: usize) -> f64 {
    let n = cols[target].len();
    if n == 0 {
        return 0.0;
    }
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<u16, [u32; 256]> = BTreeMap::new();
    let mut g_tot: BTreeMap<u16, u32> = BTreeMap::new();
    for i in 0..n {
        let k = ((cols[p0][i] as u16) << 8) | (cols[p1][i] as u16);
        groups.entry(k).or_insert([0u32; 256])[cols[target][i] as usize] += 1;
        *g_tot.entry(k).or_insert(0) += 1;
    }
    let nf = n as f64;
    let mut h = 0.0;
    for (k, hist) in groups {
        let gt = g_tot[&k];
        if gt <= 1 {
            continue;
        }
        h += (gt as f64 / nf) * entropy_o0(&hist, gt as usize);
    }
    // Small complexity penalty so 2-parent only wins when genuinely better than 1-parent.
    h + 0.02
}

fn discover_plan(data: &[u8]) -> Option<CcstPlan> {
    if data.len() < 1024 || data.len() > MAX_CCST_BYTES {
        return None;
    }
    let mut best: Option<CcstPlan> = None;
    for &stride in &CANDIDATE_STRIDES {
        let max_lead = if stride <= 8 { stride } else { 1 };
        for lead in 0..max_lead {
            if data.len() < lead + stride * 64 {
                continue;
            }
            let avail_rows = (data.len() - lead) / stride;
            let sample_rows = avail_rows.min(MAX_SAMPLE_ROWS);
            let step = (avail_rows / sample_rows).max(1);
            let mut cols: Vec<Vec<u8>> = (0..stride)
                .map(|_| Vec::with_capacity(sample_rows))
                .collect();
            let mut r = 0usize;
            while r < avail_rows && cols[0].len() < sample_rows {
                let base = lead + r * stride;
                for c in 0..stride {
                    cols[c].push(data[base + c]);
                }
                r += step;
            }
            let h0: Vec<f64> = (0..stride).map(|c| col_o0_entropy(&cols, c)).collect();
            let sum_h0: f64 = h0.iter().sum();
            let mut rem: Vec<usize> = (0..stride).collect();
            // Pick lowest-entropy column as anchor s_0 (stable, zero perm bits).
            let first_pos = (0..rem.len())
                .min_by(|&a, &b| h0[rem[a]].total_cmp(&h0[rem[b]]))
                .unwrap();
            let s0 = rem.remove(first_pos);
            let mut order = vec![s0 as u8];
            let mut parents: Vec<Vec<u8>> = vec![Vec::new()];
            let mut total_gain = 0.0;

            while !rem.is_empty() {
                let mut best_choice: Option<(usize, Vec<u8>, f64)> = None;
                for (ri, &cand) in rem.iter().enumerate() {
                    let base_h = h0[cand];
                    let mut best_p: Vec<u8> = Vec::new();
                    let mut best_h = base_h;
                    // Best 1-parent from already-decoded columns.
                    for &p in &order {
                        let ch = cond_entropy_1(&cols, cand, p as usize);
                        if ch + 0.05 < best_h {
                            best_h = ch;
                            best_p = vec![p];
                        }
                    }
                    // Try adding a second parent on top of the best 1-parent when useful.
                    if best_p.len() == 1 && order.len() >= 2 && stride <= 16 {
                        let p0 = best_p[0] as usize;
                        for &p1_u8 in &order {
                            let p1 = p1_u8 as usize;
                            if p1 == p0 {
                                continue;
                            }
                            let ch2 = cond_entropy_2(&cols, cand, p0, p1);
                            if ch2 + 0.06 < best_h {
                                best_h = ch2;
                                best_p = vec![p0 as u8, p1_u8];
                            }
                        }
                    }
                    let gain = base_h - best_h;
                    if best_choice.as_ref().is_none_or(|b| gain > b.2) {
                        best_choice = Some((ri, best_p, gain));
                    }
                }
                let (ri, ps, gain) = best_choice.unwrap();
                let next_c = rem.remove(ri) as u8;
                order.push(next_c);
                parents.push(ps);
                total_gain += gain.max(0.0);
            }
            // Require meaningful gain over raw byte entropy (skip prose / CSPRNG quickly).
            let norm_gain = total_gain / stride as f64;
            let raw_bpb = sum_h0 / stride as f64;
            if norm_gain < 0.08 && raw_bpb > 7.7 {
                continue;
            }
            // Also prefer lower stride-aligned entropy (captures plain column transpose gain!).
            let score = total_gain / stride as f64 + (8.0 - raw_bpb).max(0.0) * 0.25;
            if best.as_ref().is_none_or(|b| score > b.gain_bits_per_row) {
                best = Some(CcstPlan {
                    stride,
                    lead,
                    order,
                    parents,
                    gain_bits_per_row: score,
                });
            }
        }
    }
    best
}

/// Stable O(n) counting sort permutation keyed by 1 or 2 decoded parent columns.
fn stable_sort_perm(cols: &[Vec<u8>], n_rows: usize, parents: &[u8]) -> Vec<u32> {
    let mut perm = Vec::with_capacity(n_rows);
    if parents.is_empty() {
        perm.extend(0..n_rows as u32);
        return perm;
    }
    if parents.len() == 1 {
        let p = &cols[parents[0] as usize];
        let mut counts = [0usize; 256];
        for &b in p {
            counts[b as usize] += 1;
        }
        let mut offs = [0usize; 256];
        let mut sum = 0usize;
        for i in 0..256 {
            offs[i] = sum;
            sum += counts[i];
        }
        perm.resize(n_rows, 0);
        for (i, &b) in p.iter().enumerate() {
            let slot = &mut offs[b as usize];
            perm[*slot] = i as u32;
            *slot += 1;
        }
        return perm;
    }
    let p0 = &cols[parents[0] as usize];
    let p1 = &cols[parents[1] as usize];
    let mut counts = vec![0usize; 65536];
    for i in 0..n_rows {
        let k = ((p0[i] as usize) << 8) | (p1[i] as usize);
        counts[k] += 1;
    }
    let mut offs = vec![0usize; 65536];
    let mut sum = 0usize;
    for i in 0..65536 {
        offs[i] = sum;
        sum += counts[i];
    }
    perm.resize(n_rows, 0);
    for i in 0..n_rows {
        let k = ((p0[i] as usize) << 8) | (p1[i] as usize);
        let slot = &mut offs[k];
        perm[*slot] = i as u32;
        *slot += 1;
    }
    perm
}

#[inline]
fn parent_key(cols: &[Vec<u8>], row: usize, parents: &[u8]) -> u16 {
    match parents.len() {
        1 => cols[parents[0] as usize][row] as u16,
        2 => ((cols[parents[0] as usize][row] as u16) << 8) | (cols[parents[1] as usize][row] as u16),
        _ => 0,
    }
}

fn encode_with_plan(data: &[u8], plan: &CcstPlan, delta1: bool) -> Vec<u8> {
    let stride = plan.stride;
    let lead = plan.lead;
    let n_rows = (data.len() - lead) / stride;
    let tail_start = lead + n_rows * stride;
    let tail = data.len() - tail_start;

    let mut cols: Vec<Vec<u8>> = (0..stride).map(|_| Vec::with_capacity(n_rows)).collect();
    for r in 0..n_rows {
        let base = lead + r * stride;
        for c in 0..stride {
            cols[c].push(data[base + c]);
        }
    }

    let mut out = Vec::with_capacity(data.len() + 64);
    out.push(stride as u8);
    out.push(lead as u8);
    out.push(tail as u8);
    out.push(u8::from(delta1));
    out.extend_from_slice(&plan.order);
    for ps in &plan.parents {
        out.push(ps.len() as u8);
        out.extend_from_slice(ps);
    }
    out.extend_from_slice(&data[..lead]);
    for step in 0..stride {
        let c = plan.order[step] as usize;
        let ps = &plan.parents[step];
        if ps.is_empty() {
            if delta1 {
                let mut prev = 0u8;
                for &b in &cols[c] {
                    out.push(b.wrapping_sub(prev));
                    prev = b;
                }
            } else {
                out.extend_from_slice(&cols[c]);
            }
        } else {
            let perm = stable_sort_perm(&cols, n_rows, ps);
            if delta1 {
                let mut prev_k = u32::MAX;
                let mut prev_v = 0u8;
                for &ri_u32 in &perm {
                    let ri = ri_u32 as usize;
                    let k = parent_key(&cols, ri, ps) as u32;
                    let v = cols[c][ri];
                    if k != prev_k {
                        out.push(v);
                        prev_k = k;
                    } else {
                        out.push(v.wrapping_sub(prev_v));
                    }
                    prev_v = v;
                }
            } else {
                for &ri in &perm {
                    out.push(cols[c][ri as usize]);
                }
            }
        }
    }
    out.extend_from_slice(&data[tail_start..]);
    out
}

/// Produce candidate transformed buffers `(plain_ccst, delta1_ccst)` when blind stride
/// discovery finds structured multi-byte periodicity.
pub fn try_encode_ccst_candidates(data: &[u8]) -> Vec<Vec<u8>> {
    let Some(plan) = discover_plan(data) else {
        return Vec::new();
    };
    vec![
        encode_with_plan(data, &plan, false),
        encode_with_plan(data, &plan, true),
    ]
}

/// Exact inverse of [`try_encode_ccst_candidates`].
pub fn decode_ccst(transformed: &[u8], orig_len: usize) -> Result<Vec<u8>, IsaError> {
    if transformed.len() < 4 {
        return Err(IsaError::UnexpectedEof);
    }
    let stride = transformed[0] as usize;
    let lead = transformed[1] as usize;
    let tail = transformed[2] as usize;
    let delta_mode = transformed[3];
    if stride < 2 || stride > 64 || delta_mode > 1 || lead >= stride || tail >= stride {
        return Err(IsaError::CorruptStream("invalid CCST header"));
    }
    let body_len = orig_len
        .checked_sub(lead)
        .and_then(|v| v.checked_sub(tail))
        .ok_or(IsaError::CorruptStream("CCST orig_len underflow"))?;
    if body_len % stride != 0 {
        return Err(IsaError::CorruptStream("CCST body not divisible by stride"));
    }
    let n_rows = body_len / stride;
    let mut cur = 4usize;
    let order_end = cur.checked_add(stride).ok_or(IsaError::UnexpectedEof)?;
    if order_end > transformed.len() {
        return Err(IsaError::UnexpectedEof);
    }
    let order = &transformed[cur..order_end];
    cur = order_end;

    let mut seen = vec![false; stride];
    for &c in order {
        let cu = c as usize;
        if cu >= stride || seen[cu] {
            return Err(IsaError::CorruptStream("invalid CCST column permutation"));
        }
        seen[cu] = true;
    }

    let mut parents: Vec<Vec<u8>> = Vec::with_capacity(stride);
    let mut seen_so_far = vec![false; stride];
    for &c in order {
        if cur >= transformed.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let np = transformed[cur] as usize;
        cur += 1;
        if np > 2 || cur.checked_add(np).is_none_or(|e| e > transformed.len()) {
            return Err(IsaError::CorruptStream("invalid CCST parent count"));
        }
        let ps = transformed[cur..cur + np].to_vec();
        cur += np;
        for &p in &ps {
            if p as usize >= stride || !seen_so_far[p as usize] {
                return Err(IsaError::CorruptStream("CCST parent not yet decoded"));
            }
        }
        parents.push(ps);
        seen_so_far[c as usize] = true;
    }

    let expected_end = cur
        .checked_add(lead)
        .and_then(|v| v.checked_add(body_len))
        .and_then(|v| v.checked_add(tail))
        .ok_or(IsaError::CorruptStream("CCST length overflow"))?;
    if expected_end != transformed.len() {
        return Err(IsaError::CorruptStream("CCST transformed length mismatch"));
    }

    let head = &transformed[cur..cur + lead];
    cur += lead;

    let mut cols: Vec<Vec<u8>> = vec![Vec::new(); stride];
    let delta1 = delta_mode == 1;
    for step in 0..stride {
        let c = order[step] as usize;
        let ps = &parents[step];
        let plane = &transformed[cur..cur + n_rows];
        cur += n_rows;
        if ps.is_empty() {
            if delta1 {
                let mut col = Vec::with_capacity(n_rows);
                let mut acc = 0u8;
                for &d in plane {
                    acc = acc.wrapping_add(d);
                    col.push(acc);
                }
                cols[c] = col;
            } else {
                cols[c] = plane.to_vec();
            }
        } else {
            let perm = stable_sort_perm(&cols, n_rows, ps);
            let mut col = vec![0u8; n_rows];
            if delta1 {
                let mut prev_k = u32::MAX;
                let mut acc = 0u8;
                for (pos, &ri_u32) in perm.iter().enumerate() {
                    let ri = ri_u32 as usize;
                    let k = parent_key(&cols, ri, ps) as u32;
                    let d = plane[pos];
                    if k != prev_k {
                        acc = d;
                        prev_k = k;
                    } else {
                        acc = acc.wrapping_add(d);
                    }
                    col[ri] = acc;
                }
            } else {
                for (pos, &ri) in perm.iter().enumerate() {
                    col[ri as usize] = plane[pos];
                }
            }
            cols[c] = col;
        }
    }
    let tail_bytes = &transformed[cur..cur + tail];

    let mut out = Vec::with_capacity(orig_len);
    out.extend_from_slice(head);
    for r in 0..n_rows {
        for c in 0..stride {
            out.push(cols[c][r]);
        }
    }
    out.extend_from_slice(tail_bytes);
    Ok(out)
}
