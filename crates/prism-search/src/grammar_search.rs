#![forbid(unsafe_code)]

//! Direct pattern matching over Prism's `Re-Pair` (`prism_lzx::v7::grammar`) DAG and
//! compressed symbol sequence WITHOUT decompressing untouched regions.
//!
//! Algorithm:
//! - Parses `MODE_REPAIR` rule tables directly into an acyclic rule DAG (`<= 180` rules,
//!   each expanding to `<= 64` bytes).
//! - For a pattern `P` of length `m`, runs a single `O(|G|)` dynamic-programming pass over
//!   the grammar DAG computing for each symbol `s`:
//!   - `internal_hits[s]`: all match start offsets strictly inside `expand(s)`
//!   - `exit_from_zero[s]`: KMP state after processing `expand(s)` starting from `q = 0`
//! - Scans the compressed symbol sequence `Z` in `O(|Z| + hits)` tracking ONLY the KMP prefix
//!   state `q` (zero expansion of untouched rules where `q == 0`!).
//! - Also provides the chunked CRC32C-verified `PSGS\x01` container with per-chunk 2-gram bloom
//!   filters so multi-chunk documents skip untouched chunks with 0 decompression.

use prism_lzx::v7::checksum::crc32c;
use prism_lzx::v7::frame::{read_varint, write_varint};
use prism_lzx::v7::grammar::{repair_forward, repair_inverse, MODE_REPAIR};

pub const PSGS_MAGIC: &[u8; 5] = b"PSGS\x01";
const DEFAULT_GRAMMAR_CHUNK: usize = 32 * 1024;
const MAX_REPAIR_RULES: usize = 180;
const MAX_RULE_LEN: usize = 64;
const BLOOM_BYTES: usize = 64; // 512-bit 3-gram (+ 2-gram fallback) filter per chunk

/// Exact accounting for direct grammar-compressed searches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GrammarSearchStats {
    pub raw_bytes_total: usize,
    pub compressed_bytes_total: usize,
    pub chunks_total: usize,
    pub chunks_skipped_bloom: usize,
    pub symbols_scanned: u64,
    pub rules_matched_internally: u64,
    pub boundary_checks: u64,
    /// Bytes materialized during cross-boundary verification (vs `raw_bytes_total` full expansion!).
    pub bytes_decompressed: u64,
    pub crc_checks: u64,
}

/// Parsed acyclic Re-Pair DAG over byte alphabet `0..256`.
#[derive(Debug, Clone)]
pub struct GrammarDag {
    arena: Vec<u8>,
    off: [u16; 256],
    len: [u8; 256],
    children: [Option<(u8, u8)>; 256],
    order: Vec<u8>,
    meta: Vec<u8>,
}

impl GrammarDag {
    /// Parse a `MODE_REPAIR` meta table emitted by `prism_lzx::v7::grammar::repair_forward`.
    pub fn from_repair_meta(meta: &[u8]) -> Result<Self, String> {
        if meta.len() < 2 || meta[0] != MODE_REPAIR {
            return Err("invalid MODE_REPAIR grammar meta".to_string());
        }
        let n_rules = meta[1] as usize;
        if n_rules > MAX_REPAIR_RULES {
            return Err("grammar rule count exceeds limit".to_string());
        }
        let need = 2 + n_rules * 3;
        if meta.len() != need {
            return Err("grammar meta length mismatch".to_string());
        }
        let codes = &meta[2..2 + n_rules];
        let r_a = &meta[2 + n_rules..2 + n_rules * 2];
        let r_b = &meta[2 + n_rules * 2..need];

        let mut arena = Vec::with_capacity(256 + n_rules * 8);
        let mut off = [0u16; 256];
        let mut len = [1u8; 256];
        let mut children = [None; 256];
        let mut defined = [false; 256];
        for b in 0..256 {
            off[b] = b as u16;
            arena.push(b as u8);
        }
        let mut order = Vec::with_capacity(n_rules);
        for i in 0..n_rules {
            let code = codes[i] as usize;
            let a = r_a[i] as usize;
            let b = r_b[i] as usize;
            if defined[code] || a == code || b == code {
                return Err("duplicate or cyclic grammar rule".to_string());
            }
            let la = len[a] as usize;
            let lb = len[b] as usize;
            let total = la + lb;
            if total > MAX_RULE_LEN || arena.len() + total > 16 * 1024 + 256 {
                return Err("grammar rule expansion exceeds bound".to_string());
            }
            let start = arena.len();
            let oa = off[a] as usize;
            let ob = off[b] as usize;
            arena.extend_from_within(oa..oa + la);
            arena.extend_from_within(ob..ob + lb);
            off[code] = start as u16;
            len[code] = total as u8;
            children[code] = Some((a as u8, b as u8));
            defined[code] = true;
            order.push(code as u8);
        }
        Ok(Self {
            arena,
            off,
            len,
            children,
            order,
            meta: meta.to_vec(),
        })
    }

    /// Empty identity DAG (every symbol is a literal terminal byte).
    pub fn identity() -> Self {
        let mut arena = Vec::with_capacity(256);
        let mut off = [0u16; 256];
        let len = [1u8; 256];
        for b in 0..256 {
            off[b] = b as u16;
            arena.push(b as u8);
        }
        Self {
            arena,
            off,
            len,
            children: [None; 256],
            order: Vec::new(),
            meta: vec![MODE_REPAIR, 0],
        }
    }

    #[inline]
    pub fn rule_bytes(&self, sym: u8) -> &[u8] {
        let o = self.off[sym as usize] as usize;
        let l = self.len[sym as usize] as usize;
        &self.arena[o..o + l]
    }

    #[inline]
    pub fn rule_len(&self, sym: u8) -> usize {
        self.len[sym as usize] as usize
    }

    pub fn rule_count(&self) -> usize {
        self.order.len()
    }

    pub fn meta(&self) -> &[u8] {
        &self.meta
    }

    pub fn is_rule(&self, sym: u8) -> bool {
        self.children[sym as usize].is_some()
    }
}

fn build_kmp(p: &[u8]) -> Vec<usize> {
    let m = p.len();
    let mut pi = vec![0usize; m];
    let mut k = 0usize;
    for i in 1..m {
        while k > 0 && p[k] != p[i] {
            k = pi[k - 1];
        }
        if p[k] == p[i] {
            k += 1;
        }
        pi[i] = k;
    }
    pi
}

#[inline]
fn kmp_step(p: &[u8], pi: &[usize], mut q: usize, b: u8) -> (usize, bool) {
    while q > 0 && p[q] != b {
        q = pi[q - 1];
    }
    if p[q] == b {
        q += 1;
    }
    if q == p.len() {
        (pi[q - 1], true)
    } else {
        (q, false)
    }
}

struct RuleSearchTable {
    internal_hits: [Vec<u8>; 256],
    exit_from_zero: [u16; 256],
    has_rule_hit: [bool; 256],
}

impl RuleSearchTable {
    fn build(dag: &GrammarDag, pattern: &[u8], pi: &[usize]) -> Self {
        let m = pattern.len();
        let internal_hits: [Vec<u8>; 256] = core::array::from_fn(|_| Vec::new());
        let mut table = Self {
            internal_hits,
            exit_from_zero: [0u16; 256],
            has_rule_hit: [false; 256],
        };
        for b in 0..256usize {
            let mut q = 0usize;
            if pattern[0] == b as u8 {
                if m == 1 {
                    table.internal_hits[b].push(0);
                    table.has_rule_hit[b] = true;
                    q = pi[0];
                } else {
                    q = 1;
                }
            }
            table.exit_from_zero[b] = q as u16;
        }
        for &code in &dag.order {
            let (a, b) = dag.children[code as usize].unwrap();
            let la = dag.rule_len(a);
            let lb = dag.rule_len(b);
            let bb = dag.rule_bytes(b);
            let mut hits = Vec::new();
            hits.extend_from_slice(&table.internal_hits[a as usize]);
            if m > 1 {
                let mut q = table.exit_from_zero[a as usize] as usize;
                let check_len = (m - 1).min(lb);
                for (j, &byte) in bb[..check_len].iter().enumerate() {
                    let (nq, matched) = kmp_step(pattern, pi, q, byte);
                    q = nq;
                    if matched {
                        let start_in_rule = la + j + 1 - m;
                        if start_in_rule < la {
                            hits.push(start_in_rule as u8);
                        }
                    }
                }
                if lb >= m {
                    table.exit_from_zero[code as usize] = table.exit_from_zero[b as usize];
                } else {
                    let mut eq = table.exit_from_zero[a as usize] as usize;
                    for &byte in bb {
                        let (nq, _) = kmp_step(pattern, pi, eq, byte);
                        eq = nq;
                    }
                    table.exit_from_zero[code as usize] = eq as u16;
                }
            } else {
                table.exit_from_zero[code as usize] = 0;
            }
            for &off in &table.internal_hits[b as usize] {
                hits.push((la + off as usize) as u8);
            }
            if !hits.is_empty() {
                table.has_rule_hit[code as usize] = true;
                table.internal_hits[code as usize] = hits;
            }
        }
        table
    }
}

/// Search directly over a raw `(transformed, meta)` pair from `prism_lzx::v7::grammar::repair_forward`!
pub fn search_repair_direct(
    transformed: &[u8],
    meta: &[u8],
    pattern: &[u8],
    base_raw_offset: usize,
) -> Result<(Vec<usize>, GrammarSearchStats), String> {
    let dag = GrammarDag::from_repair_meta(meta)?;
    search_symbols_with_dag(transformed, &dag, pattern, base_raw_offset)
}

fn search_symbols_with_dag(
    symbols: &[u8],
    dag: &GrammarDag,
    pattern: &[u8],
    base_raw_offset: usize,
) -> Result<(Vec<usize>, GrammarSearchStats), String> {
    let mut stats = GrammarSearchStats {
        compressed_bytes_total: symbols.len(),
        chunks_total: 1,
        ..GrammarSearchStats::default()
    };
    if pattern.is_empty() || symbols.is_empty() {
        return Ok((Vec::new(), stats));
    }
    let m = pattern.len();
    let pi = build_kmp(pattern);
    let rtable = RuleSearchTable::build(dag, pattern, &pi);

    let mut hits = Vec::new();
    let mut raw_pos = base_raw_offset;
    let mut q = 0usize;

    for &sym in symbols {
        stats.symbols_scanned += 1;
        let slen = dag.rule_len(sym);

        if q == 0 {
            if rtable.has_rule_hit[sym as usize] {
                for &off in &rtable.internal_hits[sym as usize] {
                    hits.push(raw_pos + off as usize);
                }
                stats.rules_matched_internally += 1;
            }
            q = rtable.exit_from_zero[sym as usize] as usize;
            raw_pos += slen;
            continue;
        }

        let sbytes = dag.rule_bytes(sym);
        let check_len = (m - 1).min(slen);
        stats.boundary_checks += 1;
        stats.bytes_decompressed += check_len as u64;
        let mut cq = q;
        for (j, &byte) in sbytes[..check_len].iter().enumerate() {
            let (nq, matched) = kmp_step(pattern, &pi, cq, byte);
            cq = nq;
            if matched {
                let start = raw_pos + j + 1 - m;
                if start < raw_pos {
                    hits.push(start);
                }
            }
        }

        if rtable.has_rule_hit[sym as usize] {
            for &off in &rtable.internal_hits[sym as usize] {
                hits.push(raw_pos + off as usize);
            }
            stats.rules_matched_internally += 1;
        }

        if slen >= m {
            q = rtable.exit_from_zero[sym as usize] as usize;
        } else if slen > check_len {
            let mut nq = cq;
            for &byte in &sbytes[check_len..] {
                let (nnq, matched) = kmp_step(pattern, &pi, nq, byte);
                nq = nnq;
                if matched {
                    let start = raw_pos + slen - m;
                    if start < raw_pos {
                        hits.push(start);
                    }
                }
            }
            q = nq;
        } else {
            q = cq;
        }
        raw_pos += slen;
    }

    stats.raw_bytes_total = raw_pos - base_raw_offset;
    Ok((hits, stats))
}

#[inline]
fn bloom_hash3(a: u8, b: u8, c: u8) -> (usize, usize) {
    let x = ((a as u32) << 16) | ((b as u32) << 8) | c as u32;
    let h1 = (x.wrapping_mul(0x9E37_79B1) >> 23) & 511;
    let h2 = (x.wrapping_mul(0x85EB_CA6B) >> 23) & 511;
    (h1 as usize, h2 as usize)
}

fn build_chunk_bloom(raw: &[u8]) -> [u8; BLOOM_BYTES] {
    let mut bf = [0u8; BLOOM_BYTES];
    for w in raw.windows(3) {
        let (h1, h2) = bloom_hash3(w[0], w[1], w[2]);
        bf[h1 >> 3] |= 1u8 << (h1 & 7);
        bf[h2 >> 3] |= 1u8 << (h2 & 7);
    }
    bf
}

fn bloom_may_contain(bf: &[u8; BLOOM_BYTES], pattern: &[u8]) -> bool {
    if pattern.len() < 3 {
        return true;
    }
    for w in pattern.windows(3) {
        let (h1, h2) = bloom_hash3(w[0], w[1], w[2]);
        if (bf[h1 >> 3] & (1u8 << (h1 & 7))) == 0 || (bf[h2 >> 3] & (1u8 << (h2 & 7))) == 0 {
            return false;
        }
    }
    true
}

/// Chunked, CRC32C-verified Re-Pair grammar index container (`PSGS\x01`).
#[derive(Debug, Clone)]
pub struct GrammarIndex {
    raw_len: usize,
    raw_crc32c: u32,
    dag: GrammarDag,
    chunks: Vec<GrammarChunk>,
    total_bytes: usize,
}

#[derive(Debug, Clone)]
struct GrammarChunk {
    raw_start: usize,
    bloom: [u8; BLOOM_BYTES],
    symbols: Vec<u8>,
    crc32c: u32,
}

impl GrammarIndex {
    /// Build a chunked `PSGS\x01` archive using Prism's `Re-Pair` (`grammar::repair_forward`).
    pub fn build(input: &[u8], max_rules: usize) -> Vec<u8> {
        let raw_crc = crc32c(input);
        let (transformed, meta) = if input.len() >= 32 * 1024 {
            repair_forward(input, max_rules).unwrap_or_else(|| (input.to_vec(), vec![MODE_REPAIR, 0]))
        } else {
            (input.to_vec(), vec![MODE_REPAIR, 0])
        };
        let dag = if meta.len() >= 2 && meta[1] > 0 {
            GrammarDag::from_repair_meta(&meta).unwrap_or_else(|_| GrammarDag::identity())
        } else {
            GrammarDag::identity()
        };

        let mut chunks_meta: Vec<(usize, usize, [u8; BLOOM_BYTES], &[u8], u32)> = Vec::new();
        let mut sym_i = 0usize;
        let mut raw_i = 0usize;
        while sym_i < transformed.len() {
            let s_start = sym_i;
            let r_start = raw_i;
            let mut r_acc = 0usize;
            while sym_i < transformed.len() && (r_acc < DEFAULT_GRAMMAR_CHUNK || sym_i == s_start) {
                r_acc += dag.rule_len(transformed[sym_i]);
                sym_i += 1;
            }
            let syms = &transformed[s_start..sym_i];
            let bf = build_chunk_bloom(&input[r_start..r_start + r_acc]);
            let csum = crc32c(syms);
            chunks_meta.push((r_start, r_acc, bf, syms, csum));
            raw_i += r_acc;
        }
        debug_assert_eq!(raw_i, input.len());

        let mut out = Vec::with_capacity(transformed.len() + meta.len() + chunks_meta.len() * 48 + 32);
        out.extend_from_slice(PSGS_MAGIC);
        write_varint(&mut out, input.len() as u64);
        out.extend_from_slice(&raw_crc.to_le_bytes());
        write_varint(&mut out, meta.len() as u64);
        out.extend_from_slice(&meta);
        write_varint(&mut out, chunks_meta.len() as u64);
        for &(_, rlen, ref bf, syms, csum) in &chunks_meta {
            write_varint(&mut out, rlen as u64);
            write_varint(&mut out, syms.len() as u64);
            out.extend_from_slice(bf);
            out.extend_from_slice(&csum.to_le_bytes());
        }
        let hdr_crc = crc32c(&out);
        out.extend_from_slice(&hdr_crc.to_le_bytes());
        for (_, _, _, syms, _) in chunks_meta {
            out.extend_from_slice(syms);
        }
        out
    }

    pub fn open(data: &[u8]) -> Result<Self, String> {
        if data.len() < PSGS_MAGIC.len() + 8 || &data[..5] != PSGS_MAGIC {
            return Err("invalid PSGS magic".to_string());
        }
        let mut pos = 5usize;
        let raw_len = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSGS raw_len overflow".to_string())?;
        let crc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSGS raw_crc".to_string())?;
        let raw_crc32c = u32::from_le_bytes(data[pos..crc_end].try_into().unwrap());
        pos = crc_end;
        let meta_len = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSGS meta_len overflow".to_string())?;
        let meta_end = pos
            .checked_add(meta_len)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSGS meta".to_string())?;
        let meta = &data[pos..meta_end];
        pos = meta_end;
        let dag = if meta.len() == 2 && meta[0] == MODE_REPAIR && meta[1] == 0 {
            GrammarDag::identity()
        } else {
            GrammarDag::from_repair_meta(meta)?
        };
        let n_chunks = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSGS n_chunks overflow".to_string())?;
        let mut dir = Vec::with_capacity(n_chunks);
        let mut sum_raw = 0usize;
        for _ in 0..n_chunks {
            let rl = usize::try_from(read_varint(data, &mut pos)?)
                .map_err(|_| "PSGS chunk raw_len overflow".to_string())?;
            let sl = usize::try_from(read_varint(data, &mut pos)?)
                .map_err(|_| "PSGS chunk sym_len overflow".to_string())?;
            let bf_end = pos
                .checked_add(BLOOM_BYTES + 4)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| "truncated PSGS chunk entry".to_string())?;
            let mut bloom = [0u8; BLOOM_BYTES];
            bloom.copy_from_slice(&data[pos..pos + BLOOM_BYTES]);
            let csum = u32::from_le_bytes(data[pos + BLOOM_BYTES..bf_end].try_into().unwrap());
            pos = bf_end;
            sum_raw = sum_raw
                .checked_add(rl)
                .ok_or_else(|| "PSGS raw sum overflow".to_string())?;
            dir.push((rl, sl, bloom, csum));
        }
        if sum_raw != raw_len {
            return Err("PSGS raw_len sum mismatch".to_string());
        }
        let hcrc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSGS hdr_crc".to_string())?;
        let want_hcrc = u32::from_le_bytes(data[pos..hcrc_end].try_into().unwrap());
        let got_hcrc = crc32c(&data[..pos]);
        if got_hcrc != want_hcrc {
            return Err("PSGS header CRC32C mismatch".to_string());
        }
        pos = hcrc_end;

        let mut chunks = Vec::with_capacity(n_chunks);
        let mut raw_start = 0usize;
        for (_rl, sl, bloom, csum) in dir {
            let end = pos
                .checked_add(sl)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| "truncated PSGS chunk symbols".to_string())?;
            chunks.push(GrammarChunk {
                raw_start,
                bloom,
                symbols: data[pos..end].to_vec(),
                crc32c: csum,
            });
            raw_start += _rl;
            pos = end;
        }
        if pos != data.len() {
            return Err("trailing bytes in PSGS archive".to_string());
        }
        Ok(Self {
            raw_len,
            raw_crc32c,
            dag,
            chunks,
            total_bytes: data.len(),
        })
    }

    pub fn raw_len(&self) -> usize {
        self.raw_len
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn rule_count(&self) -> usize {
        self.dag.rule_count()
    }

    /// Reconstruct original bytes verbatim via `prism_lzx::v7::grammar::repair_inverse`.
    pub fn decompress_all(&self) -> Result<Vec<u8>, String> {
        let mut all_syms = Vec::new();
        for (ci, ch) in self.chunks.iter().enumerate() {
            if crc32c(&ch.symbols) != ch.crc32c {
                return Err(format!("PSGS chunk {ci} CRC32C mismatch"));
            }
            all_syms.extend_from_slice(&ch.symbols);
        }
        let out = if self.dag.rule_count() == 0 {
            all_syms
        } else {
            repair_inverse(&all_syms, self.dag.meta(), self.raw_len)?
        };
        if out.len() != self.raw_len {
            return Err("PSGS decoded length mismatch".to_string());
        }
        if crc32c(&out) != self.raw_crc32c {
            return Err("PSGS content CRC32C mismatch".to_string());
        }
        Ok(out)
    }

    /// Direct grammar-compressed substring locate without expanding untouched rules or bloom-skipped chunks.
    pub fn locate(&self, pattern: &[u8]) -> Result<(Vec<usize>, GrammarSearchStats), String> {
        let mut stats = GrammarSearchStats {
            raw_bytes_total: self.raw_len,
            compressed_bytes_total: self.total_bytes,
            chunks_total: self.chunks.len(),
            ..GrammarSearchStats::default()
        };
        if pattern.is_empty() || self.raw_len == 0 || pattern.len() > self.raw_len {
            return Ok((Vec::new(), stats));
        }

        let mut hits = Vec::new();
        let m = pattern.len();
        let pi = build_kmp(pattern);
        let rtable = RuleSearchTable::build(&self.dag, pattern, &pi);

        for ci in 0..self.chunks.len() {
            let ch = &self.chunks[ci];
            if !bloom_may_contain(&ch.bloom, pattern) {
                stats.chunks_skipped_bloom += 1;
            } else {
                stats.crc_checks += 1;
                if crc32c(&ch.symbols) != ch.crc32c {
                    return Err(format!("PSGS chunk {ci} CRC32C mismatch"));
                }
                let (ch_hits, st) = scan_chunk_with_table(ch, &self.dag, pattern, &pi, &rtable);
                stats.symbols_scanned += st.symbols_scanned;
                stats.rules_matched_internally += st.rules_matched_internally;
                stats.boundary_checks += st.boundary_checks;
                stats.bytes_decompressed += st.bytes_decompressed;
                hits.extend(ch_hits);
            }
            if m > 1 && ci + 1 < self.chunks.len() {
                let boundary = self.chunks[ci + 1].raw_start;
                let tail = self.expand_tail_across(ci, m - 1, &mut stats)?;
                let head = self.expand_head_across(ci + 1, m - 1, &mut stats)?;
                stats.boundary_checks += 1;
                stats.bytes_decompressed += (tail.len() + head.len()) as u64;
                let seam_start = boundary - tail.len();
                let mut seam = Vec::with_capacity(tail.len() + head.len());
                seam.extend_from_slice(&tail);
                seam.extend_from_slice(&head);
                let mut i = 0usize;
                while i + m <= seam.len() {
                    if &seam[i..i + m] == pattern {
                        let g = seam_start + i;
                        if g < boundary && g + m > boundary {
                            hits.push(g);
                        }
                    }
                    i += 1;
                }
            }
        }
        hits.sort_unstable();
        hits.dedup();
        Ok((hits, stats))
    }

    pub fn count(&self, pattern: &[u8]) -> Result<(usize, GrammarSearchStats), String> {
        let (hits, st) = self.locate(pattern)?;
        Ok((hits.len(), st))
    }

    fn expand_head_across(
        &self,
        start_ci: usize,
        want: usize,
        stats: &mut GrammarSearchStats,
    ) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(want);
        let mut ci = start_ci;
        while ci < self.chunks.len() && out.len() < want {
            let ch = &self.chunks[ci];
            stats.crc_checks += 1;
            if crc32c(&ch.symbols) != ch.crc32c {
                return Err(format!("PSGS chunk {ci} CRC32C mismatch"));
            }
            for &sym in &ch.symbols {
                let sb = self.dag.rule_bytes(sym);
                let take = (want - out.len()).min(sb.len());
                out.extend_from_slice(&sb[..take]);
                if out.len() >= want {
                    break;
                }
            }
            ci += 1;
        }
        Ok(out)
    }

    fn expand_tail_across(
        &self,
        end_ci: usize,
        want: usize,
        stats: &mut GrammarSearchStats,
    ) -> Result<Vec<u8>, String> {
        let mut rev_chunks: Vec<&[u8]> = Vec::new();
        let mut got = 0usize;
        let mut ci = end_ci as isize;
        while ci >= 0 && got < want {
            let ch = &self.chunks[ci as usize];
            stats.crc_checks += 1;
            if crc32c(&ch.symbols) != ch.crc32c {
                return Err(format!("PSGS chunk {ci} CRC32C mismatch"));
            }
            for &sym in ch.symbols.iter().rev() {
                let sb = self.dag.rule_bytes(sym);
                let take = (want - got).min(sb.len());
                rev_chunks.push(&sb[sb.len() - take..]);
                got += take;
                if got >= want {
                    break;
                }
            }
            ci -= 1;
        }
        let mut out = Vec::with_capacity(got);
        for slice in rev_chunks.into_iter().rev() {
            out.extend_from_slice(slice);
        }
        Ok(out)
    }
}

fn scan_chunk_with_table(
    ch: &GrammarChunk,
    dag: &GrammarDag,
    pattern: &[u8],
    pi: &[usize],
    rtable: &RuleSearchTable,
) -> (Vec<usize>, GrammarSearchStats) {
    let mut stats = GrammarSearchStats::default();
    let m = pattern.len();
    let mut hits = Vec::new();
    let mut raw_pos = ch.raw_start;
    let mut q = 0usize;
    for &sym in &ch.symbols {
        stats.symbols_scanned += 1;
        let slen = dag.rule_len(sym);
        if q == 0 {
            if rtable.has_rule_hit[sym as usize] {
                for &off in &rtable.internal_hits[sym as usize] {
                    hits.push(raw_pos + off as usize);
                }
                stats.rules_matched_internally += 1;
            }
            q = rtable.exit_from_zero[sym as usize] as usize;
            raw_pos += slen;
            continue;
        }
        let sbytes = dag.rule_bytes(sym);
        let check_len = (m - 1).min(slen);
        stats.boundary_checks += 1;
        stats.bytes_decompressed += check_len as u64;
        let mut cq = q;
        for (j, &byte) in sbytes[..check_len].iter().enumerate() {
            let (nq, matched) = kmp_step(pattern, &pi, cq, byte);
            cq = nq;
            if matched {
                let start = raw_pos + j + 1 - m;
                if start < raw_pos && start >= ch.raw_start {
                    hits.push(start);
                }
            }
        }
        if rtable.has_rule_hit[sym as usize] {
            for &off in &rtable.internal_hits[sym as usize] {
                hits.push(raw_pos + off as usize);
            }
            stats.rules_matched_internally += 1;
        }
        if slen >= m {
            q = rtable.exit_from_zero[sym as usize] as usize;
        } else if slen > check_len {
            let mut nq = cq;
            for &byte in &sbytes[check_len..] {
                let (nnq, matched) = kmp_step(pattern, &pi, nq, byte);
                nq = nnq;
                if matched {
                    let start = raw_pos + slen - m;
                    if start < raw_pos && start >= ch.raw_start {
                        hits.push(start);
                    }
                }
            }
            q = nq;
        } else {
            q = cq;
        }
        raw_pos += slen;
    }
    (hits, stats)
}
