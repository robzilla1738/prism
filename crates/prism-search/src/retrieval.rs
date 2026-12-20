#![forbid(unsafe_code)]

//! Zero-external-service AI-native local retrieval engine (`PSRI\x01`).
//!
//! Combines:
//! - Inverted-index **Okapi BM25** (`k1 = 1.2`, `b = 0.75`) over snake/camel-aware tokens.
//! - **Exact / Phrase / Wildcard / Regex** modes (reusing `fm_index::Nfa`!).
//! - **Structural filters** (`doc_id`, `revision`, `format`, `section_prefix`).
//! - **Optional local hashed char-3gram cosine semantic scorer** (quantized `i8` sketch with
//!   zero external models and 100% of vector bytes accounted in `IndexByteBreakdown`).
//! - **Minimal tight snippets** with exact `(doc_id, revision, section, line, byte_offset)`
//!   citations to minimize AI context tokens.

use std::collections::{HashMap, HashSet};

use prism_lzx::v7::checksum::crc32c;
use prism_lzx::v7::frame::{read_varint, write_varint, DEFAULT_MAX_OUTPUT};
use prism_lzx::v7::router;

use crate::docs_format::{extract_spans, DocFormat};
use crate::fm_index::Nfa;

pub const PSRI_MAGIC: &[u8; 5] = b"PSRI\x01";
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetrievalCitation {
    pub doc_id: String,
    pub revision: String,
    pub format: DocFormat,
    pub section: String,
    pub line: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalHit {
    pub score: f32,
    pub bm25_score: f32,
    pub semantic_score: f32,
    pub exact_match: bool,
    pub citation: RetrievalCitation,
    pub snippet: String,
}

#[derive(Debug, Clone, Default)]
pub struct SearchFilter {
    pub doc_id: Option<String>,
    pub revision: Option<String>,
    pub format: Option<DocFormat>,
    pub section_prefix: Option<String>,
}

impl SearchFilter {
    fn matches(&self, c: &RetrievalCitation) -> bool {
        if self.doc_id.as_deref().is_some_and(|d| d != c.doc_id) {
            return false;
        }
        if self.revision.as_deref().is_some_and(|r| r != c.revision) {
            return false;
        }
        if self.format.is_some_and(|f| f != c.format) {
            return false;
        }
        if self
            .section_prefix
            .as_deref()
            .is_some_and(|p| !c.section.starts_with(p))
        {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QueryMode {
    Bm25,
    Hybrid { semantic_weight: f32 },
    Exact,
    Phrase,
    Wildcard,
    Regex,
}

/// 100% honest byte breakdown of serialized `PSRI\x01` index bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexByteBreakdown {
    pub total_bytes: usize,
    pub header_crc_bytes: usize,
    pub doc_meta_bytes: usize,
    pub posting_bytes: usize,
    pub semantic_bytes: usize,
    pub chunk_text_compressed_bytes: usize,
    pub num_chunks: usize,
    pub num_terms: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetrievalStats {
    pub chunks_total: usize,
    pub chunks_scored: usize,
    pub postings_visited: usize,
    pub snippet_bytes_returned: usize,
}

#[derive(Debug, Clone)]
struct IndexedChunk {
    citation: RetrievalCitation,
    token_len: usize,
    text: String,
    /// Optional L2-normalized quantized `i8` hashed char-3gram vector (length `semantic_dim`).
    semantic_vec: Vec<i8>,
}

#[derive(Debug, Clone)]
pub struct LocalRetriever {
    semantic_dim: usize,
    chunks: Vec<IndexedChunk>,
    /// term -> list of `(chunk_id, tf)`.
    postings: HashMap<String, Vec<(u32, u16)>>,
    total_tokens: usize,
}

impl LocalRetriever {
    /// Create a local retriever. Pass `semantic_dim = 0` to omit semantic vectors, or e.g. `256`
    /// for compact local hashed char-3gram cosine similarity (100% accounted in index bytes).
    pub fn new(semantic_dim: usize) -> Self {
        Self {
            semantic_dim: semantic_dim.min(1024),
            chunks: Vec::new(),
            postings: HashMap::new(),
            total_tokens: 0,
        }
    }

    pub fn semantic_dim(&self) -> usize {
        self.semantic_dim
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn num_terms(&self) -> usize {
        self.postings.len()
    }

    /// Detect format, extract format-aware spans with citations, and index into BM25 (+ semantic).
    pub fn add_document(
        &mut self,
        doc_id: &str,
        revision: &str,
        data: &[u8],
        hint_name: Option<&str>,
    ) -> DocFormat {
        let fmt = DocFormat::detect(data, hint_name);
        for sp in extract_spans(data, fmt, hint_name) {
            self.add_span(
                doc_id,
                revision,
                fmt,
                &sp.citation.section,
                sp.citation.line,
                sp.citation.byte_offset,
                &sp.text,
            );
        }
        fmt
    }

    pub fn add_span(
        &mut self,
        doc_id: &str,
        revision: &str,
        format: DocFormat,
        section: &str,
        line: usize,
        byte_offset: usize,
        text: &str,
    ) {
        if text.trim().is_empty() {
            return;
        }
        let cid = self.chunks.len() as u32;
        let tokens = tokenize(text);
        let token_len = tokens.len().max(1);
        self.total_tokens += token_len;
        let mut tfs: HashMap<String, u16> = HashMap::new();
        for tok in tokens {
            let e = tfs.entry(tok).or_insert(0);
            *e = e.saturating_add(1);
        }
        for (term, tf) in tfs {
            self.postings.entry(term).or_default().push((cid, tf));
        }
        let semantic_vec = if self.semantic_dim > 0 {
            hash_char3_vec(text, self.semantic_dim)
        } else {
            Vec::new()
        };
        let byte_len = text.len();
        self.chunks.push(IndexedChunk {
            citation: RetrievalCitation {
                doc_id: doc_id.to_string(),
                revision: revision.to_string(),
                format,
                section: section.to_string(),
                line,
                byte_offset,
                byte_len,
            },
            token_len,
            text: text.to_string(),
            semantic_vec,
        });
    }

    pub fn avg_doc_len(&self) -> f32 {
        if self.chunks.is_empty() {
            1.0
        } else {
            (self.total_tokens as f32) / (self.chunks.len() as f32)
        }
    }

    /// Execute a local query and return minimal tight snippets + exact citations.
    pub fn search(
        &self,
        query: &str,
        mode: QueryMode,
        filter: &SearchFilter,
        limit: usize,
        max_snippet_bytes: usize,
    ) -> Result<(Vec<RetrievalHit>, RetrievalStats), String> {
        let mut stats = RetrievalStats {
            chunks_total: self.chunks.len(),
            ..RetrievalStats::default()
        };
        if query.is_empty() || self.chunks.is_empty() || limit == 0 {
            return Ok((Vec::new(), stats));
        }

        let n = self.chunks.len() as f32;
        let avgdl = self.avg_doc_len();
        let mut hits = Vec::new();

        match mode {
            QueryMode::Bm25 | QueryMode::Hybrid { .. } => {
                let q_tokens: Vec<String> = {
                    let mut seen = HashSet::new();
                    tokenize(query)
                        .into_iter()
                        .filter(|t| seen.insert(t.clone()))
                        .collect()
                };
                let mut bm25_map: HashMap<usize, f32> = HashMap::new();
                for qt in &q_tokens {
                    if let Some(plist) = self.postings.get(qt) {
                        let df = plist.len() as f32;
                        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
                        for &(cid, tf) in plist {
                            stats.postings_visited += 1;
                            let idx = cid as usize;
                            let ch = &self.chunks[idx];
                            if !filter.matches(&ch.citation) {
                                continue;
                            }
                            let tf_f = tf as f32;
                            let denom = tf_f + BM25_K1 * (1.0 - BM25_B + BM25_B * (ch.token_len as f32) / avgdl);
                            let sc = idf * (tf_f * (BM25_K1 + 1.0)) / denom;
                            *bm25_map.entry(idx).or_insert(0.0) += sc;
                        }
                    }
                }
                let sem_w = match mode {
                    QueryMode::Hybrid { semantic_weight } if self.semantic_dim > 0 => {
                        semantic_weight.clamp(0.0, 10.0)
                    }
                    _ => 0.0,
                };
                let q_vec = if sem_w > 0.0 {
                    Some(hash_char3_vec(query, self.semantic_dim))
                } else {
                    None
                };

                let max_bm25 = bm25_map.values().copied().fold(0.0f32, f32::max).max(1e-6);
                let cands: Vec<usize> = if q_vec.is_some() {
                    (0..self.chunks.len())
                        .filter(|&i| filter.matches(&self.chunks[i].citation))
                        .collect()
                } else {
                    bm25_map.keys().copied().collect()
                };

                for idx in cands {
                    let ch = &self.chunks[idx];
                    stats.chunks_scored += 1;
                    let bm = bm25_map.get(&idx).copied().unwrap_or(0.0);
                    let sem = match &q_vec {
                        Some(qv) => cosine_i8(qv, &ch.semantic_vec).max(0.0),
                        None => 0.0,
                    };
                    let score = if sem_w > 0.0 {
                        (bm / max_bm25) + sem_w * sem
                    } else {
                        bm
                    };
                    if score <= 0.0 {
                        continue;
                    }
                    let exact = ch.text.contains(query);
                    let match_pos = q_tokens
                        .iter()
                        .filter_map(|t| find_ascii_ci(&ch.text, t))
                        .min()
                        .unwrap_or(0);
                    let snippet = tight_snippet(&ch.text, match_pos, max_snippet_bytes);
                    hits.push(RetrievalHit {
                        score,
                        bm25_score: bm,
                        semantic_score: sem,
                        exact_match: exact,
                        citation: ch.citation.clone(),
                        snippet,
                    });
                }
            }
            QueryMode::Exact | QueryMode::Phrase => {
                let ci = matches!(mode, QueryMode::Phrase);
                for ch in &self.chunks {
                    if !filter.matches(&ch.citation) {
                        continue;
                    }
                    stats.chunks_scored += 1;
                    let pos = if ci {
                        find_ascii_ci(&ch.text, query)
                    } else {
                        ch.text.find(query)
                    };
                    if let Some(p) = pos {
                        let snippet = tight_snippet(&ch.text, p, max_snippet_bytes);
                        hits.push(RetrievalHit {
                            score: 1.0,
                            bm25_score: 0.0,
                            semantic_score: 0.0,
                            exact_match: !ci || ch.text.contains(query),
                            citation: ch.citation.clone(),
                            snippet,
                        });
                    }
                }
            }
            QueryMode::Wildcard | QueryMode::Regex => {
                let pattern = if matches!(mode, QueryMode::Wildcard) {
                    glob_to_regex(query)
                } else {
                    query.to_string()
                };
                let nfa = Nfa::compile(&pattern)?;
                for ch in &self.chunks {
                    if !filter.matches(&ch.citation) {
                        continue;
                    }
                    stats.chunks_scored += 1;
                    let m = nfa.find_all_line(ch.text.as_bytes());
                    if let Some(&(ms, _)) = m.first() {
                        let snippet = tight_snippet(&ch.text, ms, max_snippet_bytes);
                        hits.push(RetrievalHit {
                            score: m.len() as f32,
                            bm25_score: 0.0,
                            semantic_score: 0.0,
                            exact_match: false,
                            citation: ch.citation.clone(),
                            snippet,
                        });
                    }
                }
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.citation.doc_id.cmp(&b.citation.doc_id))
                .then_with(|| a.citation.line.cmp(&b.citation.line))
        });
        hits.truncate(limit);
        stats.snippet_bytes_returned = hits.iter().map(|h| h.snippet.len()).sum();
        Ok((hits, stats))
    }

    /// Serialize to a CRC32C-verified `PSRI\x01` buffer with 100% honest byte accounting.
    pub fn to_bytes(&self, compress_level: u8) -> (Vec<u8>, IndexByteBreakdown) {
        let mut out = Vec::new();
        out.extend_from_slice(PSRI_MAGIC);
        write_varint(&mut out, self.semantic_dim as u64);
        write_varint(&mut out, self.chunks.len() as u64);
        write_varint(&mut out, self.postings.len() as u64);
        let hdr_start = out.len();

        let mut meta_buf = Vec::new();
        let mut sem_buf = Vec::new();
        let mut text_concat = Vec::new();
        for ch in &self.chunks {
            write_str(&mut meta_buf, &ch.citation.doc_id);
            write_str(&mut meta_buf, &ch.citation.revision);
            write_str(&mut meta_buf, &ch.citation.section);
            meta_buf.push(ch.citation.format as u8);
            write_varint(&mut meta_buf, ch.citation.line as u64);
            write_varint(&mut meta_buf, ch.citation.byte_offset as u64);
            write_varint(&mut meta_buf, ch.citation.byte_len as u64);
            write_varint(&mut meta_buf, ch.token_len as u64);
            let tb = ch.text.as_bytes();
            write_varint(&mut meta_buf, tb.len() as u64);
            text_concat.extend_from_slice(tb);
            if self.semantic_dim > 0 {
                for &v in &ch.semantic_vec {
                    sem_buf.push(v as u8);
                }
            }
        }

        let mut terms: Vec<(&String, &Vec<(u32, u16)>)> = self.postings.iter().collect();
        terms.sort_unstable_by_key(|(t, _)| t.as_str());
        let mut post_buf = Vec::new();
        for (term, plist) in terms {
            write_str(&mut post_buf, term);
            write_varint(&mut post_buf, plist.len() as u64);
            let mut prev = 0u32;
            for (i, &(cid, tf)) in plist.iter().enumerate() {
                let d = if i == 0 { cid } else { cid - prev };
                write_varint(&mut post_buf, d as u64);
                write_varint(&mut post_buf, tf as u64);
                prev = cid;
            }
        }

        let text_frame = if text_concat.is_empty() {
            Vec::new()
        } else {
            router::compress(&text_concat, compress_level)
        };
        let meta_frame = if meta_buf.is_empty() {
            Vec::new()
        } else {
            router::compress(&meta_buf, compress_level)
        };
        let post_frame = if post_buf.is_empty() {
            Vec::new()
        } else {
            router::compress(&post_buf, compress_level)
        };

        write_varint(&mut out, meta_frame.len() as u64);
        write_varint(&mut out, post_frame.len() as u64);
        write_varint(&mut out, sem_buf.len() as u64);
        write_varint(&mut out, text_concat.len() as u64);
        write_varint(&mut out, text_frame.len() as u64);
        let header_crc_bytes = out.len() + 4;
        let _ = hdr_start;

        out.extend_from_slice(&meta_frame);
        out.extend_from_slice(&post_frame);
        out.extend_from_slice(&sem_buf);
        out.extend_from_slice(&text_frame);
        let csum = crc32c(&out);
        out.extend_from_slice(&csum.to_le_bytes());

        let breakdown = IndexByteBreakdown {
            total_bytes: out.len(),
            header_crc_bytes,
            doc_meta_bytes: meta_frame.len(),
            posting_bytes: post_frame.len(),
            semantic_bytes: sem_buf.len(),
            chunk_text_compressed_bytes: text_frame.len(),
            num_chunks: self.chunks.len(),
            num_terms: self.postings.len(),
        };
        (out, breakdown)
    }

    pub fn from_bytes(data: &[u8]) -> Result<(Self, IndexByteBreakdown), String> {
        if data.len() < PSRI_MAGIC.len() + 8 || &data[..5] != PSRI_MAGIC {
            return Err("invalid PSRI magic".to_string());
        }
        let body = &data[..data.len() - 4];
        let want_crc = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
        if crc32c(body) != want_crc {
            return Err("PSRI CRC32C mismatch".to_string());
        }
        let mut pos = 5usize;
        let semantic_dim = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "dim".to_string())?;
        let n_chunks = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "nchunks".to_string())?;
        let n_terms = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "nterms".to_string())?;
        let meta_flen = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "mflen".to_string())?;
        let post_flen = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "pflen".to_string())?;
        let sem_len = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "slen".to_string())?;
        let text_raw_len = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "trlen".to_string())?;
        let text_flen = usize::try_from(read_varint(body, &mut pos)?).map_err(|_| "tflen".to_string())?;
        let header_crc_bytes = pos + 4;

        let meta_end = pos.checked_add(meta_flen).filter(|&e| e <= body.len()).ok_or_else(|| "trunc meta".to_string())?;
        let meta_frame = &body[pos..meta_end];
        pos = meta_end;
        let post_end = pos.checked_add(post_flen).filter(|&e| e <= body.len()).ok_or_else(|| "trunc post".to_string())?;
        let post_frame = &body[pos..post_end];
        pos = post_end;
        let sem_end = pos.checked_add(sem_len).filter(|&e| e <= body.len()).ok_or_else(|| "trunc sem".to_string())?;
        let sem_bytes = &body[pos..sem_end];
        pos = sem_end;
        let text_end = pos.checked_add(text_flen).filter(|&e| e == body.len()).ok_or_else(|| "text len mismatch".to_string())?;
        let text_frame = &body[pos..text_end];

        let meta_buf = if meta_frame.is_empty() { Vec::new() } else { router::decompress(meta_frame, DEFAULT_MAX_OUTPUT)? };
        let post_buf = if post_frame.is_empty() { Vec::new() } else { router::decompress(post_frame, DEFAULT_MAX_OUTPUT)? };
        let text_buf = if text_frame.is_empty() { Vec::new() } else { router::decompress(text_frame, DEFAULT_MAX_OUTPUT)? };
        if text_buf.len() != text_raw_len {
            return Err("PSRI text length mismatch".to_string());
        }
        if sem_bytes.len() != n_chunks.saturating_mul(semantic_dim) {
            return Err("PSRI semantic vector size mismatch".to_string());
        }

        let mut mp = 0usize;
        let mut tp = 0usize;
        let mut total_tokens = 0usize;
        let mut chunks = Vec::with_capacity(n_chunks);
        for ci in 0..n_chunks {
            let doc_id = read_str(&meta_buf, &mut mp)?;
            let revision = read_str(&meta_buf, &mut mp)?;
            let section = read_str(&meta_buf, &mut mp)?;
            let format = DocFormat::from_u8(*meta_buf.get(mp).ok_or_else(|| "trunc fmt".to_string())?)?;
            mp += 1;
            let line = usize::try_from(read_varint(&meta_buf, &mut mp)?).map_err(|_| "line".to_string())?;
            let byte_offset = usize::try_from(read_varint(&meta_buf, &mut mp)?).map_err(|_| "boff".to_string())?;
            let byte_len = usize::try_from(read_varint(&meta_buf, &mut mp)?).map_err(|_| "blen".to_string())?;
            let token_len = usize::try_from(read_varint(&meta_buf, &mut mp)?).map_err(|_| "tlen".to_string())?;
            let tbytes_len = usize::try_from(read_varint(&meta_buf, &mut mp)?).map_err(|_| "tblen".to_string())?;
            let te = tp.checked_add(tbytes_len).filter(|&e| e <= text_buf.len()).ok_or_else(|| "trunc text".to_string())?;
            let text = String::from_utf8(text_buf[tp..te].to_vec()).map_err(|_| "invalid utf8".to_string())?;
            tp = te;
            let semantic_vec = if semantic_dim > 0 {
                let s = ci * semantic_dim;
                sem_bytes[s..s + semantic_dim].iter().map(|&b| b as i8).collect()
            } else {
                Vec::new()
            };
            total_tokens += token_len;
            chunks.push(IndexedChunk {
                citation: RetrievalCitation {
                    doc_id,
                    revision,
                    format,
                    section,
                    line,
                    byte_offset,
                    byte_len,
                },
                token_len,
                text,
                semantic_vec,
            });
        }
        if mp != meta_buf.len() || tp != text_buf.len() {
            return Err("PSRI trailing meta/text bytes".to_string());
        }

        let mut pp = 0usize;
        let mut postings = HashMap::with_capacity(n_terms);
        for _ in 0..n_terms {
            let term = read_str(&post_buf, &mut pp)?;
            let plen = usize::try_from(read_varint(&post_buf, &mut pp)?).map_err(|_| "plist len".to_string())?;
            let mut plist = Vec::with_capacity(plen);
            let mut prev = 0u32;
            for i in 0..plen {
                let d = u32::try_from(read_varint(&post_buf, &mut pp)?).map_err(|_| "cid delta".to_string())?;
                let cid = if i == 0 { d } else { prev.checked_add(d).ok_or_else(|| "cid ovf".to_string())? };
                if cid as usize >= n_chunks {
                    return Err("PSRI posting cid out of bounds".to_string());
                }
                let tf = u16::try_from(read_varint(&post_buf, &mut pp)?).map_err(|_| "tf ovf".to_string())?;
                plist.push((cid, tf));
                prev = cid;
            }
            postings.insert(term, plist);
        }
        if pp != post_buf.len() {
            return Err("PSRI trailing posting bytes".to_string());
        }

        let breakdown = IndexByteBreakdown {
            total_bytes: data.len(),
            header_crc_bytes,
            doc_meta_bytes: meta_frame.len(),
            posting_bytes: post_frame.len(),
            semantic_bytes: sem_buf_len_check(sem_bytes.len()),
            chunk_text_compressed_bytes: text_frame.len(),
            num_chunks: n_chunks,
            num_terms: n_terms,
        };
        Ok((
            Self {
                semantic_dim,
                chunks,
                postings,
                total_tokens,
            },
            breakdown,
        ))
    }
}

#[inline]
fn sem_buf_len_check(n: usize) -> usize {
    n
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    write_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String, String> {
    let l = usize::try_from(read_varint(data, pos)?).map_err(|_| "str len".to_string())?;
    let e = pos.checked_add(l).filter(|&e| e <= data.len()).ok_or_else(|| "trunc str".to_string())?;
    let s = String::from_utf8(data[*pos..e].to_vec()).map_err(|_| "invalid utf8".to_string())?;
    *pos = e;
    Ok(s)
}

/// Tokenize text into lowercased alphanumeric tokens (splitting snake_case & camelCase).
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            let is_upper = ch.is_uppercase();
            if is_upper && prev_lower && !cur.is_empty() {
                out.push(core::mem::take(&mut cur));
            }
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
            prev_lower = ch.is_lowercase();
        } else {
            if !cur.is_empty() {
                out.push(core::mem::take(&mut cur));
            }
            prev_lower = false;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn hash_char3_vec(text: &str, dim: usize) -> Vec<i8> {
    let mut acc = vec![0.0f32; dim];
    let lower: Vec<u8> = text.to_lowercase().into_bytes();
    if lower.len() < 3 {
        let h = fnv1a(&lower);
        let sign = if (h & 1) == 0 { 1.0 } else { -1.0 };
        acc[(h as usize) % dim] += sign;
    } else {
        for w in lower.windows(3) {
            let h = fnv1a(w);
            let sign = if (h & 1) == 0 { 1.0 } else { -1.0 };
            acc[(h as usize) % dim] += sign;
        }
    }
    let norm = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-9 {
        return vec![0i8; dim];
    }
    acc.into_iter()
        .map(|x| ((x / norm) * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

fn cosine_i8(a: &[i8], b: &[i8]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0i32;
    let mut na = 0i32;
    let mut nb = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xi = x as i32;
        let yi = y as i32;
        dot += xi * yi;
        na += xi * xi;
        nb += yi * yi;
    }
    if na == 0 || nb == 0 {
        0.0
    } else {
        (dot as f32) / ((na as f32).sqrt() * (nb as f32).sqrt())
    }
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn find_ascii_ci(hay: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    let hb = hay.as_bytes();
    let nb = needle.as_bytes();
    if nb.len() > hb.len() {
        return None;
    }
    (0..=hb.len() - nb.len()).find(|&i| hb[i..i + nb.len()].eq_ignore_ascii_case(nb))
}

fn glob_to_regex(glob: &str) -> String {
    let mut out = String::with_capacity(glob.len() * 2);
    for ch in glob.chars() {
        match ch {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            '.' | '+' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            c => out.push(c),
        }
    }
    out
}

/// Extract a minimal UTF-8-safe snippet centered around `match_pos` capped to `max_bytes`.
fn tight_snippet(text: &str, match_pos: usize, max_bytes: usize) -> String {
    if max_bytes == 0 || text.len() <= max_bytes {
        return text.to_string();
    }
    let half = max_bytes / 2;
    let mut s = match_pos.min(text.len()).saturating_sub(half);
    let mut e = s.saturating_add(max_bytes).min(text.len());
    if e - s < max_bytes {
        s = e.saturating_sub(max_bytes);
    }
    while s > 0 && !text.is_char_boundary(s) {
        s += 1;
    }
    while e > s && !text.is_char_boundary(e) {
        e -= 1;
    }
    text[s..e].to_string()
}
