#![forbid(unsafe_code)]

//! Format-aware, 100% byte-exact lossless compressed document container (`PSDC\x01`).
//!
//! Preserves original bytes **verbatim** inside a CRC32C-verified `PZS\x07` frame while extracting
//! searchable structured text spans with exact citations:
//! - Text-native formats (`CSV`/`TSV`, `JSON`/`JSONL`, `HTML`/`XML`, `SourceCode`, `mbox`/`EML`):
//!   original bytes stored ONCE; compact citation spans point into original offsets (zero duplication!).
//! - Binary/container formats (`SQLite`, `ZIP`, `DOCX`, `XLSX`, `PPTX`, `TAR`, nested archives, `PDF`):
//!   original container preserved byte-for-byte in `PZS\x07` + searchable compressed text projection!
//! - Pure-Rust RFC 1951 DEFLATE inflate + RFC 1950 zlib + CRC-32 + Adler-32 + ZIP + ustar TAR +
//!   SQLite B-tree reader + PDF stream/text extractor. Zero external crates, `#![forbid(unsafe_code)]`.

use std::collections::{HashMap, HashSet};

use prism_lzx::v7::checksum::crc32c;
use prism_lzx::v7::frame::{read_varint, write_varint, DEFAULT_MAX_OUTPUT};
use prism_lzx::v7::router;

pub const PSDC_MAGIC: &[u8; 5] = b"PSDC\x01";
const MAX_ARCHIVE_DEPTH: usize = 4;
const MAX_MEMBER_EXPAND: usize = 64 * 1024 * 1024;
const MAX_PDF_STREAM_EXPAND: usize = 32 * 1024 * 1024;
const MAX_SQLITE_PAGES: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DocFormat {
    PlainText = 0,
    Csv = 1,
    Tsv = 2,
    Json = 3,
    Jsonl = 4,
    Html = 5,
    Xml = 6,
    SourceCode = 7,
    Sqlite = 8,
    Mbox = 9,
    Eml = 10,
    Zip = 11,
    Docx = 12,
    Xlsx = 13,
    Pptx = 14,
    Tar = 15,
    Pdf = 16,
    Binary = 17,
}

impl DocFormat {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        Ok(match v {
            0 => Self::PlainText,
            1 => Self::Csv,
            2 => Self::Tsv,
            3 => Self::Json,
            4 => Self::Jsonl,
            5 => Self::Html,
            6 => Self::Xml,
            7 => Self::SourceCode,
            8 => Self::Sqlite,
            9 => Self::Mbox,
            10 => Self::Eml,
            11 => Self::Zip,
            12 => Self::Docx,
            13 => Self::Xlsx,
            14 => Self::Pptx,
            15 => Self::Tar,
            16 => Self::Pdf,
            17 => Self::Binary,
            _ => return Err(format!("unknown DocFormat {v}")),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::PlainText => "text",
            Self::Csv => "csv",
            Self::Tsv => "tsv",
            Self::Json => "json",
            Self::Jsonl => "jsonl",
            Self::Html => "html",
            Self::Xml => "xml",
            Self::SourceCode => "code",
            Self::Sqlite => "sqlite",
            Self::Mbox => "mbox",
            Self::Eml => "eml",
            Self::Zip => "zip",
            Self::Docx => "docx",
            Self::Xlsx => "xlsx",
            Self::Pptx => "pptx",
            Self::Tar => "tar",
            Self::Pdf => "pdf",
            Self::Binary => "binary",
        }
    }

    /// Detect format strictly from content and optional extension hint.
    pub fn detect(data: &[u8], hint_name: Option<&str>) -> Self {
        if data.starts_with(b"SQLite format 3\0") {
            return Self::Sqlite;
        }
        if data.starts_with(b"%PDF-") {
            return Self::Pdf;
        }
        if data.starts_with(b"PK\x03\x04") || data.starts_with(b"PK\x05\x06") {
            if let Some(name) = hint_name {
                let lower = name.to_ascii_lowercase();
                if lower.ends_with(".docx") { return Self::Docx; }
                if lower.ends_with(".xlsx") { return Self::Xlsx; }
                if lower.ends_with(".pptx") { return Self::Pptx; }
            }
            if let Ok(members) = list_zip_names(data) {
                if members.iter().any(|n| n == "word/document.xml") { return Self::Docx; }
                if members.iter().any(|n| n == "xl/workbook.xml") { return Self::Xlsx; }
                if members.iter().any(|n| n.starts_with("ppt/slides/slide")) { return Self::Pptx; }
            }
            return Self::Zip;
        }
        if data.len() >= 265 && &data[257..262] == b"ustar" {
            return Self::Tar;
        }
        let ext = hint_name
            .and_then(|n| n.rsplit('.').next())
            .map(|e| e.to_ascii_lowercase());
        if let Some(e) = ext.as_deref() {
            match e {
                "csv" => return Self::Csv,
                "tsv" => return Self::Tsv,
                "json" => return Self::Json,
                "jsonl" | "ndjson" => return Self::Jsonl,
                "html" | "htm" => return Self::Html,
                "xml" | "svg" => return Self::Xml,
                "mbox" => return Self::Mbox,
                "eml" => return Self::Eml,
                "rs" | "py" | "js" | "ts" | "tsx" | "go" | "c" | "h" | "cpp" | "java" | "sql" => {
                    return Self::SourceCode
                }
                _ => {}
            }
        }
        if data.starts_with(b"From ") && data.windows(6).take(512).any(|w| w == b"\nDate:" || w == b"\nFrom:") {
            return Self::Mbox;
        }
        let head = &data[..data.len().min(512)];
        if head.windows(6).any(|w| w.eq_ignore_ascii_case(b"<html") || w.eq_ignore_ascii_case(b"<!doct")) {
            return Self::Html;
        }
        if head.starts_with(b"<?xml") || (head.starts_with(b"<") && head.contains(&b'>')) {
            return Self::Xml;
        }
        if data.contains(&0) {
            return Self::Binary;
        }
        if head.starts_with(b"{") && data.split(|&b| b == b'\n').filter(|l| !l.is_empty()).take(4).all(|l| l.starts_with(b"{")) && data.contains(&b'\n') {
            return Self::Jsonl;
        }
        if head.starts_with(b"{") || head.starts_with(b"[") {
            return Self::Json;
        }
        if head.windows(5).any(|w| w == b"\nfn " || w == b"def " || w == b"class" || w == b"func ") {
            return Self::SourceCode;
        }
        if head.windows(5).any(|w| w == b"From:") && head.windows(8).any(|w| w == b"Subject:") {
            return Self::Eml;
        }
        if let Some(first) = data.split(|&b| b == b'\n').next() {
            let commas = first.iter().filter(|&&b| b == b',').count();
            let tabs = first.iter().filter(|&&b| b == b'\t').count();
            if commas >= 2 && data.contains(&b'\n') { return Self::Csv; }
            if tabs >= 2 && data.contains(&b'\n') { return Self::Tsv; }
        }
        Self::PlainText
    }

    pub fn is_text_native(self) -> bool {
        matches!(
            self,
            Self::PlainText
                | Self::Csv
                | Self::Tsv
                | Self::Json
                | Self::Jsonl
                | Self::Html
                | Self::Xml
                | Self::SourceCode
                | Self::Mbox
                | Self::Eml
        )
    }
}

/// Exact structural citation pointing into a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Citation {
    pub section: String,
    pub line: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// One searchable extracted text span with citation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedSpan {
    pub citation: Citation,
    pub text: String,
}

/// Lossless `PSDC\x01` container holding original bytes verbatim + searchable projection.
#[derive(Debug, Clone)]
pub struct PrismDocument {
    pub format: DocFormat,
    pub raw_len: usize,
    pub raw_crc32c: u32,
    original_frame: Vec<u8>,
    /// Empty for text-native formats (projection reuses original bytes with zero duplication!).
    projection_frame: Vec<u8>,
    projection_len: usize,
    projection_crc32c: u32,
    pub citations: Vec<Citation>,
    pub total_bytes: usize,
}

impl PrismDocument {
    /// Pack arbitrary document bytes into a byte-exact CRC32C-verified `PSDC\x01` container.
    pub fn pack(data: &[u8], hint_name: Option<&str>, level: u8) -> (Vec<u8>, DocFormat) {
        let format = DocFormat::detect(data, hint_name);
        let raw_crc = crc32c(data);
        let orig_frame = router::compress(data, level);
        let (spans, proj_bytes) = if format.is_text_native() {
            let sp = extract_text_native_spans(data, format);
            let cits: Vec<Citation> = sp.into_iter().map(|s| s.citation).collect();
            (cits, Vec::new())
        } else {
            let extracted = extract_spans(data, format, hint_name);
            let mut proj = Vec::new();
            let mut cits = Vec::with_capacity(extracted.len());
            for sp in extracted {
                let off = proj.len();
                let b = sp.text.as_bytes();
                proj.extend_from_slice(b);
                if !proj.ends_with(b"\n") {
                    proj.push(b'\n');
                }
                cits.push(Citation {
                    section: sp.citation.section,
                    line: sp.citation.line,
                    byte_offset: off,
                    byte_len: b.len(),
                });
            }
            (cits, proj)
        };
        let proj_crc = crc32c(&proj_bytes);
        let proj_frame = if proj_bytes.is_empty() {
            Vec::new()
        } else {
            router::compress(&proj_bytes, level)
        };

        let mut out = Vec::with_capacity(orig_frame.len() + proj_frame.len() + spans.len() * 24 + 64);
        out.extend_from_slice(PSDC_MAGIC);
        out.push(format as u8);
        write_varint(&mut out, data.len() as u64);
        out.extend_from_slice(&raw_crc.to_le_bytes());
        write_varint(&mut out, orig_frame.len() as u64);
        write_varint(&mut out, proj_bytes.len() as u64);
        out.extend_from_slice(&proj_crc.to_le_bytes());
        write_varint(&mut out, proj_frame.len() as u64);
        write_varint(&mut out, spans.len() as u64);
        for c in &spans {
            let sb = c.section.as_bytes();
            write_varint(&mut out, sb.len() as u64);
            out.extend_from_slice(sb);
            write_varint(&mut out, c.line as u64);
            write_varint(&mut out, c.byte_offset as u64);
            write_varint(&mut out, c.byte_len as u64);
        }
        let hdr_crc = crc32c(&out);
        out.extend_from_slice(&hdr_crc.to_le_bytes());
        out.extend_from_slice(&orig_frame);
        out.extend_from_slice(&proj_frame);
        (out, format)
    }

    pub fn open(data: &[u8]) -> Result<Self, String> {
        if data.len() < PSDC_MAGIC.len() + 12 || &data[..5] != PSDC_MAGIC {
            return Err("invalid PSDC magic".to_string());
        }
        let mut pos = 5usize;
        let format = DocFormat::from_u8(data[pos])?;
        pos += 1;
        let raw_len = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSDC raw_len overflow".to_string())?;
        let raw_crc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSDC raw_crc".to_string())?;
        let raw_crc32c = u32::from_le_bytes(data[pos..raw_crc_end].try_into().unwrap());
        pos = raw_crc_end;
        let orig_flen = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSDC orig_flen overflow".to_string())?;
        let projection_len = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSDC proj_len overflow".to_string())?;
        let proj_crc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSDC proj_crc".to_string())?;
        let projection_crc32c = u32::from_le_bytes(data[pos..proj_crc_end].try_into().unwrap());
        pos = proj_crc_end;
        let proj_flen = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSDC proj_flen overflow".to_string())?;
        let n_cits = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "PSDC n_cits overflow".to_string())?;
        let mut citations = Vec::with_capacity(n_cits.min(1024));
        for _ in 0..n_cits {
            let sl = usize::try_from(read_varint(data, &mut pos)?)
                .map_err(|_| "PSDC section len".to_string())?;
            let se = pos
                .checked_add(sl)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| "truncated PSDC section".to_string())?;
            let section = String::from_utf8_lossy(&data[pos..se]).into_owned();
            pos = se;
            let line = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "PSDC line".to_string())?;
            let byte_offset = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "PSDC boff".to_string())?;
            let byte_len = usize::try_from(read_varint(data, &mut pos)?).map_err(|_| "PSDC blen".to_string())?;
            citations.push(Citation {
                section,
                line,
                byte_offset,
                byte_len,
            });
        }
        let hcrc_end = pos
            .checked_add(4)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSDC hdr_crc".to_string())?;
        let want_hcrc = u32::from_le_bytes(data[pos..hcrc_end].try_into().unwrap());
        if crc32c(&data[..pos]) != want_hcrc {
            return Err("PSDC header CRC32C mismatch".to_string());
        }
        pos = hcrc_end;
        let orig_end = pos
            .checked_add(orig_flen)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "truncated PSDC original frame".to_string())?;
        let original_frame = data[pos..orig_end].to_vec();
        pos = orig_end;
        let proj_end = pos
            .checked_add(proj_flen)
            .filter(|&e| e == data.len())
            .ok_or_else(|| "PSDC projection frame length mismatch".to_string())?;
        let projection_frame = data[pos..proj_end].to_vec();
        Ok(Self {
            format,
            raw_len,
            raw_crc32c,
            original_frame,
            projection_frame,
            projection_len,
            projection_crc32c,
            citations,
            total_bytes: data.len(),
        })
    }

    /// 100% byte-for-byte original document recovery (CRC32C-verified!).
    pub fn restore_original(&self) -> Result<Vec<u8>, String> {
        let bytes = router::decompress(&self.original_frame, DEFAULT_MAX_OUTPUT)?;
        if bytes.len() != self.raw_len {
            return Err("PSDC restored length mismatch".to_string());
        }
        if crc32c(&bytes) != self.raw_crc32c {
            return Err("PSDC original content CRC32C mismatch".to_string());
        }
        Ok(bytes)
    }

    /// Decompress the searchable extracted text projection (zero duplication for text-native formats!).
    pub fn extracted_spans(&self) -> Result<Vec<ExtractedSpan>, String> {
        let src = if self.format.is_text_native() && self.projection_frame.is_empty() {
            self.restore_original()?
        } else if self.projection_frame.is_empty() {
            Vec::new()
        } else {
            let p = router::decompress(&self.projection_frame, DEFAULT_MAX_OUTPUT)?;
            if p.len() != self.projection_len || crc32c(&p) != self.projection_crc32c {
                return Err("PSDC projection CRC32C/length mismatch".to_string());
            }
            p
        };
        let mut out = Vec::with_capacity(self.citations.len());
        for c in &self.citations {
            let end = c.byte_offset.saturating_add(c.byte_len).min(src.len());
            if c.byte_offset <= end {
                let raw_s = String::from_utf8_lossy(&src[c.byte_offset..end]);
                let text = if self.format.is_text_native()
                    && self.projection_frame.is_empty()
                    && matches!(self.format, DocFormat::Html | DocFormat::Xml)
                {
                    decode_xml_entities(&raw_s)
                } else {
                    raw_s.into_owned()
                };
                out.push(ExtractedSpan {
                    citation: c.clone(),
                    text,
                });
            }
        }
        Ok(out)
    }
}

/// Extract structured searchable spans with citations for any supported format.
pub fn extract_spans(data: &[u8], format: DocFormat, hint_name: Option<&str>) -> Vec<ExtractedSpan> {
    extract_spans_depth(data, format, hint_name, 0)
}

fn extract_spans_depth(
    data: &[u8],
    format: DocFormat,
    hint_name: Option<&str>,
    depth: usize,
) -> Vec<ExtractedSpan> {
    if format.is_text_native() {
        return extract_text_native_spans(data, format);
    }
    match format {
        DocFormat::Sqlite => extract_sqlite_spans(data),
        DocFormat::Zip => extract_zip_spans(data, depth),
        DocFormat::Docx => extract_docx_spans(data),
        DocFormat::Xlsx => extract_xlsx_spans(data),
        DocFormat::Pptx => extract_pptx_spans(data),
        DocFormat::Tar => extract_tar_spans(data, depth),
        DocFormat::Pdf => extract_pdf_spans(data),
        DocFormat::Binary => Vec::new(),
        _ => {
            let _ = hint_name;
            Vec::new()
        }
    }
}

// ---------- Text-native extractors ----------

fn extract_text_native_spans(data: &[u8], format: DocFormat) -> Vec<ExtractedSpan> {
    match format {
        DocFormat::Csv | DocFormat::Tsv => extract_table_spans(data, if format == DocFormat::Csv { "csv" } else { "tsv" }),
        DocFormat::Json => extract_json_spans(data),
        DocFormat::Jsonl => extract_table_spans(data, "jsonl"),
        DocFormat::Html | DocFormat::Xml => extract_markup_spans(data, format == DocFormat::Html),
        DocFormat::SourceCode => extract_code_spans(data),
        DocFormat::Mbox => extract_mbox_spans(data),
        DocFormat::Eml => extract_eml_spans(data, 0, 0, 1),
        _ => extract_line_chunks(data, "text"),
    }
}

fn extract_line_chunks(data: &[u8], prefix: &str) -> Vec<ExtractedSpan> {
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut line = 1usize;
    for chunk in data.split_inclusive(|&b| b == b'\n') {
        let trimmed = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        let trimmed = trimmed.strip_suffix(b"\r").unwrap_or(trimmed);
        if !trimmed.is_empty() {
            out.push(ExtractedSpan {
                citation: Citation {
                    section: format!("{prefix}:L{line}"),
                    line,
                    byte_offset: off,
                    byte_len: trimmed.len(),
                },
                text: String::from_utf8_lossy(trimmed).into_owned(),
            });
        }
        off += chunk.len();
        line += 1;
    }
    out
}

fn extract_table_spans(data: &[u8], label: &str) -> Vec<ExtractedSpan> {
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut line = 1usize;
    for chunk in data.split_inclusive(|&b| b == b'\n') {
        let tr = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        let tr = tr.strip_suffix(b"\r").unwrap_or(tr);
        if !tr.is_empty() {
            let sec = if line == 1 && label != "jsonl" {
                format!("{label}:header")
            } else {
                format!("{label}:row={}", if label == "jsonl" { line } else { line - 1 })
            };
            out.push(ExtractedSpan {
                citation: Citation {
                    section: sec,
                    line,
                    byte_offset: off,
                    byte_len: tr.len(),
                },
                text: String::from_utf8_lossy(tr).into_owned(),
            });
        }
        off += chunk.len();
        line += 1;
    }
    out
}

fn extract_json_spans(data: &[u8]) -> Vec<ExtractedSpan> {
    // Preserve exact byte offsets per non-empty line/key block.
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut line = 1usize;
    for chunk in data.split_inclusive(|&b| b == b'\n') {
        let tr = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        let tr = tr.strip_suffix(b"\r").unwrap_or(tr);
        if let Some(s) = std::str::from_utf8(tr).ok() {
            let st = s.trim();
            if !st.is_empty() && st != "{" && st != "}" && st != "[" && st != "]" && st != "}," {
                let lead = s.len() - s.trim_start().len();
                let key = if let Some(q1) = st.find('"') {
                    st[q1 + 1..].find('"').map(|q2| &st[q1 + 1..q1 + 1 + q2]).unwrap_or("value")
                } else {
                    "value"
                };
                out.push(ExtractedSpan {
                    citation: Citation {
                        section: format!("json:{key}"),
                        line,
                        byte_offset: off + lead,
                        byte_len: st.len(),
                    },
                    text: st.to_string(),
                });
            }
        }
        off += chunk.len();
        line += 1;
    }
    if out.is_empty() && !data.is_empty() {
        out.push(ExtractedSpan {
            citation: Citation {
                section: "json:root".to_string(),
                line: 1,
                byte_offset: 0,
                byte_len: data.len(),
            },
            text: String::from_utf8_lossy(data).into_owned(),
        });
    }
    out
}

fn decode_xml_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let ent = &after[..semi];
            let rep = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                e if e.starts_with("#x") || e.starts_with("#X") => {
                    u32::from_str_radix(&e[2..], 16).ok().and_then(char::from_u32)
                }
                e if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = rep {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn extract_markup_spans(data: &[u8], is_html: bool) -> Vec<ExtractedSpan> {
    let label = if is_html { "html" } else { "xml" };
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut cur_tag = "root".to_string();
    let mut skip_until_end: Option<&[u8]> = None;

    while i < data.len() {
        if let Some(end_tag) = skip_until_end {
            if data[i] == b'\n' { line += 1; }
            if data[i..].len() >= end_tag.len() && data[i..i + end_tag.len()].eq_ignore_ascii_case(end_tag) {
                i += end_tag.len();
                skip_until_end = None;
            } else {
                i += 1;
            }
            continue;
        }
        if data[i] == b'<' {
            let ts = i + 1;
            if let Some(rel) = data[ts..].iter().position(|&b| b == b'>') {
                let tag_raw = &data[ts..ts + rel];
                for &b in &data[i..ts + rel + 1] {
                    if b == b'\n' { line += 1; }
                }
                let tag_s = String::from_utf8_lossy(tag_raw);
                let name = tag_s
                    .trim_start()
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("");
                if is_html && name.eq_ignore_ascii_case("script") {
                    skip_until_end = Some(b"</script>");
                } else if is_html && name.eq_ignore_ascii_case("style") {
                    skip_until_end = Some(b"</style>");
                } else if !name.is_empty() && !name.starts_with('/') && !name.starts_with('!') && !name.starts_with('?') {
                    cur_tag = name.to_string();
                }
                i = ts + rel + 1;
                continue;
            }
        }
        let start = i;
        let start_line = line;
        while i < data.len() && data[i] != b'<' {
            if data[i] == b'\n' { line += 1; }
            i += 1;
        }
        let raw = &data[start..i];
        let s = String::from_utf8_lossy(raw);
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            let lead = s.len() - s.trim_start().len();
            out.push(ExtractedSpan {
                citation: Citation {
                    section: format!("{label}:{cur_tag}"),
                    line: start_line,
                    byte_offset: start + lead,
                    byte_len: trimmed.len(),
                },
                text: decode_xml_entities(trimmed),
            });
        }
    }
    out
}

fn extract_code_spans(data: &[u8]) -> Vec<ExtractedSpan> {
    let mut out = Vec::new();
    let mut off = 0usize;
    let mut line = 1usize;
    let mut cur_symbol = "module".to_string();
    for chunk in data.split_inclusive(|&b| b == b'\n') {
        let tr = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        let tr = tr.strip_suffix(b"\r").unwrap_or(tr);
        if let Ok(s) = std::str::from_utf8(tr) {
            let t = s.trim_start();
            for kw in ["pub fn ", "fn ", "pub struct ", "struct ", "pub enum ", "enum ", "impl ", "def ", "class ", "func ", "function "] {
                if let Some(rest) = t.strip_prefix(kw) {
                    let sym: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
                        .collect();
                    if !sym.is_empty() {
                        cur_symbol = sym;
                        break;
                    }
                }
            }
            if !t.is_empty() {
                out.push(ExtractedSpan {
                    citation: Citation {
                        section: format!("code:{cur_symbol}"),
                        line,
                        byte_offset: off,
                        byte_len: tr.len(),
                    },
                    text: s.to_string(),
                });
            }
        }
        off += chunk.len();
        line += 1;
    }
    out
}

fn extract_mbox_spans(data: &[u8]) -> Vec<ExtractedSpan> {
    let mut out = Vec::new();
    let mut msg_idx = 0usize;
    let mut msg_start = 0usize;
    let mut line = 1usize;
    let mut msg_line = 1usize;
    let mut off = 0usize;
    let mut first = true;
    for chunk in data.split_inclusive(|&b| b == b'\n') {
        if !first && chunk.starts_with(b"From ") {
            out.extend(extract_eml_spans(&data[msg_start..off], msg_idx, msg_start, msg_line));
            msg_idx += 1;
            msg_start = off;
            msg_line = line;
        }
        first = false;
        off += chunk.len();
        line += 1;
    }
    if msg_start < data.len() {
        out.extend(extract_eml_spans(&data[msg_start..], msg_idx, msg_start, msg_line));
    }
    out
}

fn extract_eml_spans(data: &[u8], msg_idx: usize, base_off: usize, base_line: usize) -> Vec<ExtractedSpan> {
    let mut out = Vec::new();
    let mut subject = String::from("(no-subject)");
    let mut off = 0usize;
    let mut line = base_line;
    let mut in_body = false;

    for chunk in data.split_inclusive(|&b| b == b'\n') {
        let tr = chunk.strip_suffix(b"\n").unwrap_or(chunk);
        let tr = tr.strip_suffix(b"\r").unwrap_or(tr);
        if !in_body {
            if tr.is_empty() {
                in_body = true;
            } else {
                let s = String::from_utf8_lossy(tr);
                if let Some(rest) = s.strip_prefix("Subject:").or_else(|| s.strip_prefix("subject:")) {
                    subject = rest.trim().to_string();
                }
                if !s.starts_with("From ") {
                    out.push(ExtractedSpan {
                        citation: Citation {
                            section: format!("msg:{msg_idx}:header:{subject}"),
                            line,
                            byte_offset: base_off + off,
                            byte_len: tr.len(),
                        },
                        text: s.into_owned(),
                    });
                }
            }
        } else if !tr.is_empty() {
            out.push(ExtractedSpan {
                citation: Citation {
                    section: format!("msg:{msg_idx}:body:{subject}"),
                    line,
                    byte_offset: base_off + off,
                    byte_len: tr.len(),
                },
                text: String::from_utf8_lossy(tr).into_owned(),
            });
        }
        off += chunk.len();
        line += 1;
    }
    out
}

// ---------- Pure-Rust RFC 1951 DEFLATE Inflate + RFC 1950 Zlib + CRC32 + Adler32 ----------

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, buf: 0, bits: 0 }
    }

    fn fill(&mut self, need: u32) {
        while self.bits < need && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    fn read(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bits < n {
            return Err("deflate unexpected EOF".to_string());
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }
}

struct HuffTable {
    max_bits: u32,
    counts: [u16; 16],
    syms: Vec<u16>,
}

impl HuffTable {
    fn build(lens: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &l in lens {
            if l > 15 {
                return Err("deflate code length > 15".to_string());
            }
            if l > 0 {
                counts[l as usize] += 1;
                max_bits = max_bits.max(l as u32);
            }
        }
        let mut offs = [0u16; 16];
        let mut sum = 0u16;
        for i in 1..=15 {
            offs[i] = sum;
            sum += counts[i];
        }
        let mut syms = vec![0u16; sum as usize];
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                syms[idx] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { max_bits, counts, syms })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if self.max_bits == 0 {
            return Err("deflate empty Huffman table".to_string());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_bits as usize {
            code |= br.read(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.syms[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("deflate invalid Huffman code".to_string())
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Pure-Rust RFC 1951 DEFLATE decompressor with strict output cap (zip-bomb safe).
pub fn inflate_raw(input: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut br = BitReader::new(input);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read(1)?;
        let btype = br.read(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read(16)? as usize;
                let nlen = br.read(16)? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return Err("deflate stored block length mismatch".to_string());
                }
                if out.len().saturating_add(len) > max_out {
                    return Err("deflate output exceeds limit".to_string());
                }
                for _ in 0..len {
                    out.push(br.read(8)? as u8);
                }
            }
            1 | 2 => {
                let (litlen, dist) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    for i in 0..=143 { ll[i] = 8; }
                    for i in 144..=255 { ll[i] = 9; }
                    for i in 256..=279 { ll[i] = 7; }
                    for i in 280..=287 { ll[i] = 8; }
                    let dl = [5u8; 32];
                    (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
                } else {
                    let hlit = br.read(5)? as usize + 257;
                    let hdist = br.read(5)? as usize + 1;
                    let hclen = br.read(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("deflate dynamic header out of range".to_string());
                    }
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[CL_ORDER[i]] = br.read(3)? as u8;
                    }
                    let cl_tab = HuffTable::build(&cl)?;
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut idx = 0usize;
                    while idx < lens.len() {
                        let sym = cl_tab.decode(&mut br)?;
                        match sym {
                            0..=15 => {
                                lens[idx] = sym as u8;
                                idx += 1;
                            }
                            16 => {
                                if idx == 0 { return Err("deflate bad repeat".to_string()); }
                                let rep = br.read(2)? as usize + 3;
                                let prev = lens[idx - 1];
                                if idx + rep > lens.len() { return Err("deflate rep overflow".to_string()); }
                                lens[idx..idx + rep].fill(prev);
                                idx += rep;
                            }
                            17 => {
                                let rep = br.read(3)? as usize + 3;
                                if idx + rep > lens.len() { return Err("deflate zero rep overflow".to_string()); }
                                idx += rep;
                            }
                            18 => {
                                let rep = br.read(7)? as usize + 11;
                                if idx + rep > lens.len() { return Err("deflate zero rep2 overflow".to_string()); }
                                idx += rep;
                            }
                            _ => return Err("deflate invalid cl symbol".to_string()),
                        }
                    }
                    (HuffTable::build(&lens[..hlit])?, HuffTable::build(&lens[hlit..])?)
                };
                loop {
                    let sym = litlen.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err("deflate output exceeds limit".to_string());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] as usize + br.read(LEN_EXT[li] as u32)? as usize;
                        let ds = dist.decode(&mut br)? as usize;
                        if ds >= 30 {
                            return Err("deflate invalid distance symbol".to_string());
                        }
                        let distance = DIST_BASE[ds] as usize + br.read(DIST_EXT[ds] as u32)? as usize;
                        if distance == 0 || distance > out.len() {
                            return Err("deflate distance out of range".to_string());
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err("deflate output exceeds limit".to_string());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - distance];
                            out.push(b);
                        }
                    } else {
                        return Err("deflate invalid litlen symbol".to_string());
                    }
                }
            }
            _ => return Err("deflate invalid block type".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Pure-Rust RFC 1950 zlib decompressor (verifies header FCHECK + trailing Adler-32).
pub fn inflate_zlib(input: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if input.len() < 6 {
        return Err("truncated zlib stream".to_string());
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8) | flg as u16) % 31 != 0 {
        return Err("invalid zlib header".to_string());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if input.len() < start + 4 {
        return Err("truncated zlib body".to_string());
    }
    let out = inflate_raw(&input[start..input.len() - 4], max_out)?;
    let want = u32::from_be_bytes(input[input.len() - 4..].try_into().unwrap());
    let got = adler32(&out);
    if got != want {
        return Err(format!("zlib Adler-32 mismatch (want 0x{want:08x}, got 0x{got:08x})"));
    }
    Ok(out)
}

// ---------- ZIP / OOXML (.docx, .xlsx, .pptx) / TAR / Nested archives ----------

struct ZipMember {
    name: String,
    data: Vec<u8>,
}

fn find_eocd(data: &[u8]) -> Option<usize> {
    if data.len() < 22 {
        return None;
    }
    let lo = data.len().saturating_sub(65_557);
    let mut i = data.len() - 22;
    loop {
        if &data[i..i + 4] == b"PK\x05\x06" {
            return Some(i);
        }
        if i == lo {
            return None;
        }
        i -= 1;
    }
}

fn list_zip_names(data: &[u8]) -> Result<Vec<String>, String> {
    let eocd = find_eocd(data).ok_or_else(|| "missing zip EOCD".to_string())?;
    let count = u16::from_le_bytes([data[eocd + 10], data[eocd + 11]]) as usize;
    let mut pos = u32::from_le_bytes(data[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
    let mut names = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        if pos + 46 > data.len() || &data[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let nlen = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
        let xlen = u16::from_le_bytes([data[pos + 30], data[pos + 31]]) as usize;
        let clen = u16::from_le_bytes([data[pos + 32], data[pos + 33]]) as usize;
        let ns = pos + 46;
        if ns + nlen > data.len() { break; }
        names.push(String::from_utf8_lossy(&data[ns..ns + nlen]).into_owned());
        pos = ns + nlen + xlen + clen;
    }
    Ok(names)
}

fn read_zip_members(data: &[u8]) -> Result<Vec<ZipMember>, String> {
    let eocd = find_eocd(data).ok_or_else(|| "missing zip EOCD".to_string())?;
    let count = u16::from_le_bytes([data[eocd + 10], data[eocd + 11]]) as usize;
    let mut pos = u32::from_le_bytes(data[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
    let mut out = Vec::new();
    for _ in 0..count {
        if pos + 46 > data.len() || &data[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
        let want_crc = u32::from_le_bytes(data[pos + 16..pos + 20].try_into().unwrap());
        let csize = u32::from_le_bytes(data[pos + 20..pos + 24].try_into().unwrap()) as usize;
        let usize_exp = u32::from_le_bytes(data[pos + 24..pos + 28].try_into().unwrap()) as usize;
        let nlen = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
        let xlen = u16::from_le_bytes([data[pos + 30], data[pos + 31]]) as usize;
        let clen = u16::from_le_bytes([data[pos + 32], data[pos + 33]]) as usize;
        let lhoff = u32::from_le_bytes(data[pos + 42..pos + 46].try_into().unwrap()) as usize;
        let ns = pos + 46;
        if ns + nlen > data.len() { break; }
        let name = String::from_utf8_lossy(&data[ns..ns + nlen]).into_owned();
        pos = ns + nlen + xlen + clen;

        if name.ends_with('/') || usize_exp > MAX_MEMBER_EXPAND {
            continue;
        }
        if lhoff + 30 > data.len() || &data[lhoff..lhoff + 4] != b"PK\x03\x04" {
            continue;
        }
        let lh_nlen = u16::from_le_bytes([data[lhoff + 26], data[lhoff + 27]]) as usize;
        let lh_xlen = u16::from_le_bytes([data[lhoff + 28], data[lhoff + 29]]) as usize;
        let ds = lhoff + 30 + lh_nlen + lh_xlen;
        if ds + csize > data.len() {
            continue;
        }
        let comp = &data[ds..ds + csize];
        let payload = match method {
            0 => comp.to_vec(),
            8 => match inflate_raw(comp, MAX_MEMBER_EXPAND.min(usize_exp.saturating_add(4096))) {
                Ok(v) => v,
                Err(_) => continue,
            },
            _ => continue,
        };
        if crc32_ieee(&payload) != want_crc {
            continue;
        }
        out.push(ZipMember { name, data: payload });
    }
    Ok(out)
}

fn extract_zip_spans(data: &[u8], depth: usize) -> Vec<ExtractedSpan> {
    if depth >= MAX_ARCHIVE_DEPTH {
        return Vec::new();
    }
    let Ok(members) = read_zip_members(data) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for m in members {
        let fmt = DocFormat::detect(&m.data, Some(&m.name));
        let sub = extract_spans_depth(&m.data, fmt, Some(&m.name), depth + 1);
        for mut sp in sub {
            sp.citation.section = format!("zip:{}/{}", m.name, sp.citation.section);
            out.push(sp);
        }
    }
    out
}

fn extract_tar_spans(data: &[u8], depth: usize) -> Vec<ExtractedSpan> {
    if depth >= MAX_ARCHIVE_DEPTH {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 512 <= data.len() {
        let hdr = &data[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = String::from_utf8_lossy(&hdr[..name_end]).into_owned();
        let sz_s = String::from_utf8_lossy(&hdr[124..136]);
        let sz_clean = sz_s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
        let size = usize::from_str_radix(sz_clean, 8).unwrap_or(0);
        let typeflag = hdr[156];
        let body_s = pos + 512;
        let body_e = body_s.saturating_add(size).min(data.len());
        if (typeflag == b'0' || typeflag == 0) && size > 0 && size <= MAX_MEMBER_EXPAND {
            let member = &data[body_s..body_e];
            let fmt = DocFormat::detect(member, Some(&name));
            for mut sp in extract_spans_depth(member, fmt, Some(&name), depth + 1) {
                sp.citation.section = format!("tar:{name}/{}", sp.citation.section);
                out.push(sp);
            }
        }
        pos = body_s + size.div_ceil(512) * 512;
    }
    out
}

fn collect_xml_tag_texts(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find(&open) {
        let after = &rest[pos + open.len()..];
        let Some(gt) = after.find('>') else { break };
        if after[..gt].ends_with('/') {
            rest = &after[gt + 1..];
            continue;
        }
        let inner_start = &after[gt + 1..];
        let Some(end) = inner_start.find(&close) else { break };
        out.push(decode_xml_entities(&inner_start[..end]));
        rest = &inner_start[end + close.len()..];
    }
    out
}

fn extract_docx_spans(data: &[u8]) -> Vec<ExtractedSpan> {
    let Ok(members) = read_zip_members(data) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for m in members {
        if m.name == "word/document.xml"
            || (m.name.starts_with("word/header") && m.name.ends_with(".xml"))
            || (m.name.starts_with("word/footer") && m.name.ends_with(".xml"))
        {
            let xml = String::from_utf8_lossy(&m.data);
            let paras = collect_xml_tag_texts(&xml, "w:p");
            for (pi, pxml) in paras.iter().enumerate() {
                let runs = collect_xml_tag_texts(pxml, "w:t");
                let text = runs.concat();
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    out.push(ExtractedSpan {
                        citation: Citation {
                            section: format!("docx:{}:p={}", m.name, pi + 1),
                            line: pi + 1,
                            byte_offset: 0,
                            byte_len: trimmed.len(),
                        },
                        text: trimmed.to_string(),
                    });
                }
            }
        }
    }
    out
}

fn extract_xlsx_spans(data: &[u8]) -> Vec<ExtractedSpan> {
    let Ok(members) = read_zip_members(data) else {
        return Vec::new();
    };
    let mut shared: Vec<String> = Vec::new();
    let mut sheet_names: HashMap<String, String> = HashMap::new();
    for m in &members {
        if m.name == "xl/sharedStrings.xml" {
            let xml = String::from_utf8_lossy(&m.data);
            for si in collect_xml_tag_texts(&xml, "si") {
                let ts = collect_xml_tag_texts(&si, "t");
                shared.push(ts.concat());
            }
        } else if m.name == "xl/workbook.xml" {
            let xml = String::from_utf8_lossy(&m.data);
            let mut rest = xml.as_ref();
            let mut idx = 1usize;
            while let Some(pos) = rest.find("<sheet ") {
                let after = &rest[pos + 7..];
                let Some(gt) = after.find('>') else { break };
                let attrs = &after[..gt];
                if let Some(ni) = attrs.find("name=\"") {
                    let v = &attrs[ni + 6..];
                    if let Some(q) = v.find('"') {
                        sheet_names.insert(
                            format!("xl/worksheets/sheet{idx}.xml"),
                            decode_xml_entities(&v[..q]),
                        );
                    }
                }
                idx += 1;
                rest = &after[gt + 1..];
            }
        }
    }
    let mut out = Vec::new();
    for m in &members {
        if m.name.starts_with("xl/worksheets/sheet") && m.name.ends_with(".xml") {
            let sname = sheet_names
                .get(&m.name)
                .cloned()
                .unwrap_or_else(|| m.name.clone());
            let xml = String::from_utf8_lossy(&m.data);
            let mut rest = xml.as_ref();
            let mut row_num = 1usize;
            while let Some(pos) = rest.find("<c ") {
                let after = &rest[pos + 3..];
                let Some(gt) = after.find('>') else { break };
                let attrs = &after[..gt];
                let cell_ref = attrs
                    .find("r=\"")
                    .and_then(|ri| {
                        let s = &attrs[ri + 3..];
                        s.find('"').map(|q| s[..q].to_string())
                    })
                    .unwrap_or_else(|| format!("R{row_num}"));
                let is_shared = attrs.contains("t=\"s\"");
                let is_inline = attrs.contains("t=\"inlineStr\"");
                let body_start = &after[gt + 1..];
                let Some(end) = body_start.find("</c>") else { break };
                let cbody = &body_start[..end];
                let val = if is_shared {
                    collect_xml_tag_texts(cbody, "v")
                        .first()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .and_then(|i| shared.get(i).cloned())
                        .unwrap_or_default()
                } else if is_inline {
                    collect_xml_tag_texts(cbody, "t").concat()
                } else {
                    collect_xml_tag_texts(cbody, "v").first().cloned().unwrap_or_default()
                };
                if !val.trim().is_empty() {
                    out.push(ExtractedSpan {
                        citation: Citation {
                            section: format!("xlsx:{sname}!{cell_ref}"),
                            line: row_num,
                            byte_offset: 0,
                            byte_len: val.len(),
                        },
                        text: val,
                    });
                }
                row_num += 1;
                rest = &body_start[end + 4..];
            }
        }
    }
    out
}

fn extract_pptx_spans(data: &[u8]) -> Vec<ExtractedSpan> {
    let Ok(members) = read_zip_members(data) else {
        return Vec::new();
    };
    let mut slides: Vec<(usize, String, Vec<u8>)> = members
        .into_iter()
        .filter_map(|m| {
            let num_s = m
                .name
                .strip_prefix("ppt/slides/slide")
                .and_then(|s| s.strip_suffix(".xml"))?;
            let n = num_s.parse::<usize>().ok()?;
            Some((n, m.name, m.data))
        })
        .collect();
    slides.sort_by_key(|s| s.0);
    let mut out = Vec::new();
    for (num, _name, xml_bytes) in slides {
        let xml = String::from_utf8_lossy(&xml_bytes);
        let texts = collect_xml_tag_texts(&xml, "a:t");
        let joined = texts
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if !joined.is_empty() {
            out.push(ExtractedSpan {
                citation: Citation {
                    section: format!("pptx:slide={num}"),
                    line: num,
                    byte_offset: 0,
                    byte_len: joined.len(),
                },
                text: joined,
            });
        }
    }
    out
}

// ---------- Pure-Rust read-only SQLite 3 page / B-tree extractor ----------

fn read_sqlite_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    for i in 0..9 {
        let b = *buf.get(*pos)?;
        *pos += 1;
        if i == 8 {
            val = (val << 8) | b as u64;
            return Some(val);
        }
        val = (val << 7) | (b & 0x7F) as u64;
        if (b & 0x80) == 0 {
            return Some(val);
        }
    }
    Some(val)
}

fn sqlite_read_overflow(db: &[u8], page_size: usize, first_page: u32, need: usize, out: &mut Vec<u8>) {
    let mut cur = first_page;
    let mut seen = HashSet::new();
    while cur != 0 && out.len() < need && seen.insert(cur) {
        let p_off = (cur as usize - 1).saturating_mul(page_size);
        if p_off + 4 > db.len() {
            break;
        }
        let next = u32::from_be_bytes(db[p_off..p_off + 4].try_into().unwrap());
        let avail = page_size.saturating_sub(4).min(db.len().saturating_sub(p_off + 4));
        let take = avail.min(need - out.len());
        out.extend_from_slice(&db[p_off + 4..p_off + 4 + take]);
        cur = next;
    }
}

fn decode_sqlite_record(rec: &[u8], enc: u32) -> Vec<String> {
    let mut pos = 0usize;
    let Some(hdr_len) = read_sqlite_varint(rec, &mut pos) else {
        return Vec::new();
    };
    let hdr_end = (hdr_len as usize).min(rec.len());
    let mut types = Vec::new();
    while pos < hdr_end {
        let Some(st) = read_sqlite_varint(rec, &mut pos) else { break };
        types.push(st);
    }
    let mut dp = hdr_end;
    let mut vals = Vec::with_capacity(types.len());
    for st in types {
        let s = match st {
            0 => String::new(),
            1 => {
                if dp + 1 > rec.len() { break; }
                let v = rec[dp] as i8;
                dp += 1;
                v.to_string()
            }
            2 => {
                if dp + 2 > rec.len() { break; }
                let v = i16::from_be_bytes([rec[dp], rec[dp + 1]]);
                dp += 2;
                v.to_string()
            }
            3 => {
                if dp + 3 > rec.len() { break; }
                let raw = ((rec[dp] as u32) << 16) | ((rec[dp + 1] as u32) << 8) | rec[dp + 2] as u32;
                let v = if raw & 0x80_0000 != 0 { (raw | 0xFF00_0000) as i32 } else { raw as i32 };
                dp += 3;
                v.to_string()
            }
            4 => {
                if dp + 4 > rec.len() { break; }
                let v = i32::from_be_bytes(rec[dp..dp + 4].try_into().unwrap());
                dp += 4;
                v.to_string()
            }
            5 => {
                if dp + 6 > rec.len() { break; }
                let mut b = [0u8; 8];
                if rec[dp] & 0x80 != 0 { b[0] = 0xFF; b[1] = 0xFF; }
                b[2..8].copy_from_slice(&rec[dp..dp + 6]);
                dp += 6;
                i64::from_be_bytes(b).to_string()
            }
            6 => {
                if dp + 8 > rec.len() { break; }
                let v = i64::from_be_bytes(rec[dp..dp + 8].try_into().unwrap());
                dp += 8;
                v.to_string()
            }
            7 => {
                if dp + 8 > rec.len() { break; }
                let v = f64::from_be_bytes(rec[dp..dp + 8].try_into().unwrap());
                dp += 8;
                format!("{v}")
            }
            8 => "0".to_string(),
            9 => "1".to_string(),
            n if n >= 12 && n % 2 == 0 => {
                let len = ((n - 12) / 2) as usize;
                dp = dp.saturating_add(len).min(rec.len());
                String::new()
            }
            n if n >= 13 && n % 2 == 1 => {
                let len = ((n - 13) / 2) as usize;
                let end = dp.saturating_add(len).min(rec.len());
                let raw = &rec[dp..end];
                dp = end;
                if enc == 2 {
                    let u16s: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                    String::from_utf16_lossy(&u16s)
                } else if enc == 3 {
                    let u16s: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
                    String::from_utf16_lossy(&u16s)
                } else {
                    String::from_utf8_lossy(raw).into_owned()
                }
            }
            _ => String::new(),
        };
        vals.push(s);
    }
    vals
}

fn walk_sqlite_table(
    db: &[u8],
    page_size: usize,
    enc: u32,
    page_num: u32,
    seen: &mut HashSet<u32>,
    out_rows: &mut Vec<(i64, Vec<String>)>,
) {
    if page_num == 0 || seen.len() >= MAX_SQLITE_PAGES || !seen.insert(page_num) {
        return;
    }
    let page_off = (page_num as usize - 1).saturating_mul(page_size);
    if page_off >= db.len() {
        return;
    }
    let hdr_base = if page_num == 1 { 100 } else { 0 };
    let bh = page_off + hdr_base;
    if bh + 8 > db.len() {
        return;
    }
    let ptype = db[bh];
    let cell_count = u16::from_be_bytes([db[bh + 3], db[bh + 4]]) as usize;
    let ptrs_off = bh + if ptype == 0x05 { 12 } else { 8 };
    if ptype == 0x05 {
        for i in 0..cell_count {
            let po = ptrs_off + i * 2;
            if po + 2 > db.len() { break; }
            let co = page_off + u16::from_be_bytes([db[po], db[po + 1]]) as usize;
            if co + 4 > db.len() { continue; }
            let child = u32::from_be_bytes(db[co..co + 4].try_into().unwrap());
            walk_sqlite_table(db, page_size, enc, child, seen, out_rows);
        }
        let right = u32::from_be_bytes(db[bh + 8..bh + 12].try_into().unwrap());
        walk_sqlite_table(db, page_size, enc, right, seen, out_rows);
    } else if ptype == 0x0D {
        let usable = page_size;
        let max_local = usable.saturating_sub(35);
        for i in 0..cell_count {
            let po = ptrs_off + i * 2;
            if po + 2 > db.len() { break; }
            let mut cp = page_off + u16::from_be_bytes([db[po], db[po + 1]]) as usize;
            if cp >= db.len() { continue; }
            let Some(plen) = read_sqlite_varint(db, &mut cp) else { continue };
            let Some(rowid) = read_sqlite_varint(db, &mut cp) else { continue };
            let plen_u = (plen as usize).min(4 * 1024 * 1024);
            let local = if plen_u <= max_local {
                plen_u
            } else {
                let min_local = ((usable.saturating_sub(12)) * 32 / 255).saturating_sub(23);
                let mut k = min_local + ((plen_u - min_local) % usable.saturating_sub(4));
                if k > max_local { k = min_local; }
                k
            };
            let take = local.min(db.len().saturating_sub(cp));
            let mut rec = db[cp..cp + take].to_vec();
            if plen_u > take && cp + take + 4 <= db.len() {
                let ovf = u32::from_be_bytes(db[cp + take..cp + take + 4].try_into().unwrap());
                sqlite_read_overflow(db, page_size, ovf, plen_u, &mut rec);
            }
            out_rows.push((rowid as i64, decode_sqlite_record(&rec, enc)));
        }
    }
}

fn extract_sqlite_spans(db: &[u8]) -> Vec<ExtractedSpan> {
    if db.len() < 100 || &db[..16] != b"SQLite format 3\0" {
        return Vec::new();
    }
    let raw_ps = u16::from_be_bytes([db[16], db[17]]) as usize;
    let page_size = if raw_ps == 1 { 65536 } else { raw_ps };
    if page_size < 512 || !page_size.is_power_of_two() {
        return Vec::new();
    }
    let enc = u32::from_be_bytes(db[56..60].try_into().unwrap());
    let mut seen = HashSet::new();
    let mut master_rows = Vec::new();
    walk_sqlite_table(db, page_size, enc, 1, &mut seen, &mut master_rows);

    let mut out = Vec::new();
    let mut tables: Vec<(String, u32)> = Vec::new();
    for (rowid, cols) in master_rows {
        if cols.len() >= 5 && cols[0] == "table" {
            let name = cols[1].clone();
            let root = cols[3].parse::<u32>().unwrap_or(0);
            let sql = &cols[4];
            if !sql.is_empty() {
                out.push(ExtractedSpan {
                    citation: Citation {
                        section: format!("sqlite:schema:{name}"),
                        line: rowid.max(1) as usize,
                        byte_offset: 0,
                        byte_len: sql.len(),
                    },
                    text: sql.clone(),
                });
            }
            if root >= 2 && !name.starts_with("sqlite_") {
                tables.push((name, root));
            }
        }
    }
    for (tname, root) in tables {
        let mut tseen = HashSet::new();
        let mut rows = Vec::new();
        walk_sqlite_table(db, page_size, enc, root, &mut tseen, &mut rows);
        for (rowid, vals) in rows {
            let joined = vals
                .iter()
                .filter(|v| !v.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join(" | ");
            if !joined.is_empty() {
                out.push(ExtractedSpan {
                    citation: Citation {
                        section: format!("sqlite:{tname}:rowid={rowid}"),
                        line: rowid.max(1) as usize,
                        byte_offset: 0,
                        byte_len: joined.len(),
                    },
                    text: joined,
                });
            }
        }
    }
    out
}

// ---------- Pure-Rust PDF object / FlateDecode / text extractor ----------

fn decode_ascii_hex(data: &[u8]) -> Vec<u8> {
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for &b in data {
        if b == b'>' {
            break;
        }
        if let Some(v) = hex_val(b) {
            if let Some(h) = hi.take() {
                out.push((h << 4) | v);
            } else {
                hi = Some(v);
            }
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
    out
}

fn parse_pdf_literal_string(data: &[u8], start: usize) -> (Vec<u8>, usize) {
    let mut i = start + 1;
    let mut depth = 1usize;
    let mut out = Vec::new();
    while i < data.len() && depth > 0 {
        let b = data[i];
        i += 1;
        match b {
            b'\\' => {
                if i >= data.len() { break; }
                let e = data[i];
                i += 1;
                match e {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'(' | b')' | b'\\' => out.push(e),
                    b'\r' => { if data.get(i) == Some(&b'\n') { i += 1; } }
                    b'\n' => {}
                    b'0'..=b'7' => {
                        let mut oct = (e - b'0') as u32;
                        for _ in 0..2 {
                            if let Some(&d) = data.get(i) {
                                if (b'0'..=b'7').contains(&d) {
                                    oct = (oct << 3) | (d - b'0') as u32;
                                    i += 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        out.push((oct & 0xFF) as u8);
                    }
                    other => out.push(other),
                }
            }
            b'(' => {
                depth += 1;
                out.push(b'(');
            }
            b')' => {
                depth -= 1;
                if depth > 0 {
                    out.push(b')');
                }
            }
            other => out.push(other),
        }
    }
    (out, i)
}

fn extract_pdf_text_ops(stream: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let mut in_bt = false;
    while i < stream.len() {
        if !in_bt {
            if stream[i..].starts_with(b"BT")
                && (i == 0 || stream[i - 1].is_ascii_whitespace())
                && stream.get(i + 2).is_none_or(|b| b.is_ascii_whitespace())
            {
                in_bt = true;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if stream[i..].starts_with(b"ET")
            && (i == 0 || stream[i - 1].is_ascii_whitespace())
            && stream.get(i + 2).is_none_or(|b| b.is_ascii_whitespace())
        {
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
            in_bt = false;
            i += 2;
            continue;
        }
        match stream[i] {
            b'(' => {
                let (bytes, next) = parse_pdf_literal_string(stream, i);
                out.push_str(&String::from_utf8_lossy(&bytes));
                i = next;
            }
            b'<' if stream.get(i + 1) != Some(&b'<') => {
                if let Some(rel) = stream[i + 1..].iter().position(|&b| b == b'>') {
                    let raw = decode_ascii_hex(&stream[i + 1..i + 1 + rel]);
                    if raw.starts_with(&[0xFE, 0xFF]) {
                        let u16s: Vec<u16> = raw[2..]
                            .chunks_exact(2)
                            .map(|c| u16::from_be_bytes([c[0], c[1]]))
                            .collect();
                        out.push_str(&String::from_utf16_lossy(&u16s));
                    } else {
                        out.push_str(&String::from_utf8_lossy(&raw));
                    }
                    i += rel + 2;
                } else {
                    i += 1;
                }
            }
            b'T' if matches!(stream.get(i + 1), Some(b'd' | b'D' | b'*')) => {
                if !out.ends_with(' ') && !out.ends_with('\n') && !out.is_empty() {
                    out.push(' ');
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    out
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn extract_pdf_spans(pdf: &[u8]) -> Vec<ExtractedSpan> {
    if !pdf.starts_with(b"%PDF-") {
        return Vec::new();
    }
    // Parse objects `N G obj ... endobj` into map of (obj_num -> (dict_slice, optional_stream_bytes)).
    let mut page_contents: Vec<Vec<u32>> = Vec::new();
    let mut streams: HashMap<u32, (bool, bool, &[u8])> = HashMap::new(); // (flate, ascii_hex, raw)

    let mut pos = 0usize;
    while pos < pdf.len() {
        let Some(rel) = find_bytes(&pdf[pos..], b" obj") else { break };
        let obj_kw = pos + rel;
        // Parse object number just before ` G obj`.
        let mut back = obj_kw;
        while back > 0 && pdf[back - 1].is_ascii_digit() { back -= 1; }
        let gen_s = back;
        if gen_s > 0 && pdf[gen_s - 1].is_ascii_whitespace() {
            let mut nb = gen_s - 1;
            while nb > 0 && pdf[nb - 1].is_ascii_whitespace() { nb -= 1; }
            let ne = nb;
            while nb > 0 && pdf[nb - 1].is_ascii_digit() { nb -= 1; }
            if let Ok(obj_num) = std::str::from_utf8(&pdf[nb..ne]).unwrap_or("").parse::<u32>() {
                let body_s = obj_kw + 4;
                if let Some(end_rel) = find_bytes(&pdf[body_s..], b"endobj") {
                    let obj_body = &pdf[body_s..body_s + end_rel];
                    let is_page = find_bytes(obj_body, b"/Type /Page").is_some()
                        || find_bytes(obj_body, b"/Type/Page").is_some();
                    let is_pages = find_bytes(obj_body, b"/Type /Pages").is_some()
                        || find_bytes(obj_body, b"/Type/Pages").is_some();
                    if is_page && !is_pages {
                        if let Some(ci) = find_bytes(obj_body, b"/Contents") {
                            let rest = &obj_body[ci + 9..];
                            let mut refs = Vec::new();
                            let s = String::from_utf8_lossy(&rest[..rest.len().min(256)]);
                            let trimmed = s.trim_start();
                            let slice = if let Some(b) = trimmed.strip_prefix('[') {
                                b.split(']').next().unwrap_or("")
                            } else {
                                trimmed
                            };
                            let toks: Vec<&str> = slice.split_whitespace().collect();
                            for w in toks.windows(3) {
                                if w[2].starts_with('R') {
                                    if let Ok(r) = w[0].parse::<u32>() {
                                        refs.push(r);
                                    }
                                }
                            }
                            if !refs.is_empty() {
                                page_contents.push(refs);
                            }
                        }
                    }
                    if let Some(st_rel) = find_bytes(obj_body, b"stream") {
                        let dict = &obj_body[..st_rel];
                        let mut sd = st_rel + 6;
                        if obj_body.get(sd) == Some(&b'\r') { sd += 1; }
                        if obj_body.get(sd) == Some(&b'\n') { sd += 1; }
                        if let Some(es_rel) = find_bytes(&obj_body[sd..], b"endstream") {
                            let mut raw = &obj_body[sd..sd + es_rel];
                            if raw.ends_with(b"\r\n") {
                                raw = &raw[..raw.len() - 2];
                            } else if raw.ends_with(b"\n") || raw.ends_with(b"\r") {
                                raw = &raw[..raw.len() - 1];
                            }
                            let flate = find_bytes(dict, b"/FlateDecode").is_some();
                            let ahex = find_bytes(dict, b"/ASCIIHexDecode").is_some();
                            streams.insert(obj_num, (flate, ahex, raw));
                        }
                    }
                    pos = body_s + end_rel + 6;
                    continue;
                }
            }
        }
        pos = obj_kw + 4;
    }

    let decode_stream = |entry: &(bool, bool, &[u8])| -> Option<Vec<u8>> {
        let mut buf = if entry.1 {
            decode_ascii_hex(entry.2)
        } else {
            entry.2.to_vec()
        };
        if entry.0 {
            buf = inflate_zlib(&buf, MAX_PDF_STREAM_EXPAND).ok()?;
        }
        Some(buf)
    };

    let mut out = Vec::new();
    if !page_contents.is_empty() {
        for (pi, refs) in page_contents.iter().enumerate() {
            let mut page_text = String::new();
            for r in refs {
                if let Some(st) = streams.get(r) {
                    if let Some(decoded) = decode_stream(st) {
                        let t = extract_pdf_text_ops(&decoded);
                        if !t.trim().is_empty() {
                            if !page_text.is_empty() { page_text.push(' '); }
                            page_text.push_str(t.trim());
                        }
                    }
                }
            }
            if !page_text.is_empty() {
                out.push(ExtractedSpan {
                    citation: Citation {
                        section: format!("pdf:page={}", pi + 1),
                        line: pi + 1,
                        byte_offset: 0,
                        byte_len: page_text.len(),
                    },
                    text: page_text,
                });
            }
        }
    } else {
        // Fallback: decode all content streams in object order.
        let mut keys: Vec<u32> = streams.keys().copied().collect();
        keys.sort_unstable();
        for (idx, k) in keys.into_iter().enumerate() {
            if let Some(decoded) = decode_stream(&streams[&k]) {
                let t = extract_pdf_text_ops(&decoded);
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    out.push(ExtractedSpan {
                        citation: Citation {
                            section: format!("pdf:page={}", idx + 1),
                            line: idx + 1,
                            byte_offset: 0,
                            byte_len: trimmed.len(),
                        },
                        text: trimmed.to_string(),
                    });
                }
            }
        }
    }
    out
}
