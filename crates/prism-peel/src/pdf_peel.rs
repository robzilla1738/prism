#![forbid(unsafe_code)]

use prism_vm::deflate_replay::ReferenceLzPredictor;

use crate::{peel_zlib_with_scratch, PeeledStream};

#[derive(Debug)]
pub struct PeeledPdfSegment {
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub peeled: PeeledStream,
    pub compressed_len: u32,
}

#[derive(Debug)]
pub struct PeeledPdfContainer {
    pub gap_blob: Vec<u8>,
    pub segments: Vec<PeeledPdfSegment>,
    pub suffix_offset: u32,
    pub suffix_len: u32,
}

#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from.checked_add(needle.len()).map_or(true, |e| e > haystack.len()) {
        return None;
    }
    let first = needle[0];
    let mut p = from;
    let end = haystack.len() - needle.len();
    while p <= end {
        if haystack[p] == first && &haystack[p..p + needle.len()] == needle {
            return Some(p);
        }
        p += 1;
    }
    None
}

fn parse_pdf_dict_length(pdf: &[u8], st_kw: usize) -> Option<usize> {
    let win_start = st_kw.saturating_sub(512);
    let head = &pdf[win_start..st_kw];
    let mut best: Option<usize> = None;
    let mut p = 0usize;
    while let Some(rel) = find_subslice(head, b"/Length", p) {
        p = rel + 7;
        let mut q = p;
        if q < head.len() && head[q].is_ascii_whitespace() {
            while q < head.len() && head[q].is_ascii_whitespace() {
                q += 1;
            }
            let d0 = q;
            while q < head.len() && head[q].is_ascii_digit() {
                q += 1;
            }
            if q > d0 {
                let mut r = q;
                while r < head.len() && head[r].is_ascii_whitespace() {
                    r += 1;
                }
                // Skip indirect references like `/Length 12 0 R`.
                if !(r < head.len() && head[r].is_ascii_digit()) {
                    if let Ok(s) = core::str::from_utf8(&head[d0..q]) {
                        if let Ok(n) = s.parse::<usize>() {
                            best = Some(n);
                        }
                    }
                }
            }
        }
    }
    best
}

/// Scan any `%PDF-` document for internal `zlib` `/FlateDecode` streams, peel every bit-exact
/// verified `zlib` payload into the global Canonical FastCDC & Homology Pool, and record the
/// exact non-stream PDF framing bytes into `gap_blob` for 100% bit-identical PDF reconstruction.
pub fn peel_pdf_verified(pdf: &[u8]) -> Option<PeeledPdfContainer> {
    peel_pdf_verified_capped(pdf, usize::MAX)
}

/// Same as [`peel_pdf_verified`], but skips individual streams whose decoded plaintext exceeds
/// `max_seg_plain` (leaving their compressed bytes verbatim in `gap_blob`).
pub fn peel_pdf_verified_capped(pdf: &[u8], max_seg_plain: usize) -> Option<PeeledPdfContainer> {
    if pdf.len() < 128 || pdf.len() > u32::MAX as usize {
        return None;
    }
    let head_probe = &pdf[..pdf.len().min(1024)];
    if find_subslice(head_probe, b"%PDF-", 0).is_none() {
        return None;
    }

    let mut pred_scratch = Box::new(ReferenceLzPredictor::new(3));
    let mut gap_blob = Vec::with_capacity(pdf.len() / 8);
    let mut segments = Vec::new();
    let mut prev_end = 0usize;
    let mut search_cur = 0usize;

    while let Some(st_kw) = find_subslice(pdf, b"stream", search_cur) {
        // Ensure `stream` is not the tail of `endstream`!
        if st_kw >= 3 && &pdf[st_kw - 3..st_kw] == b"end" {
            search_cur = st_kw + 6;
            continue;
        }
        let after_kw = st_kw + 6;
        let data_start = if after_kw < pdf.len() && pdf[after_kw] == b'\n' {
            after_kw + 1
        } else if after_kw + 1 < pdf.len() && pdf[after_kw] == b'\r' && pdf[after_kw + 1] == b'\n' {
            after_kw + 2
        } else {
            search_cur = after_kw;
            continue;
        };

        let Some(end_kw) = find_subslice(pdf, b"endstream", data_start) else {
            break;
        };

        // Try stripping optional \r\n or \n right before `endstream`. The
        // separator actually present is tried first: a wrong trim runs a full
        // DEFLATE trace that only fails the consumed-length check at the end,
        // so probing the likely trim first halves the work per stream. Every
        // trim is still attempted in turn, so the verified success set is unchanged.
        let preferred = if end_kw >= data_start + 2 && &pdf[end_kw - 2..end_kw] == b"\r\n" {
            2
        } else if end_kw > data_start && matches!(pdf[end_kw - 1], b'\n' | b'\r') {
            1
        } else {
            0
        };
        let mut trims = [0usize, 1, 2];
        trims.swap(0, preferred);
        let mut matched: Option<(usize, PeeledStream)> = None;
        for trim in trims {
            let min_end = match data_start.checked_add(trim).and_then(|v| v.checked_add(8)) {
                Some(v) => v,
                None => continue,
            };
            if end_kw < min_end {
                continue;
            }
            let cand_end = end_kw - trim;
            if trim == 1 && !matches!(pdf[cand_end], b'\n' | b'\r') {
                continue;
            }
            if trim == 2 && &pdf[cand_end..end_kw] != b"\r\n" {
                continue;
            }
            let slice = &pdf[data_start..cand_end];
            if slice.len() < 8 {
                continue;
            }
            let cmf = slice[0];
            let flg = slice[1];
            if (cmf & 0x0F) == 8 && (((cmf as u16) << 8 | (flg as u16)) % 31) == 0 {
                if let Some(peeled) = peel_zlib_with_scratch(slice, &mut pred_scratch) {
                    matched = Some((cand_end, peeled));
                    break;
                }
            }
        }

        if matched.is_none() {
            // Fallback for streams containing literal `endstream` bytes (e.g. embedded PDFs):
            // honor an explicit direct `/Length N` dictionary entry when verified byte-exact.
            if let Some(decl_len) = parse_pdf_dict_length(pdf, st_kw) {
                if decl_len >= 8 {
                    if let Some(end_pos) = data_start.checked_add(decl_len) {
                        if end_pos <= pdf.len() {
                            let slice = &pdf[data_start..end_pos];
                            let cmf = slice[0];
                            let flg = slice[1];
                            if (cmf & 0x0F) == 8 && (((cmf as u16) << 8 | (flg as u16)) % 31) == 0 {
                                if let Some(peeled) = peel_zlib_with_scratch(slice, &mut pred_scratch) {
                                    matched = Some((end_pos, peeled));
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some((data_end, peeled)) = matched {
            if peeled.plaintext.len() <= max_seg_plain {
                let prefix_offset = gap_blob.len() as u32;
                let prefix_len = (data_start - prev_end) as u32;
                gap_blob.extend_from_slice(&pdf[prev_end..data_start]);
                segments.push(PeeledPdfSegment {
                    prefix_offset,
                    prefix_len,
                    peeled,
                    compressed_len: (data_end - data_start) as u32,
                });
                prev_end = data_end;
            }
            search_cur = data_end.max(end_kw.saturating_add(9));
        } else {
            search_cur = end_kw + 9;
        }
    }

    if segments.is_empty() {
        return None;
    }

    let suffix_offset = gap_blob.len() as u32;
    let suffix_len = (pdf.len() - prev_end) as u32;
    gap_blob.extend_from_slice(&pdf[prev_end..]);

    Some(PeeledPdfContainer {
        gap_blob,
        segments,
        suffix_offset,
        suffix_len,
    })
}

#[cfg(test)]
mod tests {
    use super::peel_pdf_verified;
    use prism_isa::adler32;

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        out.push(1);
        let len = data.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    fn pdf_with_stream(stream: &[u8], separator: &[u8], declared_length: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.3\n%");
        out.resize(200, b'x');
        out.extend_from_slice(b"\n1 0 obj\n<< /Length ");
        out.extend_from_slice(declared_length.as_bytes());
        out.extend_from_slice(b" /Filter /FlateDecode >>\nstream\n");
        out.extend_from_slice(stream);
        out.extend_from_slice(separator);
        out.extend_from_slice(b"endstream\nendobj\ntrailer\n%%EOF\n");
        out
    }

    #[test]
    fn separators_bogus_length_and_truncations() {
        let payload = b"PDF flate payload, PDF flate payload!";
        let zl = zlib_stored(payload);
        for separator in [&b"\n"[..], b"\r\n", b""] {
            let pdf = pdf_with_stream(&zl, separator, "999999");
            let peeled = peel_pdf_verified(&pdf).expect("PDF peels regardless of /Length");
            assert_eq!(peeled.segments.len(), 1);
            assert_eq!(peeled.segments[0].peeled.plaintext, payload);
            assert_eq!(peeled.segments[0].compressed_len as usize, zl.len());
        }

        // No endstream at all: graceful None, not a panic or partial container.
        let truncated = pdf_with_stream(&zl, b"\n", "24");
        let end_pos = truncated
            .windows(b"endstream".len())
            .position(|w| w == b"endstream")
            .expect("fixture has endstream");
        assert!(peel_pdf_verified(&truncated[..end_pos]).is_none());

        for cut in 0..truncated.len() {
            let _ = peel_pdf_verified(&truncated[..cut]);
        }
        for pos in 0..truncated.len() {
            let mut bad = truncated.clone();
            bad[pos] ^= 0xFF;
            let _ = peel_pdf_verified(&bad);
        }
    }

    #[test]
    fn stream_whose_adler_ends_in_newline() {
        // Search a payload whose zlib trailer's last byte is '\n': the peel
        // must not eat that byte as the endstream separator.
        let mut payload = Vec::new();
        let mut zl = Vec::new();
        for n in 0..512u32 {
            payload = format!("adler newline probe {n}").into_bytes();
            zl = zlib_stored(&payload);
            if zl[zl.len() - 1] == b'\n' {
                break;
            }
        }
        assert_eq!(zl[zl.len() - 1], b'\n');
        let pdf = pdf_with_stream(&zl, b"\n", "0");
        let peeled = peel_pdf_verified(&pdf).expect("PDF peels");
        assert_eq!(peeled.segments[0].peeled.plaintext, payload);
    }
}

/// Byte ranges `[start, end)` of embedded JPEG images in a PDF: stream payloads
/// whose dictionary names `/DCTDecode` as the only filter and whose bytes run
/// from an `FF D8 FF` start to the last `FF D9` before `endstream`. The ranges
/// are returned in order and never overlap. Peeling them is left to the caller,
/// which must still verify each one with the JPEG peeler.
pub fn find_pdf_jpeg_streams(pdf: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if find_subslice(&pdf[..pdf.len().min(1024)], b"%PDF-", 0).is_none() {
        return out;
    }
    let mut search_cur = 0usize;
    while let Some(st_kw) = find_subslice(pdf, b"stream", search_cur) {
        search_cur = st_kw + 6;
        if st_kw >= 3 && &pdf[st_kw - 3..st_kw] == b"end" {
            continue;
        }
        let after_kw = st_kw + 6;
        let data_start = if pdf.get(after_kw) == Some(&b'\n') {
            after_kw + 1
        } else if pdf.get(after_kw) == Some(&b'\r') && pdf.get(after_kw + 1) == Some(&b'\n') {
            after_kw + 2
        } else {
            continue;
        };
        if pdf.len() < data_start + 4 || pdf[data_start..data_start + 3] != [0xFF, 0xD8, 0xFF] {
            continue;
        }
        // The stream dictionary sits between the previous `obj` and `stream`.
        let dict_from = st_kw.saturating_sub(4096);
        let dict = &pdf[dict_from..st_kw];
        let dict = match dict.windows(3).rposition(|w| w == b"obj") {
            Some(p) => &dict[p..],
            None => dict,
        };
        if find_subslice(dict, b"/DCTDecode", 0).is_none()
            || find_subslice(dict, b"/FlateDecode", 0).is_some()
            || find_subslice(dict, b"/Decode", 0).map_or(false, |p| {
                // `/DecodeParms` is fine; a second filter in an array is not.
                !dict[p..].starts_with(b"/DecodeParms")
            })
        {
            continue;
        }
        let Some(end_kw) = find_subslice(pdf, b"endstream", data_start) else {
            break;
        };
        let body = &pdf[data_start..end_kw];
        let Some(eoi) = body.windows(2).rposition(|w| w == [0xFF, 0xD9]) else {
            search_cur = end_kw + 9;
            continue;
        };
        // Only whitespace may follow the image before `endstream`.
        if !body[eoi + 2..].iter().all(|b| matches!(b, b'\r' | b'\n' | b' ' | b'\t' | 0)) {
            search_cur = end_kw + 9;
            continue;
        }
        out.push((data_start, data_start + eoi + 2));
        search_cur = end_kw + 9;
    }
    out
}

#[cfg(test)]
mod jpeg_stream_tests {
    use super::find_pdf_jpeg_streams;

    #[test]
    fn finds_only_plain_dct_streams() {
        let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /XObject /Subtype /Image /Filter /DCTDecode /Length 8 >>\nstream\n".to_vec();
        let s1 = pdf.len();
        pdf.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 0xFF, 0xD9]);
        pdf.extend_from_slice(b"\nendstream\nendobj\n2 0 obj\n<< /Filter [/FlateDecode /DCTDecode] /Length 8 >>\nstream\n");
        pdf.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 0xFF, 0xD9]);
        pdf.extend_from_slice(b"\nendstream\nendobj\n3 0 obj\n<< /Filter /DCTDecode /DecodeParms << /ColorTransform 1 >> >>\nstream\r\n");
        let s3 = pdf.len();
        pdf.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 9, 0xFF, 0xD9, 0xFF, 0xD9]);
        pdf.extend_from_slice(b"\r\nendstream\nendobj\n%%EOF\n");
        assert_eq!(find_pdf_jpeg_streams(&pdf), vec![(s1, s1 + 8), (s3, s3 + 9)]);
        assert!(find_pdf_jpeg_streams(b"not a pdf stream\n\xFF\xD8\xFF").is_empty());
    }
}
