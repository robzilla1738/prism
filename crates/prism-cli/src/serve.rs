#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;

use prism_archive::live::FileRangeRead;
use prism_archive::StreamArchiveReader;
use prism_isa::hex_sha256;
use prism_vm::archive_reader::FileEntry;

/// Zero-dependency `#![forbid(unsafe_code)]` Virtual Mount & HTTP Range Server (`prism serve`).
/// Supports:
/// - `GET /` — Virtual directory index HTML
/// - `GET /files/<path>` & `HEAD /files/<path>` — On-the-fly cluster-cached virtual file reads.
///   `Range` requests against `DirectChunks` files decode only the overlapping clusters
///   (`X-Prism-Range: partial`); other formulas fall back to full reconstruction
///   (`X-Prism-Range: full-reconstruction`), or return `422 Unprocessable Entity` with
///   `X-Prism-Range: full-reconstruction-refused` when strict range mode is requested via
///   `--strict-range` or `X-Prism-Strict-Range: 1`. Unsatisfiable ranges get `416`.
/// - `GET /raw.pzm` with `Range: bytes=start-end` (`206 Partial Content`) — Cloud/Browser partial archive streaming!
/// - `OPTIONS` & `PROPFIND` — WebDAV Class-1 read-only mount (`mount_webdav` on macOS, `davfs2`/GNOME on Linux, Explorer on Windows)
#[allow(dead_code)]
pub fn serve_archive(pzm_path: &Path, bind_addr: &str, max_requests: Option<usize>, passphrase: Option<&[u8]>) -> Result<(), String> {
    serve_archive_with_options(pzm_path, bind_addr, max_requests, passphrase, false)
}

pub fn serve_archive_with_options(
    pzm_path: &Path,
    bind_addr: &str,
    max_requests: Option<usize>,
    passphrase: Option<&[u8]>,
    default_strict_range: bool,
) -> Result<(), String> {
    let mut reader = StreamArchiveReader::open_with_passphrase(pzm_path, passphrase)?;
    let name_map = build_name_map(&reader.index.files);
    let listener = TcpListener::bind(bind_addr).map_err(|e| e.to_string())?;
    eprintln!(
        "Prism Zero-Extract Virtual Mount & HTTP Range Server listening on http://{}\n\
         \x20 Archive: {} ({} B, {} virtual files across {} clusters)\n\
         \x20 Range reads: partial (DirectChunks, overlapping clusters only) / {} (signaled via X-Prism-Range)\n\
         \x20 WebDAV mount (macOS): mount_webdav http://{}/ /Volumes/prism\n\
         \x20 Raw Range endpoint:   http://{}/raw.pzm",
        bind_addr,
        pzm_path.display(),
        reader.archive_len,
        reader.index.files.len(),
        reader.index.clusters.len(),
        if default_strict_range {
            "strict-refuse non-DirectChunks (422)"
        } else {
            "full-reconstruction (or 422 with X-Prism-Strict-Range: 1)"
        },
        bind_addr,
        bind_addr
    );

    let mut handled = 0usize;
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let _ = handle_client(stream, &mut reader, &name_map, default_strict_range);
                handled += 1;
                if let Some(limit) = max_requests {
                    if handled >= limit {
                        break;
                    }
                }
            }
            Err(e) => eprintln!("connection error: {}", e),
        }
    }
    Ok(())
}

/// Path -> file index, built once at startup (first occurrence wins, matching
/// the old linear `position(...)` lookup for duplicate paths).
fn build_name_map(files: &[FileEntry]) -> HashMap<String, usize> {
    let mut map = HashMap::with_capacity(files.len());
    for (idx, f) in files.iter().enumerate() {
        map.entry(f.path.clone()).or_insert(idx);
    }
    map
}

fn guess_mime(path: &str) -> &'static str {
    let ext = Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "json" | "jsonl" => "application/json; charset=utf-8",
        "csv" | "txt" | "md" | "obj" | "log" | "rs" | "py" => "text/plain; charset=utf-8",
        "svg" => "image/svg+xml",
        "xml" => "application/xml; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "zip" => "application/zip",
        _ => "application/octet-stream",
    }
}

/// Parses a single-range `Range` header against `total_len`, returning the
/// inclusive `(start, end)` byte window. Handles `bytes=a-b`, `bytes=a-`
/// (open-ended) and `bytes=-n` (suffix). `end` is clamped to the last byte.
/// Multi-range headers serve only the first range. Returns `None` for
/// malformed or unsatisfiable ranges (caller answers `416`).
fn parse_range_header(val: &str, total_len: u64) -> Option<(u64, u64)> {
    let s = val.trim();
    if s.len() < 6 || !s[..6].eq_ignore_ascii_case("bytes=") {
        return None;
    }
    let first = s[6..].split(',').next()?.trim();
    let (a, b) = first.split_once('-')?;
    let a = a.trim();
    let b = b.trim();
    if a.is_empty() {
        // Suffix byte-range: bytes=-28 (e.g. fetching the 28-byte MZP\x01 footer!)
        let tail: u64 = b.parse().ok()?;
        if tail == 0 || total_len == 0 {
            return None;
        }
        let start = total_len.saturating_sub(tail);
        return Some((start, total_len - 1));
    }
    let start: u64 = a.parse().ok()?;
    if start >= total_len {
        return None;
    }
    let end: u64 = if b.is_empty() {
        total_len - 1
    } else {
        b.parse::<u64>().ok()?.min(total_len - 1)
    };
    if start <= end {
        Some((start, end))
    } else {
        None
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Percent-encodes a URL path, keeping `/` separators and unreserved bytes.
fn uri_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

fn html_escape(s: &str) -> String {
    xml_escape(s)
}

/// Normalizes a request path into segments joined by `/`: empty and `.`
/// segments are dropped (collapsing `//` and trailing slashes), `..` is kept
/// as a literal segment so it simply never matches a packed file.
fn normalize_path(target: &str) -> String {
    target
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect::<Vec<_>>()
        .join("/")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DavDepth {
    Zero,
    One,
    Infinity,
}

fn parse_depth(val: &str) -> DavDepth {
    // RFC 4918 allows compound values like `1,noroot`; dispatch on the first token.
    let first = val.trim().split(',').next().unwrap_or("").trim();
    if first.eq_ignore_ascii_case("0") {
        DavDepth::Zero
    } else if first.eq_ignore_ascii_case("infinity") {
        DavDepth::Infinity
    } else {
        DavDepth::One
    }
}

/// Remainder of `path` below collection `prefix`, if `path` lives under it.
fn relative_to<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
    if prefix.is_empty() {
        return Some(path);
    }
    let stem = format!("{}/", prefix.trim_end_matches('/'));
    path.strip_prefix(&stem)
}

fn parse_strict_header(val: &str) -> Option<bool> {
    let v = val.trim();
    if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

fn handle_client(
    mut stream: TcpStream,
    reader: &mut StreamArchiveReader,
    name_map: &HashMap<String, usize>,
    default_strict_range: bool,
) -> std::io::Result<()> {
    let mut buf_reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if buf_reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let raw_target = parts[1].split('?').next().unwrap_or("/");
    let target = percent_decode(raw_target);

    let mut range_hdr: Option<String> = None;
    let mut depth_hdr = String::from("1");
    let mut strict_range = default_strict_range;
    loop {
        let mut line = String::new();
        if buf_reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("range") {
                range_hdr = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("depth") {
                depth_hdr = v.trim().to_string();
            } else if k.eq_ignore_ascii_case("x-prism-strict-range") {
                if let Some(flag) = parse_strict_header(v) {
                    strict_range = flag;
                }
            }
        }
    }

    match method {
        "OPTIONS" => {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\n\
                 DAV: 1\r\n\
                 Allow: OPTIONS, GET, HEAD, PROPFIND\r\n\
                 Accept-Ranges: bytes\r\n\
                 Access-Control-Allow-Origin: *\r\n\
                 Access-Control-Allow-Headers: Range, Depth, Content-Type, X-Prism-Strict-Range\r\n\
                 Access-Control-Expose-Headers: Content-Range, Content-Length, Accept-Ranges, X-Prism-Range\r\n\
                 Content-Length: 0\r\n\
                 Connection: close\r\n\r\n"
            )?;
        }
        "PROPFIND" => {
            return handle_propfind(stream, reader, name_map, &target, &depth_hdr);
        }
        "GET" | "HEAD" => {
            return handle_get_head(
                stream,
                reader,
                name_map,
                method,
                &target,
                range_hdr.as_deref(),
                strict_range,
            );
        }
        _ => {
            write!(
                stream,
                "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )?;
        }
    }
    Ok(())
}

fn send_status_body(stream: &mut TcpStream, status: &str, body: &str, is_head: bool) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        body.len()
    )?;
    if !is_head {
        stream.write_all(body.as_bytes())?;
    }
    Ok(())
}

fn handle_propfind(
    mut stream: TcpStream,
    reader: &StreamArchiveReader,
    name_map: &HashMap<String, usize>,
    target: &str,
    depth_hdr: &str,
) -> std::io::Result<()> {
    // File URLs live under /files/, so a PROPFIND addressed there targets the
    // same virtual tree without the prefix. The literal interpretation wins
    // when the packed tree itself contains a top-level `files/` entry that
    // the full normalized path resolves to; the stripped one is the fallback.
    let full = normalize_path(target);
    let resolves = |candidate: &str| -> bool {
        candidate.is_empty()
            || candidate == "raw.pzm"
            || name_map.contains_key(candidate)
            || reader
                .index
                .files
                .iter()
                .any(|f| relative_to(&f.path, candidate).is_some())
    };
    let stripped = full.strip_prefix("files/").map(|s| s.to_string());
    let (files_addressed, req) = if full == "files" && !resolves("files") {
        (true, String::new())
    } else if let Some(rest) = &stripped {
        if resolves(&full) {
            (false, full.clone())
        } else {
            (true, rest.clone())
        }
    } else {
        (false, full.clone())
    };
    let collection_href = |prefix: &str| -> String {
        let base = if files_addressed { "/files" } else { "" };
        if prefix.is_empty() {
            format!("{}/", base)
        } else {
            format!("{}/{}/", base, uri_encode_path(prefix))
        }
    };

    let mut xml = String::from("<?xml version=\"1.0\" encoding=\"utf-8\"?><D:multistatus xmlns:D=\"DAV:\">");
    let push_collection = |xml: &mut String, prefix: &str| {
        xml.push_str(&format!(
            "<D:response><D:href>{}</D:href><D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>",
            xml_escape(&collection_href(prefix))
        ));
    };
    let push_file = |xml: &mut String, f: &FileEntry| {
        xml.push_str(&format!(
            "<D:response><D:href>/files/{}</D:href><D:propstat><D:prop><D:resourcetype/><D:getcontentlength>{}</D:getcontentlength><D:getetag>\"{}\"</D:getetag></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>",
            xml_escape(&uri_encode_path(&f.path)),
            f.original_size,
            hex_sha256(&f.sha256)
        ));
    };

    if let Some(&f_idx) = name_map.get(&req) {
        push_file(&mut xml, &reader.index.files[f_idx]);
    } else if req == "raw.pzm" && !files_addressed {
        xml.push_str(&format!(
            "<D:response><D:href>/raw.pzm</D:href><D:propstat><D:prop><D:resourcetype/><D:getcontentlength>{}</D:getcontentlength></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>",
            reader.archive_len
        ));
    } else {
        let prefix = req.as_str();
        let is_collection = prefix.is_empty()
            || reader
                .index
                .files
                .iter()
                .any(|f| relative_to(&f.path, prefix).is_some());
        if !is_collection {
            return send_status_body(&mut stream, "404 Not Found", "", false);
        }
        push_collection(&mut xml, prefix);
        match parse_depth(depth_hdr) {
            DavDepth::Zero => {}
            DavDepth::One => {
                let mut subdirs: BTreeSet<String> = BTreeSet::new();
                let mut files = Vec::new();
                for f in &reader.index.files {
                    if let Some(rel) = relative_to(&f.path, prefix) {
                        match rel.split_once('/') {
                            Some((head, _)) => {
                                subdirs.insert(if prefix.is_empty() {
                                    head.to_string()
                                } else {
                                    format!("{}/{}", prefix, head)
                                });
                            }
                            None => files.push(f),
                        }
                    }
                }
                for d in &subdirs {
                    push_collection(&mut xml, d);
                }
                for f in files {
                    push_file(&mut xml, f);
                }
            }
            DavDepth::Infinity => {
                let mut subdirs: BTreeSet<String> = BTreeSet::new();
                let mut files = Vec::new();
                for f in &reader.index.files {
                    if let Some(rel) = relative_to(&f.path, prefix) {
                        let mut segs = rel.split('/').peekable();
                        let mut cur = prefix.to_string();
                        while segs.peek().is_some() {
                            let seg = segs.next().unwrap();
                            if segs.peek().is_some() {
                                cur = if cur.is_empty() {
                                    seg.to_string()
                                } else {
                                    format!("{}/{}", cur, seg)
                                };
                                subdirs.insert(cur.clone());
                            }
                        }
                        files.push(f);
                    }
                }
                for d in &subdirs {
                    push_collection(&mut xml, d);
                }
                for f in files {
                    push_file(&mut xml, f);
                }
            }
        }
    }
    xml.push_str("</D:multistatus>");
    write!(
        stream,
        "HTTP/1.1 207 Multi-Status\r\n\
         DAV: 1\r\n\
         Content-Type: application/xml; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{}",
        xml.len(),
        xml
    )?;
    Ok(())
}

fn send_range_not_satisfiable(stream: &mut TcpStream, total: u64) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 416 Range Not Satisfiable\r\n\
         Accept-Ranges: bytes\r\n\
         Content-Range: bytes */{}\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n",
        total
    )
}

fn send_strict_range_refused(
    stream: &mut TcpStream,
    path: &str,
    formula_label: &str,
    is_head: bool,
) -> std::io::Result<()> {
    let body = format!(
        "strict range refused: entry '{}' (formula {}) requires full reconstruction, not DirectChunks\n",
        path, formula_label
    );
    write!(
        stream,
        "HTTP/1.1 422 Unprocessable Entity\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Accept-Ranges: bytes\r\n\
         Access-Control-Allow-Origin: *\r\n\
         X-Prism-Range: full-reconstruction-refused\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    if !is_head {
        stream.write_all(body.as_bytes())?;
    }
    Ok(())
}

fn handle_get_head(
    mut stream: TcpStream,
    reader: &mut StreamArchiveReader,
    name_map: &HashMap<String, usize>,
    method: &str,
    target: &str,
    range_hdr: Option<&str>,
    strict_range: bool,
) -> std::io::Result<()> {
    let is_head = method == "HEAD";
    if target == "/raw.pzm" {
        let total = reader.archive_len;
        if let Some(rh) = range_hdr {
            return match parse_range_header(rh, total) {
                Some((start, end)) => {
                    let len = (end - start + 1) as usize;
                    match reader.read_raw_range(start, len) {
                        Ok(slice) => {
                            write!(
                                stream,
                                "HTTP/1.1 206 Partial Content\r\n\
                                 Content-Type: application/octet-stream\r\n\
                                 Accept-Ranges: bytes\r\n\
                                 Access-Control-Allow-Origin: *\r\n\
                                 X-Prism-Range: partial\r\n\
                                 Content-Range: bytes {}-{}/{}\r\n\
                                 Content-Length: {}\r\n\
                                 Connection: close\r\n\r\n",
                                start, end, total, len
                            )?;
                            if !is_head {
                                stream.write_all(&slice)?;
                            }
                            Ok(())
                        }
                        Err(e) => send_status_body(&mut stream, "500 Internal Server Error", &e, is_head),
                    }
                }
                None => send_range_not_satisfiable(&mut stream, total),
            };
        }
        return match reader.read_raw_range(0, total as usize) {
            Ok(all) => {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: application/octet-stream\r\n\
                     Accept-Ranges: bytes\r\n\
                     Access-Control-Allow-Origin: *\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\r\n",
                    all.len()
                )?;
                if !is_head {
                    stream.write_all(&all)?;
                }
                Ok(())
            }
            Err(e) => send_status_body(&mut stream, "500 Internal Server Error", &e, is_head),
        };
    }

    if target == "/" {
        let mut html = String::from(
            "<!doctype html><html><head><meta charset='utf-8'><title>Prism Virtual Mount</title>\
             <style>body{font-family:system-ui,sans-serif;background:#0b101c;color:#e2e8f0;padding:2rem}\
             a{color:#38bdf8;text-decoration:none}table{width:100%;border-collapse:collapse;margin-top:1rem}\
             td,th{padding:8px 12px;border-bottom:1px solid #1e293b;text-align:left;font-family:monospace}</style>\
             </head><body><h2>Prism (.pzm) Zero-Extract Virtual Mount</h2><table>\
             <tr><th>Virtual File</th><th>Formula</th><th>Size</th><th>SHA-256</th></tr>",
        );
        for f in &reader.index.files {
            html.push_str(&format!(
                "<tr><td><a href='/files/{0}'>{1}</a></td><td>{2}</td><td>{3} B</td><td>{4}..</td></tr>",
                uri_encode_path(&f.path),
                html_escape(&f.path),
                f.formula.label(),
                f.original_size,
                &hex_sha256(&f.sha256)[..16]
            ));
        }
        html.push_str("</table></body></html>");
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            html.len()
        )?;
        if !is_head {
            stream.write_all(html.as_bytes())?;
        }
        return Ok(());
    }

    let rel_path = target
        .strip_prefix("/files/")
        .unwrap_or_else(|| target.trim_start_matches('/'));
    let Some(&f_idx) = name_map.get(rel_path) else {
        return send_status_body(&mut stream, "404 Not Found", "Not Found", is_head);
    };
    let entry = &reader.index.files[f_idx];
    let total = entry.original_size;
    let sha_hex = hex_sha256(&entry.sha256);
    let mime = guess_mime(rel_path);
    let is_direct = reader.file_is_direct_chunks(f_idx);

    if let Some(rh) = range_hdr {
        let Some((s, e)) = parse_range_header(rh, total) else {
            return send_range_not_satisfiable(&mut stream, total);
        };
        if strict_range && !is_direct {
            return send_strict_range_refused(&mut stream, rel_path, entry.formula.label(), is_head);
        }
        let len = (e - s + 1) as usize;
        let mode = if is_direct { "partial" } else { "full-reconstruction" };
        if is_head {
            write!(
                stream,
                "HTTP/1.1 206 Partial Content\r\n\
                 Content-Type: {}\r\n\
                 Accept-Ranges: bytes\r\n\
                 Access-Control-Allow-Origin: *\r\n\
                 X-Prism-Range: {}\r\n\
                 ETag: \"{}\"\r\n\
                 Content-Range: bytes {}-{}/{}\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                mime, mode, sha_hex, s, e, total, len
            )?;
            return Ok(());
        }
        let body: Vec<u8> = if is_direct {
            match reader.read_file_range(f_idx, s, len as u64) {
                Ok(FileRangeRead::Partial(bytes)) => bytes,
                // read_file_range only reports this for non-DirectChunks formulas;
                // kept as a defensive fallback against index mutation races.
                Ok(FileRangeRead::NeedsFullReconstruction) => {
                    match extract_slice(reader, f_idx, s, e) {
                        Ok(b) => b,
                        Err(err) => {
                            return send_status_body(
                                &mut stream,
                                "500 Internal Server Error",
                                &err,
                                is_head,
                            )
                        }
                    }
                }
                Err(err) => {
                    return send_status_body(
                        &mut stream,
                        "500 Internal Server Error",
                        &err,
                        is_head,
                    )
                }
            }
        } else {
            match extract_slice(reader, f_idx, s, e) {
                Ok(b) => b,
                Err(err) => {
                    return send_status_body(
                        &mut stream,
                        "500 Internal Server Error",
                        &err,
                        is_head,
                    )
                }
            }
        };
        write!(
            stream,
            "HTTP/1.1 206 Partial Content\r\n\
             Content-Type: {}\r\n\
             Accept-Ranges: bytes\r\n\
             Access-Control-Allow-Origin: *\r\n\
             X-Prism-Range: {}\r\n\
             ETag: \"{}\"\r\n\
             Content-Range: bytes {}-{}/{}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n",
            mime, mode, sha_hex, s, e, total, body.len()
        )?;
        stream.write_all(&body)?;
        return Ok(());
    }

    match reader.extract_file_by_index(f_idx) {
        Ok(bytes) => {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: {}\r\n\
                 Accept-Ranges: bytes\r\n\
                 Access-Control-Allow-Origin: *\r\n\
                 ETag: \"{}\"\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                mime,
                sha_hex,
                bytes.len()
            )?;
            if !is_head {
                stream.write_all(&bytes)?;
            }
            Ok(())
        }
        Err(err) => send_status_body(&mut stream, "500 Internal Server Error", &err, is_head),
    }
}

fn extract_slice(
    reader: &mut StreamArchiveReader,
    f_idx: usize,
    s: u64,
    e: u64,
) -> Result<Vec<u8>, String> {
    let bytes = reader.extract_file_by_index(f_idx)?;
    bytes
        .get(s as usize..=e as usize)
        .map(|slice| slice.to_vec())
        .ok_or_else(|| "range slice out of bounds after extraction".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_vm::archive_reader::FileFormula;

    #[test]
    fn range_closed_window() {
        assert_eq!(parse_range_header("bytes=0-99", 1000), Some((0, 99)));
        assert_eq!(parse_range_header("bytes=500-599", 1000), Some((500, 599)));
    }

    #[test]
    fn range_open_ended() {
        assert_eq!(parse_range_header("bytes=990-", 1000), Some((990, 999)));
        assert_eq!(parse_range_header("bytes=0-", 1000), Some((0, 999)));
    }

    #[test]
    fn range_suffix() {
        assert_eq!(parse_range_header("bytes=-28", 1000), Some((972, 999)));
        assert_eq!(parse_range_header("bytes=-1", 1000), Some((999, 999)));
        // Suffix longer than the file clamps to the whole file.
        assert_eq!(parse_range_header("bytes=-5000", 1000), Some((0, 999)));
    }

    #[test]
    fn range_end_clamped_to_eof() {
        assert_eq!(parse_range_header("bytes=900-99999", 1000), Some((900, 999)));
    }

    #[test]
    fn range_unsatisfiable() {
        assert_eq!(parse_range_header("bytes=1000-", 1000), None);
        assert_eq!(parse_range_header("bytes=1000-1001", 1000), None);
        assert_eq!(parse_range_header("bytes=2000-3000", 1000), None);
        assert_eq!(parse_range_header("bytes=-0", 1000), None);
        assert_eq!(parse_range_header("bytes=0-0", 0), None);
        assert_eq!(parse_range_header("bytes=-5", 0), None);
    }

    #[test]
    fn range_malformed() {
        assert_eq!(parse_range_header("bytes=50-10", 1000), None);
        assert_eq!(parse_range_header("items=0-9", 1000), None);
        assert_eq!(parse_range_header("bytes=abc-def", 1000), None);
        assert_eq!(parse_range_header("bytes=", 1000), None);
        assert_eq!(parse_range_header("bytes=-", 1000), None);
        assert_eq!(parse_range_header("", 1000), None);
        assert_eq!(parse_range_header("bytes=99999999999999999999999999-", 1000), None);
    }

    #[test]
    fn range_first_of_multi_and_whitespace_and_case() {
        assert_eq!(parse_range_header("bytes=0-9, 20-29", 1000), Some((0, 9)));
        assert_eq!(parse_range_header(" Bytes=10-19 ", 1000), Some((10, 19)));
        assert_eq!(parse_range_header("bytes= 10 - 19 ", 1000), Some((10, 19)));
    }

    #[test]
    fn percent_decode_rules() {
        assert_eq!(percent_decode("/files/a%20b.txt"), "/files/a b.txt");
        assert_eq!(percent_decode("%2F"), "/");
        assert_eq!(percent_decode("%2f"), "/");
        assert_eq!(percent_decode("100%zz"), "100%zz");
        assert_eq!(percent_decode("trailing%"), "trailing%");
        assert_eq!(percent_decode("partial%4"), "partial%4");
    }

    #[test]
    fn uri_encode_keeps_separators() {
        assert_eq!(uri_encode_path("a b/c&d.txt"), "a%20b/c%26d.txt");
        assert_eq!(uri_encode_path("plain-name_1.txt"), "plain-name_1.txt");
    }

    #[test]
    fn depth_parsing() {
        assert_eq!(parse_depth("0"), DavDepth::Zero);
        assert_eq!(parse_depth(" 1 "), DavDepth::One);
        assert_eq!(parse_depth("infinity"), DavDepth::Infinity);
        assert_eq!(parse_depth("1,noroot"), DavDepth::One);
        assert_eq!(parse_depth("garbage"), DavDepth::One);
        assert_eq!(parse_depth(""), DavDepth::One);
    }

    #[test]
    fn path_normalization() {
        assert_eq!(normalize_path("/"), "");
        assert_eq!(normalize_path("/a//b/"), "a/b");
        assert_eq!(normalize_path("/a/./b"), "a/b");
        assert_eq!(normalize_path("/a/../b"), "a/../b");
        assert_eq!(normalize_path(""), "");
    }

    fn entry(path: &str) -> FileEntry {
        FileEntry {
            path: path.to_string(),
            original_size: 0,
            mode: 0,
            mtime: 0,
            sha256: [0; 32],
            formula: FileFormula::DirectChunks(vec![]),
        }
    }

    #[test]
    fn name_map_first_wins_and_looks_up() {
        let files = vec![entry("a.txt"), entry("b/c.txt"), entry("a.txt")];
        let map = build_name_map(&files);
        assert_eq!(map.get("a.txt"), Some(&0));
        assert_eq!(map.get("b/c.txt"), Some(&1));
        assert_eq!(map.get("missing"), None);
    }

    #[test]
    fn strict_header_parsing() {
        assert_eq!(parse_strict_header("1"), Some(true));
        assert_eq!(parse_strict_header(" true "), Some(true));
        assert_eq!(parse_strict_header("YES"), Some(true));
        assert_eq!(parse_strict_header("0"), Some(false));
        assert_eq!(parse_strict_header("false"), Some(false));
        assert_eq!(parse_strict_header("no"), Some(false));
        assert_eq!(parse_strict_header("maybe"), None);
    }

    #[test]
    fn relative_to_prefix_rules() {
        assert_eq!(relative_to("a/b.txt", ""), Some("a/b.txt"));
        assert_eq!(relative_to("a/b.txt", "a"), Some("b.txt"));
        assert_eq!(relative_to("ab.txt", "a"), None);
        assert_eq!(relative_to("a", "a"), None);
    }
}
