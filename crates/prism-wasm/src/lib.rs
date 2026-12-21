#![deny(unsafe_op_in_unsafe_fn)]

//! Safe-Rust WebAssembly universal `.pzm` decoder & inspector (`wasm32-unknown-unknown`).
//! Uses a global mutex-protected scratch arena (`#![deny(unsafe_op_in_unsafe_fn)]`) so the
//! browser host passes byte offsets/handles with zero `unsafe` pointer dereferencing.

use std::sync::Mutex;

use prism_isa::{
    crc32_ieee, hex_sha256, read_varint, sha256, DagRecipe, IsaError, MAX_CLUSTER_WORKING_SET,
    PZM_FLAG_ENCRYPTED, PZM_FLAG_PARITY, PZM_MAGIC_TAIL,
};
use prism_vm::archive_reader::{FileFormula, MemoryArchiveReader};
use prism_vm::execute_cluster_frame;

/// Header flag bit `0x04`: archive carries extended filesystem metadata in `FileEntry::mode`.
pub const PZM_FLAG_EXT_FS_METADATA: u32 = 0x0000_0004;
const MODE_TYPE_MASK: u32 = 0o170000;
const MODE_TYPE_DIR: u32 = 0o040000;
const MODE_TYPE_SYMLINK: u32 = 0o120000;

/// Resource limits enforced before decoding crafted archives in WASM linear memory.
pub const MAX_ARCHIVE_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_INDEX_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_CLUSTER_COUNT: usize = 65_536;
pub const MAX_CHUNK_COUNT: usize = 262_144;
pub const MAX_FILE_COUNT: usize = 131_072;
pub const MAX_PATH_BYTES: usize = 4_096;
pub const MAX_EXTRACT_BYTES: u64 = 256 * 1024 * 1024;
const MAX_FORMULA_DEPTH: usize = 32;

/// Status codes returned by `prism_last_status()`.
pub const STATUS_OK_EMPTY: u32 = 0;
pub const STATUS_OK_PARTIAL: u32 = 1;
pub const STATUS_OK_FULL_RECONSTRUCTION: u32 = 2;
pub const STATUS_ERR_GENERIC: u32 = 3;
pub const STATUS_ERR_RANGE_UNSUPPORTED: u32 = 4;
pub const STATUS_ERR_LIMIT_EXCEEDED: u32 = 5;
pub const STATUS_ERR_AUTH: u32 = 6;

struct WasmSession {
    archive_buf: Vec<u8>,
    result_buf: Vec<u8>,
    last_error: String,
    last_status: u32,
}

static SESSION: Mutex<WasmSession> = Mutex::new(WasmSession {
    archive_buf: Vec::new(),
    result_buf: Vec::new(),
    last_error: String::new(),
    last_status: STATUS_OK_EMPTY,
});

#[derive(Debug)]
struct WasmErr {
    status: u32,
    message: String,
}

impl WasmErr {
    fn generic(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_GENERIC,
            message: msg.into(),
        }
    }
    fn limit(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_LIMIT_EXCEEDED,
            message: msg.into(),
        }
    }
    fn range_unsupported(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_RANGE_UNSUPPORTED,
            message: msg.into(),
        }
    }
    fn from_isa(err: IsaError) -> Self {
        let status = match err {
            IsaError::AuthRequired | IsaError::AuthFailed => STATUS_ERR_AUTH,
            IsaError::TooManyNodes(_)
            | IsaError::TooManyInputs(_)
            | IsaError::WorkingSetExceeded { .. } => STATUS_ERR_LIMIT_EXCEEDED,
            _ => STATUS_ERR_GENERIC,
        };
        Self {
            status,
            message: err.to_string(),
        }
    }
}

fn stream_class_name(id: u8) -> &'static str {
    match id {
        0 => "SemiStructuredText",
        1 => "ProseAndCode",
        2 => "ImagePixels",
        3 => "TypedNumericBinary",
        4 => "ExecutableCode",
        5 => "ReplayResiduals",
        6 => "GenericBinary",
        7 => "JpegDctGrid",
        _ => "GenericBinary",
    }
}

fn classify_entry_kind(path: &str, mode: u32) -> &'static str {
    let ty = mode & MODE_TYPE_MASK;
    if ty == MODE_TYPE_SYMLINK {
        "symlink"
    } else if ty == MODE_TYPE_DIR || path.ends_with('/') {
        "dir"
    } else {
        "file"
    }
}

fn is_safe_relative_path(entry_path: &str) -> bool {
    if entry_path.is_empty()
        || entry_path.contains('\0')
        || entry_path.contains('\\')
        || entry_path.starts_with('/')
    {
        return false;
    }
    let bytes = entry_path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    let trimmed = entry_path.trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    let mut normal_count = 0usize;
    for part in trimmed.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            return false;
        }
        normal_count += 1;
    }
    normal_count > 0
}

fn push_u64(s: &mut String, mut v: u64) {
    if v == 0 {
        s.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut p = 20usize;
    while v > 0 {
        p -= 1;
        digits[p] = b'0' + ((v % 10) as u8);
        v /= 10;
    }
    for &b in &digits[p..] {
        s.push(b as char);
    }
}

fn push_json_string(s: &mut String, text: &str) {
    s.push('"');
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for ch in text.chars() {
        match ch {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\u{0008}' => s.push_str("\\b"),
            '\u{000C}' => s.push_str("\\f"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if c.is_control() => {
                let v = c as u32;
                s.push_str("\\u00");
                s.push(HEX[((v >> 4) & 0xF) as usize] as char);
                s.push(HEX[(v & 0xF) as usize] as char);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

fn set_error(guard: &mut WasmSession, err: WasmErr) {
    guard.last_status = err.status;
    guard.last_error = err.message.clone();
    guard.result_buf = err.message.into_bytes();
}

/// Read canonical varint bounded to `u32` (never truncates silently on 32-bit or 64-bit targets).
fn read_varint_u32_checked(buf: &[u8], cur: &mut usize) -> Result<u32, WasmErr> {
    let v = read_varint(buf, cur).map_err(WasmErr::from_isa)?;
    u32::try_from(v).map_err(|_| WasmErr::generic("varint exceeds u32"))
}

fn read_varint_usize_checked(buf: &[u8], cur: &mut usize) -> Result<usize, WasmErr> {
    let v = read_varint(buf, cur).map_err(WasmErr::from_isa)?;
    usize::try_from(v).map_err(|_| WasmErr::limit("varint exceeds addressable usize"))
}

fn prevalidate_formula(
    buf: &[u8],
    cur: &mut usize,
    chunk_count: usize,
    depth: usize,
) -> Result<(), WasmErr> {
    if depth > MAX_FORMULA_DEPTH {
        return Err(WasmErr::limit("FileFormula nesting exceeds max depth"));
    }
    let tag = *buf
        .get(*cur)
        .ok_or_else(|| WasmErr::generic("unexpected EOF in FileFormula tag"))?;
    *cur += 1;
    let check_chunk = |cid: u32| -> Result<(), WasmErr> {
        if (cid as usize) >= chunk_count {
            return Err(WasmErr::generic("FileFormula chunk_id out of bounds"));
        }
        Ok(())
    };
    match tag {
        0 => {
            let n = read_varint_usize_checked(buf, cur)?;
            if n > MAX_CHUNK_COUNT {
                return Err(WasmErr::limit("DirectChunks count exceeds limit"));
            }
            for _ in 0..n {
                check_chunk(read_varint_u32_checked(buf, cur)?)?;
            }
        }
        1 => {
            let n = read_varint_usize_checked(buf, cur)?;
            if n > MAX_CHUNK_COUNT {
                return Err(WasmErr::limit("PeeledDeflate chunk count exceeds limit"));
            }
            for _ in 0..n {
                check_chunk(read_varint_u32_checked(buf, cur)?)?;
            }
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledDeflate original_len exceeds limit"));
            }
        }
        2 => {
            if cur.checked_add(1).map_or(true, |e| e > buf.len()) {
                return Err(WasmErr::generic("unexpected EOF in PeeledPng"));
            }
            *cur += 1; // bpp
            let _ = read_varint_u32_checked(buf, cur)?; // stride_bytes
            if cur.checked_add(1).map_or(true, |e| e > buf.len()) {
                return Err(WasmErr::generic("unexpected EOF in PeeledPng"));
            }
            *cur += 1; // ycocg
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let n = read_varint_usize_checked(buf, cur)?;
            if n > MAX_CHUNK_COUNT {
                return Err(WasmErr::limit("PeeledPng chunk count exceeds limit"));
            }
            for _ in 0..n {
                check_chunk(read_varint_u32_checked(buf, cur)?)?;
            }
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledPng original_len exceeds limit"));
            }
        }
        3 => {
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let n = read_varint_usize_checked(buf, cur)?;
            if n > MAX_FILE_COUNT {
                return Err(WasmErr::limit("PeeledZip entry count exceeds limit"));
            }
            for _ in 0..n {
                check_chunk(read_varint_u32_checked(buf, cur)?)?;
                let _ = read_varint_u32_checked(buf, cur)?;
                let _ = read_varint_u32_checked(buf, cur)?;
                if *cur >= buf.len() {
                    return Err(WasmErr::generic("unexpected EOF in PeeledZip entry"));
                }
                *cur += 1; // is_deflated
                prevalidate_formula(buf, cur, chunk_count, depth + 1)?;
                let has_rc = *buf
                    .get(*cur)
                    .ok_or_else(|| WasmErr::generic("unexpected EOF in PeeledZip recipe flag"))?;
                *cur += 1;
                if has_rc != 0 {
                    check_chunk(read_varint_u32_checked(buf, cur)?)?;
                }
                let _ = read_varint_u32_checked(buf, cur)?;
            }
            let _ = read_varint_u32_checked(buf, cur)?;
            let _ = read_varint_u32_checked(buf, cur)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledZip original_len exceeds limit"));
            }
        }
        4 => {
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let n = read_varint_usize_checked(buf, cur)?;
            if n > MAX_CHUNK_COUNT {
                return Err(WasmErr::limit("PeeledPdf segment count exceeds limit"));
            }
            for _ in 0..n {
                let _ = read_varint_u32_checked(buf, cur)?;
                let _ = read_varint_u32_checked(buf, cur)?;
                let cn = read_varint_usize_checked(buf, cur)?;
                if cn > MAX_CHUNK_COUNT {
                    return Err(WasmErr::limit("PeeledPdf chunk count exceeds limit"));
                }
                for _ in 0..cn {
                    check_chunk(read_varint_u32_checked(buf, cur)?)?;
                }
                check_chunk(read_varint_u32_checked(buf, cur)?)?;
                let _ = read_varint_u32_checked(buf, cur)?;
            }
            let _ = read_varint_u32_checked(buf, cur)?;
            let _ = read_varint_u32_checked(buf, cur)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledPdf original_len exceeds limit"));
            }
        }
        5 => {
            for _ in 0..10 {
                check_chunk(read_varint_u32_checked(buf, cur)?)?;
            }
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledJpeg original_len exceeds limit"));
            }
        }
        6 => {
            let ncomp = read_varint_usize_checked(buf, cur)?;
            if ncomp == 0 || ncomp > 4 {
                return Err(WasmErr::generic("invalid PeeledJpegV2 component count"));
            }
            for _ in 0..ncomp {
                let cn = read_varint_usize_checked(buf, cur)?;
                if cn > MAX_CHUNK_COUNT {
                    return Err(WasmErr::limit("PeeledJpegV2 grid chunk count exceeds limit"));
                }
                for _ in 0..cn {
                    check_chunk(read_varint_u32_checked(buf, cur)?)?;
                }
            }
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledJpegV2 original_len exceeds limit"));
            }
        }
        7 => {
            check_chunk(read_varint_u32_checked(buf, cur)?)?;
            let n = read_varint_usize_checked(buf, cur)?;
            if n > MAX_FILE_COUNT {
                return Err(WasmErr::limit("PeeledTar entry count exceeds limit"));
            }
            for _ in 0..n {
                let _ = read_varint_u32_checked(buf, cur)?;
                let _ = read_varint_u32_checked(buf, cur)?;
                prevalidate_formula(buf, cur, chunk_count, depth + 1)?;
                let _ = read_varint_u32_checked(buf, cur)?;
            }
            let _ = read_varint_u32_checked(buf, cur)?;
            let _ = read_varint_u32_checked(buf, cur)?;
            let orig = read_varint_u32_checked(buf, cur)? as u64;
            if orig > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("PeeledTar original_len exceeds limit"));
            }
        }
        _ => return Err(WasmErr::generic("unknown FileFormula tag (archive is corrupt or needs a newer Prism)")),
    }
    Ok(())
}

/// Strictly pre-validate raw archive envelope + decoded index bytes using checked arithmetic
/// before delegating to `MemoryArchiveReader::open`, preventing 32-bit `usize` wrapping/panics
/// and OOM traps inside `wasm32-unknown-unknown`.
fn open_reader_checked(archive: &[u8]) -> Result<MemoryArchiveReader<'_>, WasmErr> {
    if archive.len() > MAX_ARCHIVE_BYTES {
        return Err(WasmErr::limit("archive exceeds WASM size limit"));
    }
    if archive.len() < 36 {
        return Err(WasmErr::from_isa(IsaError::UnexpectedEof));
    }
    let header = prism_isa::parse_header_v1(archive).map_err(WasmErr::from_isa)?;
    if header.is_encrypted() {
        if archive.len() < header.data_offset + 28 {
            return Err(WasmErr::from_isa(IsaError::UnexpectedEof));
        }
        return Err(WasmErr::from_isa(IsaError::AuthRequired));
    }
    let header_len = 8usize;
    let fstart = archive.len() - 28;
    if archive[archive.len() - 4..] != PZM_MAGIC_TAIL {
        return Err(WasmErr::from_isa(IsaError::InvalidMagic));
    }
    let idx_offset_u64 = u64::from_le_bytes([
        archive[fstart],
        archive[fstart + 1],
        archive[fstart + 2],
        archive[fstart + 3],
        archive[fstart + 4],
        archive[fstart + 5],
        archive[fstart + 6],
        archive[fstart + 7],
    ]);
    let idx_comp_len_u64 = u64::from_le_bytes([
        archive[fstart + 8],
        archive[fstart + 9],
        archive[fstart + 10],
        archive[fstart + 11],
        archive[fstart + 12],
        archive[fstart + 13],
        archive[fstart + 14],
        archive[fstart + 15],
    ]);
    let idx_raw_len = u32::from_le_bytes([
        archive[fstart + 16],
        archive[fstart + 17],
        archive[fstart + 18],
        archive[fstart + 19],
    ]);
    let idx_crc = u32::from_le_bytes([
        archive[fstart + 20],
        archive[fstart + 21],
        archive[fstart + 22],
        archive[fstart + 23],
    ]);

    if (idx_raw_len as usize) > MAX_INDEX_BYTES {
        return Err(WasmErr::limit("index uncompressed size exceeds limit"));
    }
    let idx_offset =
        usize::try_from(idx_offset_u64).map_err(|_| WasmErr::generic("index offset overflow"))?;
    let idx_comp_len = usize::try_from(idx_comp_len_u64)
        .map_err(|_| WasmErr::generic("index length overflow"))?;
    if idx_offset < header_len
        || idx_offset
            .checked_add(idx_comp_len)
            .map_or(true, |end| end > fstart)
    {
        return Err(WasmErr::generic("index frame out of bounds"));
    }

    let idx_disk_frame = &archive[idx_offset..idx_offset + idx_comp_len];
    if crc32_ieee(idx_disk_frame) != idx_crc {
        return Err(WasmErr::from_isa(IsaError::ChecksumMismatch));
    }

    // Pre-verify index DAG recipe against MAX_INDEX_BYTES before decoding it.
    let mut rcur = 0usize;
    let idx_recipe = DagRecipe::decode(idx_disk_frame, &mut rcur).map_err(WasmErr::from_isa)?;
    let idx_working = idx_recipe
        .verify(idx_disk_frame.len() - rcur)
        .map_err(WasmErr::from_isa)?;
    if idx_working > MAX_INDEX_BYTES {
        return Err(WasmErr::limit("index DAG working set exceeds limit"));
    }

    let idx_bytes = execute_cluster_frame(idx_disk_frame).map_err(WasmErr::from_isa)?;
    if idx_bytes.len() != idx_raw_len as usize {
        return Err(WasmErr::generic("index decoded length mismatch"));
    }
    if idx_bytes.len() > MAX_INDEX_BYTES {
        return Err(WasmErr::limit("decoded index exceeds limit"));
    }
    prevalidate_index_bytes(&idx_bytes, header_len, idx_offset)?;

    MemoryArchiveReader::open(archive).map_err(WasmErr::from_isa)
}

fn prevalidate_index_bytes(
    buf: &[u8],
    header_len: usize,
    idx_offset: usize,
) -> Result<(), WasmErr> {
    let mut cur = 0usize;
    let num_clusters = read_varint_usize_checked(buf, &mut cur)?;
    if num_clusters > MAX_CLUSTER_COUNT {
        return Err(WasmErr::limit("cluster count exceeds limit"));
    }
    let mut cluster_raw_lens = Vec::with_capacity(num_clusters.min(4096));
    for _ in 0..num_clusters {
        let file_offset = read_varint(buf, &mut cur).map_err(WasmErr::from_isa)?;
        let comp_len = read_varint_u32_checked(buf, &mut cur)? as u64;
        let uncomp_len = read_varint_u32_checked(buf, &mut cur)? as usize;
        if cur.checked_add(5).map_or(true, |end| end > buf.len()) {
            return Err(WasmErr::from_isa(IsaError::UnexpectedEof));
        }
        cur += 5;
        if file_offset < header_len as u64
            || file_offset
                .checked_add(comp_len)
                .map_or(true, |end| end > idx_offset as u64)
        {
            return Err(WasmErr::generic("cluster descriptor byte range out of bounds"));
        }
        if uncomp_len > MAX_CLUSTER_WORKING_SET {
            return Err(WasmErr::limit("cluster uncompressed length exceeds limit"));
        }
        cluster_raw_lens.push(uncomp_len);
    }

    let num_chunks = read_varint_usize_checked(buf, &mut cur)?;
    if num_chunks > MAX_CHUNK_COUNT {
        return Err(WasmErr::limit("chunk count exceeds limit"));
    }
    for _ in 0..num_chunks {
        let cluster_id = read_varint_usize_checked(buf, &mut cur)?;
        let offset = read_varint_u32_checked(buf, &mut cur)? as usize;
        let len = read_varint_u32_checked(buf, &mut cur)? as usize;
        let cl_len = *cluster_raw_lens
            .get(cluster_id)
            .ok_or_else(|| WasmErr::generic("chunk cluster_id out of bounds"))?;
        if offset.checked_add(len).map_or(true, |end| end > cl_len) {
            return Err(WasmErr::generic("chunk slice exceeds cluster bounds"));
        }
    }

    let num_files = read_varint_usize_checked(buf, &mut cur)?;
    if num_files > MAX_FILE_COUNT {
        return Err(WasmErr::limit("file count exceeds limit"));
    }
    for _ in 0..num_files {
        let plen = read_varint_usize_checked(buf, &mut cur)?;
        if plen > MAX_PATH_BYTES {
            return Err(WasmErr::limit("entry path length exceeds limit"));
        }
        let path_end = cur
            .checked_add(plen)
            .ok_or_else(|| WasmErr::from_isa(IsaError::UnexpectedEof))?;
        if path_end > buf.len() {
            return Err(WasmErr::from_isa(IsaError::UnexpectedEof));
        }
        core::str::from_utf8(&buf[cur..path_end])
            .map_err(|_| WasmErr::generic("non-UTF8 file path"))?;
        cur = path_end;

        let _orig_size = read_varint(buf, &mut cur).map_err(WasmErr::from_isa)?;
        let _mode = read_varint_u32_checked(buf, &mut cur)?;
        let _mtime = read_varint(buf, &mut cur).map_err(WasmErr::from_isa)?;
        let sha_end = cur
            .checked_add(32)
            .ok_or_else(|| WasmErr::from_isa(IsaError::UnexpectedEof))?;
        if sha_end > buf.len() {
            return Err(WasmErr::from_isa(IsaError::UnexpectedEof));
        }
        cur = sha_end;
        prevalidate_formula(buf, &mut cur, num_chunks, 0)?;
    }

    Ok(())
}

/// Prepare `len` bytes of `.pzm` archive upload space and return its linear-memory pointer.
/// Returns null if `len > MAX_ARCHIVE_BYTES` or allocation fails (never traps/OOMs).
#[no_mangle]
pub extern "C" fn prism_prepare_archive(len: usize) -> *mut u8 {
    let mut guard = SESSION.lock().unwrap();
    if len > MAX_ARCHIVE_BYTES {
        set_error(&mut guard, WasmErr::limit("archive exceeds MAX_ARCHIVE_BYTES"));
        return core::ptr::null_mut();
    }
    guard.archive_buf.clear();
    if guard.archive_buf.try_reserve_exact(len).is_err() {
        set_error(&mut guard, WasmErr::limit("failed to allocate archive buffer"));
        return core::ptr::null_mut();
    }
    guard.archive_buf.resize(len, 0);
    guard.last_status = STATUS_OK_EMPTY;
    guard.last_error.clear();
    guard.archive_buf.as_mut_ptr()
}

/// Pointer to the latest JSON or extracted file bytes inside WASM linear memory.
#[no_mangle]
pub extern "C" fn prism_result_ptr() -> *const u8 {
    let guard = SESSION.lock().unwrap();
    guard.result_buf.as_ptr()
}

/// Byte length of the latest JSON or extracted file output.
#[no_mangle]
pub extern "C" fn prism_result_len() -> usize {
    let guard = SESSION.lock().unwrap();
    guard.result_buf.len()
}

/// Status code from the most recent WASM call (see `STATUS_*` constants).
#[no_mangle]
pub extern "C" fn prism_last_status() -> u32 {
    let guard = SESSION.lock().unwrap();
    guard.last_status
}

/// Parse the loaded `.pzm` footer + compressed directory index in `O(1)`, populate `result_buf`
/// with full JSON metadata (header flags, clusters, DAG recipes, files, ext fs metadata, SHA-256),
/// and return `1` on success or `0` on error (putting the error message in `result_buf`).
#[no_mangle]
pub extern "C" fn prism_inspect_loaded() -> u32 {
    let mut guard = SESSION.lock().unwrap();
    match build_inspect_json(&guard.archive_buf) {
        Ok(json) => {
            guard.result_buf = json.into_bytes();
            guard.last_error.clear();
            guard.last_status = STATUS_OK_PARTIAL;
            1
        }
        Err(err) => {
            set_error(&mut guard, err);
            0
        }
    }
}

/// Extract a single file (`file_idx`) in `O(file_clusters)` random access, verify its 256-bit
/// SHA-256 digest in WebAssembly, place the bit-exact reconstructed bytes into `result_buf`, and
/// return `1` on success (`0` on error).
#[no_mangle]
pub extern "C" fn prism_extract_file(file_idx: usize) -> u32 {
    let mut guard = SESSION.lock().unwrap();
    let res = (|| -> Result<Vec<u8>, WasmErr> {
        let reader = open_reader_checked(&guard.archive_buf)?;
        let entry = reader
            .index
            .files
            .get(file_idx)
            .ok_or_else(|| WasmErr::generic("file index out of bounds"))?;
        if entry.original_size > MAX_EXTRACT_BYTES {
            return Err(WasmErr::limit("file size exceeds MAX_EXTRACT_BYTES"));
        }
        reader.extract_file(file_idx).map_err(WasmErr::from_isa)
    })();
    match res {
        Ok(bytes) => {
            guard.result_buf = bytes;
            guard.last_error.clear();
            guard.last_status = STATUS_OK_FULL_RECONSTRUCTION;
            1
        }
        Err(err) => {
            set_error(&mut guard, err);
            0
        }
    }
}

/// Reads `[start, start+len)` of file `file_idx` from the loaded archive,
/// decoding only the clusters overlapped by that window, and places the bytes
/// in `result_buf`. Returns the number of bytes written (clamped at EOF), or
/// `0` on error with the message in `result_buf`/`last_error`. A successful
/// zero-length read (`len == 0` or `start == file_size`) also returns `0` but
/// leaves `result_buf` empty, no error set, and `prism_last_status() == STATUS_OK_PARTIAL`.
/// Only `DirectChunks` files support partial reads in this entry point — use
/// `prism_read_range_ex(..., 0)` for automatic full-reconstruction fallback.
#[no_mangle]
pub extern "C" fn prism_read_range(file_idx: usize, start: usize, len: usize) -> u32 {
    prism_read_range_ex(file_idx, start, len, 1)
}

/// Extended range read with explicit `strict` flag and status reporting via `prism_last_status()`:
/// - `strict != 0`: refuses non-`DirectChunks` formulas with `STATUS_ERR_RANGE_UNSUPPORTED`.
/// - `strict == 0`: falls back to full reconstruction + slice with `STATUS_OK_FULL_RECONSTRUCTION`.
/// - `DirectChunks`: decodes only overlapping clusters with `STATUS_OK_PARTIAL`.
#[no_mangle]
pub extern "C" fn prism_read_range_ex(file_idx: usize, start: usize, len: usize, strict: u32) -> u32 {
    let mut guard = SESSION.lock().unwrap();
    let res = (|| -> Result<(Vec<u8>, u32), WasmErr> {
        let reader = open_reader_checked(&guard.archive_buf)?;
        read_range_impl(&reader, file_idx, start as u64, len as u64, strict != 0)
    })();
    match res {
        Ok((bytes, status)) => {
            let n = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
            guard.result_buf = bytes;
            guard.last_error.clear();
            guard.last_status = status;
            n
        }
        Err(err) => {
            set_error(&mut guard, err);
            0
        }
    }
}

fn read_range_impl(
    reader: &MemoryArchiveReader,
    file_idx: usize,
    start: u64,
    len: u64,
    strict: bool,
) -> Result<(Vec<u8>, u32), WasmErr> {
    let entry = reader
        .index
        .files
        .get(file_idx)
        .ok_or_else(|| WasmErr::generic("file index out of bounds"))?;
    let total = entry.original_size;
    if start > total {
        return Err(WasmErr::generic(format!(
            "range start {} beyond EOF ({})",
            start, total
        )));
    }
    let end = start.saturating_add(len).min(total);
    let out_len = end - start;
    if out_len > MAX_EXTRACT_BYTES {
        return Err(WasmErr::limit("range length exceeds MAX_EXTRACT_BYTES"));
    }

    match &entry.formula {
        FileFormula::DirectChunks(ids) => {
            let bytes = read_direct_range(reader, file_idx, ids, total, entry.sha256, start, end)?;
            Ok((bytes, STATUS_OK_PARTIAL))
        }
        other => {
            if strict {
                return Err(WasmErr::range_unsupported(format!(
                    "prism_read_range: file {} ({}) uses {} formula; partial reads require DirectChunks -- use prism_extract_file for full reconstruction",
                    file_idx,
                    entry.path,
                    other.label()
                )));
            }
            if total > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("file size exceeds MAX_EXTRACT_BYTES"));
            }
            let full = reader.extract_file(file_idx).map_err(WasmErr::from_isa)?;
            let s = usize::try_from(start).map_err(|_| WasmErr::generic("range start overflow"))?;
            let e = usize::try_from(end).map_err(|_| WasmErr::generic("range end overflow"))?;
            let slice = full
                .get(s..e)
                .ok_or_else(|| WasmErr::generic("range slice exceeds reconstructed file"))?;
            Ok((slice.to_vec(), STATUS_OK_FULL_RECONSTRUCTION))
        }
    }
}

fn read_direct_range(
    reader: &MemoryArchiveReader,
    file_idx: usize,
    chunk_ids: &[u32],
    total: u64,
    expected_sha256: [u8; 32],
    start: u64,
    end: u64,
) -> Result<Vec<u8>, WasmErr> {
    let out_len =
        usize::try_from(end - start).map_err(|_| WasmErr::limit("range output overflow"))?;
    let mut sum_check: u64 = 0;
    for &cid in chunk_ids {
        let ch = reader
            .index
            .chunks
            .get(cid as usize)
            .ok_or_else(|| WasmErr::generic(format!("chunk_id {} out of bounds", cid)))?;
        sum_check = sum_check
            .checked_add(ch.len as u64)
            .ok_or_else(|| WasmErr::generic("DirectChunks length overflow"))?;
    }
    if sum_check != total {
        return Err(WasmErr::generic(format!(
            "DirectChunks length {} does not match file size {}",
            sum_check, total
        )));
    }

    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|_| WasmErr::limit("failed to allocate range output buffer"))?;
    out.resize(out_len, 0);

    let mut cache: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut file_off: u64 = 0;
    for &cid in chunk_ids {
        let ch = reader.index.chunks[cid as usize];
        let chunk_end = file_off
            .checked_add(ch.len as u64)
            .ok_or_else(|| WasmErr::generic("chunk offset overflow"))?;
        let ov_start = start.max(file_off);
        let ov_end = end.min(chunk_end);
        if ov_start < ov_end {
            let cluster_id = ch.cluster_id;
            let pos = cache.iter().position(|(id, _)| *id == cluster_id);
            let cluster = match pos {
                Some(i) => &cache[i].1,
                None => {
                    let cd = reader
                        .index
                        .clusters
                        .get(cluster_id as usize)
                        .ok_or_else(|| WasmErr::generic("cluster_id out of bounds"))?;
                    if (cd.uncompressed_len as usize) > MAX_CLUSTER_WORKING_SET {
                        return Err(WasmErr::limit("cluster exceeds MAX_CLUSTER_WORKING_SET"));
                    }
                    let decoded = reader
                        .decode_cluster(cluster_id as usize)
                        .map_err(WasmErr::from_isa)?;
                    cache.push((cluster_id, decoded));
                    &cache.last().unwrap().1
                }
            };
            let rel_s = usize::try_from(ov_start - file_off)
                .map_err(|_| WasmErr::generic("chunk offset overflow"))?;
            let rel_e = usize::try_from(ov_end - file_off)
                .map_err(|_| WasmErr::generic("chunk offset overflow"))?;
            let cs = (ch.offset_in_cluster as usize)
                .checked_add(rel_s)
                .ok_or_else(|| WasmErr::generic("cluster slice start overflow"))?;
            let ce = (ch.offset_in_cluster as usize)
                .checked_add(rel_e)
                .ok_or_else(|| WasmErr::generic("cluster slice end overflow"))?;
            let slice = cluster.get(cs..ce).ok_or_else(|| {
                WasmErr::generic(format!(
                    "chunk slice {}..{} exceeds cluster {} ({} B)",
                    cs,
                    ce,
                    cluster_id,
                    cluster.len()
                ))
            })?;
            let dst = usize::try_from(ov_start - start)
                .map_err(|_| WasmErr::generic("dst offset overflow"))?;
            out[dst..dst + slice.len()].copy_from_slice(slice);
        }
        file_off = chunk_end;
    }

    if start == 0 && (end - start) == total && sha256(&out) != expected_sha256 {
        return Err(WasmErr::generic(format!(
            "SHA-256 mismatch on whole-file range for file #{}",
            file_idx
        )));
    }
    Ok(out)
}

/// Verify every cluster CRC32 and every file's 256-bit SHA-256 across the entire loaded `.pzm`
/// archive, returning the number of verified files (`> 0`) or `0` on failure.
#[no_mangle]
pub extern "C" fn prism_verify_all() -> u32 {
    let mut guard = SESSION.lock().unwrap();
    let res = (|| -> Result<u32, WasmErr> {
        let reader = open_reader_checked(&guard.archive_buf)?;
        let mut cache: Vec<Option<Vec<u8>>> = vec![None; reader.index.clusters.len()];
        for (idx, entry) in reader.index.files.iter().enumerate() {
            if entry.original_size > MAX_EXTRACT_BYTES {
                return Err(WasmErr::limit("file size exceeds MAX_EXTRACT_BYTES"));
            }
            let out = reader
                .eval_formula(&entry.formula, &mut cache)
                .map_err(WasmErr::from_isa)?;
            if out.len() as u64 != entry.original_size || sha256(&out) != entry.sha256 {
                return Err(WasmErr::generic(format!("SHA-256 mismatch at file #{}", idx)));
            }
        }
        Ok(reader.index.files.len() as u32)
    })();
    match res {
        Ok(count) => {
            guard.result_buf.clear();
            guard.last_error.clear();
            guard.last_status = STATUS_OK_FULL_RECONSTRUCTION;
            count
        }
        Err(err) => {
            set_error(&mut guard, err);
            0
        }
    }
}

fn build_inspect_json(archive: &[u8]) -> Result<String, WasmErr> {
    let reader = open_reader_checked(archive)?;
    let total_orig: u64 = reader
        .index
        .files
        .iter()
        .fold(0u64, |acc, f| acc.saturating_add(f.original_size));
    let total_cluster_raw: u64 = reader
        .index
        .clusters
        .iter()
        .fold(0u64, |acc, c| acc.saturating_add(c.uncompressed_len as u64));
    let total_cluster_comp: u64 = reader
        .index
        .clusters
        .iter()
        .fold(0u64, |acc, c| acc.saturating_add(c.compressed_len as u64));

    let has_encrypted = (reader.flags & PZM_FLAG_ENCRYPTED) != 0;
    let has_parity = (reader.flags & PZM_FLAG_PARITY) != 0;
    let has_ext_meta = (reader.flags & PZM_FLAG_EXT_FS_METADATA) != 0;

    let mut s = String::with_capacity(4096);
    s.push_str("{\"archive_bytes\":");
    push_u64(&mut s, archive.len() as u64);
    s.push_str(",\"flags\":");
    push_u64(&mut s, reader.flags as u64);
    s.push_str(",\"encrypted\":");
    s.push_str(if has_encrypted { "true" } else { "false" });
    s.push_str(",\"has_parity\":");
    s.push_str(if has_parity { "true" } else { "false" });
    s.push_str(",\"has_ext_fs_metadata\":");
    s.push_str(if has_ext_meta { "true" } else { "false" });
    s.push_str(",\"original_bytes\":");
    push_u64(&mut s, total_orig);
    s.push_str(",\"unique_cluster_raw_bytes\":");
    push_u64(&mut s, total_cluster_raw);
    s.push_str(",\"cluster_compressed_bytes\":");
    push_u64(&mut s, total_cluster_comp);
    s.push_str(",\"file_count\":");
    push_u64(&mut s, reader.index.files.len() as u64);
    s.push_str(",\"chunk_count\":");
    push_u64(&mut s, reader.index.chunks.len() as u64);
    s.push_str(",\"clusters\":[");

    for (cid, cd) in reader.index.clusters.iter().enumerate() {
        if cid > 0 {
            s.push(',');
        }
        let rec = reader
            .inspect_cluster_recipe(cid)
            .map_err(WasmErr::from_isa)?;
        s.push_str("{\"id\":");
        push_u64(&mut s, cid as u64);
        s.push_str(",\"class\":\"");
        s.push_str(stream_class_name(cd.stream_class));
        s.push_str("\",\"raw_bytes\":");
        push_u64(&mut s, cd.uncompressed_len as u64);
        s.push_str(",\"comp_bytes\":");
        push_u64(&mut s, cd.compressed_len as u64);
        s.push_str(",\"node_count\":");
        push_u64(&mut s, rec.nodes.len() as u64);
        s.push_str(",\"pipeline\":");
        push_json_string(&mut s, &rec.describe_pipeline());
        s.push('}');
    }

    s.push_str("],\"files\":[");
    for (fid, f) in reader.index.files.iter().enumerate() {
        if fid > 0 {
            s.push(',');
        }
        let mut cids = Vec::new();
        f.formula.referenced_chunks(&mut cids);
        let mut touched: Vec<u32> = cids
            .iter()
            .filter_map(|&chid| reader.index.chunks.get(chid as usize).map(|c| c.cluster_id))
            .collect();
        touched.sort_unstable();
        touched.dedup();
        let blast_bytes: u64 = touched
            .iter()
            .filter_map(|&cid| reader.index.clusters.get(cid as usize))
            .fold(0u64, |acc, c| acc.saturating_add(c.uncompressed_len as u64));

        let kind = classify_entry_kind(&f.path, f.mode);
        let safe_path = is_safe_relative_path(&f.path);
        let symlink_target = if kind == "symlink" && f.original_size <= MAX_PATH_BYTES as u64 {
            reader
                .extract_file(fid)
                .ok()
                .map(|b| String::from_utf8_lossy(&b).into_owned())
        } else {
            None
        };

        s.push_str("{\"index\":");
        push_u64(&mut s, fid as u64);
        s.push_str(",\"path\":");
        push_json_string(&mut s, &f.path);
        s.push_str(",\"kind\":\"");
        s.push_str(kind);
        s.push_str("\",\"mode\":");
        push_u64(&mut s, f.mode as u64);
        s.push_str(",\"mtime\":");
        push_u64(&mut s, f.mtime);
        s.push_str(",\"safe_path\":");
        s.push_str(if safe_path { "true" } else { "false" });
        s.push_str(",\"symlink_target\":");
        match symlink_target {
            Some(ref t) => push_json_string(&mut s, t),
            None => s.push_str("null"),
        }
        s.push_str(",\"size\":");
        push_u64(&mut s, f.original_size);
        s.push_str(",\"formula\":\"");
        s.push_str(f.formula.label());
        s.push_str("\",\"sha256\":\"");
        s.push_str(&hex_sha256(&f.sha256));
        s.push_str("\",\"clusters_touched\":");
        push_u64(&mut s, touched.len() as u64);
        s.push_str(",\"blast_radius_bytes\":");
        push_u64(&mut s, blast_bytes);
        s.push('}');
    }
    s.push_str("]}");
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_vm::archive_reader::FileFormula;

    const SAMPLE: &[u8] = include_bytes!("../../../samples/demo_showcase.pzm");

    fn sample_reader() -> MemoryArchiveReader<'static> {
        open_reader_checked(SAMPLE).expect("sample archive opens")
    }

    fn file_idx(reader: &MemoryArchiveReader, path: &str) -> usize {
        reader
            .index
            .files
            .iter()
            .position(|f| f.path == path)
            .unwrap_or_else(|| panic!("{} in sample", path))
    }

    #[test]
    fn stream_class_names_cover_all_eight_variants() {
        let expected = [
            "SemiStructuredText",
            "ProseAndCode",
            "ImagePixels",
            "TypedNumericBinary",
            "ExecutableCode",
            "ReplayResiduals",
            "GenericBinary",
            "JpegDctGrid",
        ];
        for (id, want) in expected.iter().enumerate() {
            assert_eq!(stream_class_name(id as u8), *want, "stream class id {}", id);
        }
        assert_eq!(stream_class_name(255), "GenericBinary");
    }

    #[test]
    fn read_range_matches_extract_slice_on_direct_chunks() {
        let reader = sample_reader();
        let idx = file_idx(&reader, "trace.jsonl");
        assert!(matches!(
            reader.index.files[idx].formula,
            FileFormula::DirectChunks(_)
        ));
        let full = reader.extract_file(idx).expect("extract trace");
        assert_eq!(full.len(), 65_536, "exercise the fixed range/EOF boundaries");
        for (start, len) in [
            (0u64, 100u64),
            (100, 5000),
            (4096, 17),
            (65_500, 1_000),
            (65_536, 10),
            (0, 0),
        ] {
            let (got, status) = read_range_impl(&reader, idx, start, len, true).expect("range read");
            assert_eq!(status, STATUS_OK_PARTIAL);
            let end = (start + len).min(full.len() as u64) as usize;
            assert_eq!(
                got.as_slice(),
                &full[start as usize..end],
                "range {}..{}",
                start,
                start + len
            );
        }
    }

    #[test]
    fn read_range_rejects_beyond_eof_and_bad_index() {
        let reader = sample_reader();
        let idx = file_idx(&reader, "trace.jsonl");
        assert!(read_range_impl(&reader, idx, 65_537, 1, true).is_err());
        assert!(read_range_impl(&reader, 9_999, 0, 1, true).is_err());
        assert!(read_range_impl(&reader, idx, u64::MAX, 1, true).is_err());
    }

    #[test]
    fn read_range_refuses_non_direct_formulas_honestly() {
        let reader = sample_reader();
        let idx = file_idx(&reader, "atlas_panels.pdf");
        assert!(matches!(
            reader.index.files[idx].formula,
            FileFormula::PeeledPdf { .. }
        ));
        let err = read_range_impl(&reader, idx, 0, 10, true).expect_err("must refuse partial");
        assert_eq!(err.status, STATUS_ERR_RANGE_UNSUPPORTED);
        assert!(
            err.message.contains("prism_extract_file"),
            "error names the honest alternative: {}",
            err.message
        );
    }

    #[test]
    fn read_range_ex_falls_back_on_non_direct_formulas() {
        let reader = sample_reader();
        let idx = file_idx(&reader, "atlas_panels.pdf");
        let full = reader.extract_file(idx).expect("extract pdf");
        let (got, status) = read_range_impl(&reader, idx, 4, 32, false).expect("fallback range");
        assert_eq!(status, STATUS_OK_FULL_RECONSTRUCTION);
        assert_eq!(got.as_slice(), &full[4..36]);
        // EOF clamping on non-direct formula too.
        let (tail, status) =
            read_range_impl(&reader, idx, (full.len() - 8) as u64, 100, false).expect("tail");
        assert_eq!(status, STATUS_OK_FULL_RECONSTRUCTION);
        assert_eq!(tail.as_slice(), &full[full.len() - 8..]);
    }

    #[test]
    fn json_escaping_handles_control_chars_and_quotes() {
        let mut s = String::new();
        push_json_string(&mut s, "a\"b\\c\n\r\t\u{0008}\u{000C}\u{0000}\u{001f}");
        assert_eq!(s, "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0000\\u001f\"");
    }

    #[test]
    fn inspect_json_contains_extended_metadata_fields() {
        let json = build_inspect_json(SAMPLE).expect("inspect json");
        assert!(json.contains("\"flags\":"));
        assert!(json.contains("\"encrypted\":false"));
        assert!(json.contains("\"has_parity\":false"));
        assert!(json.contains("\"has_ext_fs_metadata\":false"));
        assert!(json.contains("\"kind\":\"file\""));
        assert!(json.contains("\"mode\":"));
        assert!(json.contains("\"mtime\":"));
        assert!(json.contains("\"safe_path\":true"));
        assert!(json.contains("\"symlink_target\":null"));
    }

    #[test]
    fn limits_reject_crafted_archives_cleanly() {
        assert!(open_reader_checked(&[]).is_err());
        assert!(open_reader_checked(&[0u8; 40]).is_err());

        // Absurd index uncompressed length in footer must return LIMIT_EXCEEDED.
        let mut crafted = SAMPLE.to_vec();
        let fstart = crafted.len() - 28;
        crafted[fstart + 16..fstart + 20].copy_from_slice(&(MAX_INDEX_BYTES as u32 + 1).to_le_bytes());
        let err = match open_reader_checked(&crafted) {
            Ok(_) => panic!("oversized index rejected"),
            Err(e) => e,
        };
        assert_eq!(err.status, STATUS_ERR_LIMIT_EXCEEDED);

        // Absurd index offset must fail bounds check without panic.
        let mut bad_off = SAMPLE.to_vec();
        bad_off[fstart..fstart + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(open_reader_checked(&bad_off).is_err());

        // Non-canonical varint in index buffer rejected cleanly.
        assert!(prevalidate_index_bytes(&[0x80, 0x00], 8, 100).is_err());
        // Oversized path length rejected cleanly with LIMIT_EXCEEDED.
        let mut idx = Vec::new();
        prism_isa::write_varint(0, &mut idx); // 0 clusters
        prism_isa::write_varint(0, &mut idx); // 0 chunks
        prism_isa::write_varint(1, &mut idx); // 1 file
        prism_isa::write_varint((MAX_PATH_BYTES + 1) as u64, &mut idx);
        let err = prevalidate_index_bytes(&idx, 8, 100).expect_err("oversized path");
        assert_eq!(err.status, STATUS_ERR_LIMIT_EXCEEDED);

        // Absurd prepare size returns null pointer safely.
        assert!(prism_prepare_archive(MAX_ARCHIVE_BYTES + 1).is_null());
        assert_eq!(prism_last_status(), STATUS_ERR_LIMIT_EXCEEDED);
    }

    #[test]
    fn path_safety_checks_match_js_rules() {
        assert!(is_safe_relative_path("sub/file.txt"));
        assert!(is_safe_relative_path("empty_dir/"));
        assert!(!is_safe_relative_path(""));
        assert!(!is_safe_relative_path("/etc/passwd"));
        assert!(!is_safe_relative_path("../escape.txt"));
        assert!(!is_safe_relative_path("a/../../escape.txt"));
        assert!(!is_safe_relative_path("a\\b.txt"));
        assert!(!is_safe_relative_path("C:/Windows/System32"));
        assert!(!is_safe_relative_path("a/\0b"));
    }
}
