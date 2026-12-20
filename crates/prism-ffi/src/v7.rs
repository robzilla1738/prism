//! Stable C ABI for single-stream `PZS\x07` compression, decompression, and streaming.
//!
//! Shares error codes, `PrismBuffer`, `prism_last_error()`, and panic catching
//! with the `.pzm` archive C ABI in `crate`. Zero external crates.

use std::ffi::c_char;
use std::io::Write;
use std::ptr;
use std::slice;
use std::sync::{Arc, Mutex};

use prism_lzx::v7::checksum::Crc32cHasher;
use prism_lzx::v7::dense::DenseDecoder;
use prism_lzx::v7::fast::FastDecoder;
use prism_lzx::v7::frame::{
    decompress_segment, parse_header, read_varint, FrameFlags, TransformId, V7Encoder, V7Options,
    BLOCK_RAW_MAX, DEFAULT_MAX_OUTPUT, MAX_SEGMENTS, RAW_BLOCK_MAX,
};
use prism_lzx::v7::router;

use crate::{ffi_guard, init_out_buf, FfiError, PrismBuffer, PRISM_ERR_LIMIT};

pub const PRISM_V7_ABI_VERSION: u32 = 1;
static V7_VERSION_CSTR: &[u8] = b"7.0.0\0";

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn map_v7_err(msg: String) -> FfiError {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("limit") || lower.contains("budget") || lower.contains("exceeds output") {
        FfiError::limit(msg)
    } else {
        FfiError::corrupt(msg)
    }
}

unsafe fn read_input_slice<'a>(data: *const u8, len: usize) -> Result<&'a [u8], FfiError> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() {
        return Err(FfiError::arg("input pointer is NULL with non-zero length"));
    }
    if len > isize::MAX as usize {
        return Err(FfiError::arg("input length exceeds isize::MAX"));
    }
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

unsafe fn init_out_usize<'a>(out: *mut usize) -> Result<&'a mut usize, FfiError> {
    if out.is_null() {
        return Err(FfiError::arg("out_len pointer is NULL"));
    }
    let slot = unsafe { &mut *out };
    *slot = 0;
    Ok(slot)
}

unsafe fn write_output_slice(
    out: *mut u8,
    out_cap: usize,
    bytes: &[u8],
) -> Result<(), FfiError> {
    if bytes.len() > out_cap {
        return Err(FfiError::limit(format!(
            "output buffer too small: need {} B, have {} B",
            bytes.len(),
            out_cap
        )));
    }
    if bytes.is_empty() {
        return Ok(());
    }
    if out.is_null() {
        return Err(FfiError::arg("out pointer is NULL"));
    }
    if out_cap > isize::MAX as usize {
        return Err(FfiError::arg("out_cap exceeds isize::MAX"));
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
    Ok(())
}

fn validate_level(level: u32) -> Result<u8, FfiError> {
    if !(1..=22).contains(&level) {
        return Err(FfiError::arg(format!(
            "invalid PZS v7 compression level {level} (expected 1..=22)"
        )));
    }
    Ok(level as u8)
}

/// Parse a canonical LEB128 varint only if complete; returns `Ok(None)` on truncated input.
fn try_read_varint(data: &[u8], start: usize) -> Result<Option<(u64, usize)>, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let Some(&b) = data.get(start + i) else {
            return Ok(None);
        };
        if i == 9 && b > 1 {
            return Err("varint overflow".to_string());
        }
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 0 && b == 0 {
                return Err("non-canonical varint".to_string());
            }
            return Ok(Some((v, start + i + 1)));
        }
        shift += 7;
    }
    Err("varint overflow".to_string())
}

// ---------------------------------------------------------------------------
// Version & One-Shot Buffer API
// ---------------------------------------------------------------------------

/// Static NUL-terminated UTF-8 format version (`"7.0.0"`). Never NULL; do not free.
#[no_mangle]
pub extern "C" fn prism_v7_version() -> *const c_char {
    V7_VERSION_CSTR.as_ptr() as *const c_char
}

/// Numeric ABI revision for the `prism_v7_*` functions (currently `1`).
#[no_mangle]
pub extern "C" fn prism_v7_abi_version() -> u32 {
    PRISM_V7_ABI_VERSION
}

/// Safe upper bound in bytes for compressing `input_len` bytes with `prism_v7_compress`.
#[no_mangle]
pub extern "C" fn prism_v7_compress_bound(input_len: usize) -> usize {
    let num_blocks = input_len / RAW_BLOCK_MAX + 1;
    input_len
        .saturating_add(64)
        .saturating_add(num_blocks.saturating_mul(16))
}

/// Read the declared uncompressed size from a `PZS\x07` frame header into `*out_len`.
///
/// Returns `PRISM_OK` when `HAS_CONTENT_SIZE` is present, `PRISM_ERR_NOT_FOUND`
/// for unknown-size streaming frames, or `PRISM_ERR_CORRUPT` on invalid headers.
#[no_mangle]
pub extern "C" fn prism_v7_decompress_bound(
    input: *const u8,
    input_len: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let len_slot = unsafe { init_out_usize(out_len) }?;
        let src = unsafe { read_input_slice(input, input_len) }?;
        let hdr = parse_header(src).map_err(FfiError::corrupt)?;
        match hdr.content_size {
            Some(cs) => {
                let exact = usize::try_from(cs)
                    .map_err(|_| FfiError::limit("content_size exceeds platform usize"))?;
                *len_slot = exact;
                Ok(())
            }
            None => Err(FfiError::not_found(
                "PZS v7 frame does not declare content_size (streaming frame)",
            )),
        }
    })
}

/// Compress `[input, input + input_len)` at `level` (`1..=22`) into `[out, out + out_cap)`.
///
/// Writes the exact compressed byte count into `*out_len` on `PRISM_OK`.
/// Returns `PRISM_ERR_LIMIT` if `out_cap` is smaller than the encoded frame.
#[no_mangle]
pub extern "C" fn prism_v7_compress(
    input: *const u8,
    input_len: usize,
    level: u32,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let len_slot = unsafe { init_out_usize(out_len) }?;
        let lvl = validate_level(level)?;
        let src = unsafe { read_input_slice(input, input_len) }?;
        let packed = router::compress(src, lvl);
        unsafe { write_output_slice(out, out_cap, &packed) }?;
        *len_slot = packed.len();
        Ok(())
    })
}

/// Decompress a `PZS\x07` frame `[input, input + input_len)` into `[out, out + out_cap)`.
///
/// Strictly bounds memory and decoded output to `out_cap`. Verifies the
/// embedded CRC32C checksum when present.
#[no_mangle]
pub extern "C" fn prism_v7_decompress(
    input: *const u8,
    input_len: usize,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let len_slot = unsafe { init_out_usize(out_len) }?;
        let src = unsafe { read_input_slice(input, input_len) }?;
        if src.is_empty() {
            return Err(FfiError::corrupt("empty PZS v7 frame"));
        }
        let decoded = prism_lzx::v7::decompress_limited(src, out_cap).map_err(map_v7_err)?;
        unsafe { write_output_slice(out, out_cap, &decoded) }?;
        *len_slot = decoded.len();
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Streaming Encoder Handle
// ---------------------------------------------------------------------------

struct SharedVec(Arc<Mutex<Vec<u8>>>);

impl Write for SharedVec {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "encoder lock poisoned"))?;
        guard.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Opaque streaming `PZS\x07` encoder handle.
pub struct PrismV7Encoder {
    inner: Option<V7Encoder<SharedVec>>,
    sink: Arc<Mutex<Vec<u8>>>,
}

impl PrismV7Encoder {
    fn take_output(&self) -> Result<Vec<u8>, FfiError> {
        let mut guard = self
            .sink
            .lock()
            .map_err(|_| FfiError::new(PRISM_ERR_LIMIT, "encoder output lock poisoned"))?;
        Ok(std::mem::take(&mut *guard))
    }
}

/// Allocate a streaming `PZS\x07` encoder handle for compression `level` (`1..=22`).
#[no_mangle]
pub extern "C" fn prism_v7_encoder_new(
    level: u32,
    out_handle: *mut *mut PrismV7Encoder,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::arg("out_handle pointer is NULL"));
        }
        unsafe { *out_handle = ptr::null_mut() };
        let lvl = validate_level(level)?;
        let opts = V7Options::for_level(lvl, 0);
        let sink = Arc::new(Mutex::new(Vec::new()));
        let enc = V7Encoder::new(SharedVec(Arc::clone(&sink)), opts);
        let boxed = Box::new(PrismV7Encoder {
            inner: Some(enc),
            sink,
        });
        unsafe { *out_handle = Box::into_raw(boxed) };
        Ok(())
    })
}

/// Feed `[data, data + len)` into `handle`, writing any newly emitted compressed bytes to `*out_buf`.
///
/// Always release `*out_buf` with `prism_buf_free()`. It may be empty while buffering a block.
#[no_mangle]
pub extern "C" fn prism_v7_encoder_push(
    handle: *mut PrismV7Encoder,
    data: *const u8,
    len: usize,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        if handle.is_null() {
            return Err(FfiError::arg("encoder handle is NULL"));
        }
        let src = unsafe { read_input_slice(data, len) }?;
        let state = unsafe { &mut *handle };
        let enc = state
            .inner
            .as_mut()
            .ok_or_else(|| FfiError::arg("encoder handle is already finished"))?;
        if !src.is_empty() {
            enc.write_all(src).map_err(|e| FfiError::io(e.to_string()))?;
        }
        *out_slot = PrismBuffer::from_vec(state.take_output()?);
        Ok(())
    })
}

/// Flush remaining buffered data, emit the final block and CRC32C footer, and mark `handle` finished.
///
/// The caller must still call `prism_v7_encoder_free(handle)` to release the handle.
#[no_mangle]
pub extern "C" fn prism_v7_encoder_finish(
    handle: *mut PrismV7Encoder,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        if handle.is_null() {
            return Err(FfiError::arg("encoder handle is NULL"));
        }
        let state = unsafe { &mut *handle };
        let enc = state
            .inner
            .take()
            .ok_or_else(|| FfiError::arg("encoder handle is already finished"))?;
        enc.finish().map_err(|e| FfiError::io(e.to_string()))?;
        *out_slot = PrismBuffer::from_vec(state.take_output()?);
        Ok(())
    })
}

/// Release a streaming encoder handle. Passing NULL is a safe no-op.
#[no_mangle]
pub extern "C" fn prism_v7_encoder_free(handle: *mut PrismV7Encoder) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}

// ---------------------------------------------------------------------------
// Streaming Decoder Handle (Incremental Complete-Block Push State Machine)
// ---------------------------------------------------------------------------

enum DecState {
    Header,
    Blocks,
    Segments {
        segs: Vec<(usize, usize)>,
        idx: usize,
    },
    Done,
}

/// Opaque streaming `PZS\x07` decoder handle accepting arbitrarily chunked input.
pub struct PrismV7Decoder {
    state: DecState,
    pending: Vec<u8>,
    pos: usize,
    has_crc: bool,
    window: usize,
    known_total: Option<u64>,
    max_output: usize,
    produced: u64,
    hasher: Crc32cHasher,
    history: Vec<u8>,
    need_window: bool,
    fast_dec: FastDecoder,
    dense_dec: DenseDecoder,
}

impl PrismV7Decoder {
    fn new(max_output: usize) -> Self {
        let limit = if max_output == 0 {
            DEFAULT_MAX_OUTPUT
        } else {
            max_output
        };
        Self {
            state: DecState::Header,
            pending: Vec::new(),
            pos: 0,
            has_crc: false,
            window: 0,
            known_total: None,
            max_output: limit,
            produced: 0,
            hasher: Crc32cHasher::new(),
            history: Vec::new(),
            need_window: false,
            fast_dec: FastDecoder::default(),
            dense_dec: DenseDecoder::default(),
        }
    }

    fn compact(&mut self) {
        if self.pos > 0 && (self.pos >= 64 * 1024 || self.pos * 2 >= self.pending.len()) {
            self.pending.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn trim_history(&mut self) {
        if self.history.len() > self.window {
            let drop = self.history.len() - self.window;
            self.history.drain(..drop);
        }
    }

    fn rem_budget(&self) -> usize {
        self.known_total
            .map(|t| t.saturating_sub(self.produced) as usize)
            .unwrap_or_else(|| self.max_output.saturating_sub(self.produced as usize))
    }

    fn verify_final(&self, crc_bytes: &[u8]) -> Result<(), FfiError> {
        if let Some(t) = self.known_total {
            if self.produced != t {
                return Err(FfiError::corrupt("PZS v7 content_size mismatch"));
            }
        }
        if self.has_crc {
            let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
            let got = self.hasher.clone().finish();
            if want != got {
                return Err(FfiError::corrupt(format!(
                    "PZS v7 CRC32C mismatch (expected 0x{want:08x}, got 0x{got:08x})"
                )));
            }
        }
        Ok(())
    }

    fn step_header(&mut self) -> Result<bool, FfiError> {
        let avail = &self.pending[self.pos..];
        if avail.len() < 6 {
            return Ok(false);
        }
        if avail[..4] != prism_lzx::v7::MAGIC {
            return Err(FfiError::corrupt("bad PZS v7 magic"));
        }
        let flags = avail[4];
        if flags & !FrameFlags::KNOWN != 0 {
            return Err(FfiError::corrupt(format!("unsupported PZS v7 flags 0x{flags:02x}")));
        }
        let wlog = avail[5];
        if !(10..=27).contains(&wlog) {
            return Err(FfiError::corrupt(format!("PZS v7 window_log {wlog} out of range")));
        }
        let mut cur = 6usize;
        let known_total = if flags & FrameFlags::HAS_CONTENT_SIZE != 0 {
            let Some((cs, next)) = try_read_varint(avail, cur).map_err(FfiError::corrupt)? else {
                return Ok(false);
            };
            if cs > self.max_output as u64 {
                return Err(FfiError::limit("PZS v7 content_size exceeds output limit"));
            }
            cur = next;
            Some(cs)
        } else {
            None
        };

        let next_state = if flags & FrameFlags::SEGMENTED != 0 {
            let Some((n_segs_u64, next)) = try_read_varint(avail, cur).map_err(FfiError::corrupt)? else {
                return Ok(false);
            };
            let n_segs = usize::try_from(n_segs_u64)
                .map_err(|_| FfiError::corrupt("segment count overflow"))?;
            if n_segs == 0 || n_segs > MAX_SEGMENTS {
                return Err(FfiError::corrupt("invalid segment count"));
            }
            cur = next;
            let mut segs = Vec::with_capacity(n_segs.min(1024));
            let mut raw_sum = 0usize;
            for _ in 0..n_segs {
                let Some((rl_u64, n1)) = try_read_varint(avail, cur).map_err(FfiError::corrupt)? else {
                    return Ok(false);
                };
                let Some((cl_u64, n2)) = try_read_varint(avail, n1).map_err(FfiError::corrupt)? else {
                    return Ok(false);
                };
                let rl = usize::try_from(rl_u64)
                    .map_err(|_| FfiError::corrupt("segment raw_len overflow"))?;
                let cl = usize::try_from(cl_u64)
                    .map_err(|_| FfiError::corrupt("segment comp_len overflow"))?;
                raw_sum = raw_sum
                    .checked_add(rl)
                    .filter(|&s| s <= self.max_output)
                    .ok_or_else(|| FfiError::limit("segment output exceeds limit"))?;
                segs.push((rl, cl));
                cur = n2;
            }
            if let Some(t) = known_total {
                if raw_sum as u64 != t {
                    return Err(FfiError::corrupt("segment raw_sum != content_size"));
                }
            }
            DecState::Segments { segs, idx: 0 }
        } else {
            DecState::Blocks
        };

        self.has_crc = flags & FrameFlags::HAS_CHECKSUM != 0;
        self.window = 1usize << wlog;
        self.known_total = known_total;
        self.pos += cur;
        self.state = next_state;
        Ok(true)
    }

    fn drain_ready(&mut self, out: &mut Vec<u8>) -> Result<(), FfiError> {
        loop {
            match &mut self.state {
                DecState::Header => {
                    if !self.step_header()? {
                        return Ok(());
                    }
                }
                DecState::Blocks => {
                    let avail = &self.pending[self.pos..];
                    let Some((bhdr, body_rel)) = try_read_varint(avail, 0).map_err(FfiError::corrupt)? else {
                        return Ok(());
                    };
                    let tid = TransformId::from_u8((bhdr & 0x0F) as u8).map_err(FfiError::corrupt)?;
                    let last = (bhdr & 0x10) != 0;
                    let csize = usize::try_from(bhdr >> 5)
                        .map_err(|_| FfiError::corrupt("block csize overflow"))?;
                    if csize > self.max_output.saturating_add(1024 * 1024) {
                        return Err(FfiError::limit("block exceeds memory budget"));
                    }
                    let crc_need = if last && self.has_crc { 4usize } else { 0usize };
                    let total_need = body_rel
                        .checked_add(csize)
                        .and_then(|v| v.checked_add(crc_need))
                        .ok_or_else(|| FfiError::corrupt("block length overflow"))?;
                    if avail.len() < total_need {
                        return Ok(());
                    }

                    if self.need_window {
                        self.trim_history();
                    } else {
                        self.history.clear();
                    }
                    let body = &self.pending[self.pos + body_rel..self.pos + body_rel + csize];
                    let start = self.history.len();
                    let rem_budget = self.rem_budget();
                    let res = match tid {
                        TransformId::Raw => {
                            if body.len() > rem_budget {
                                Err("PZS v7 output exceeds limit".to_string())
                            } else {
                                self.history.extend_from_slice(body);
                                Ok(())
                            }
                        }
                        TransformId::Rle => {
                            let mut bp = 0usize;
                            match read_varint(body, &mut bp) {
                                Ok(rl) if bp + 1 == body.len() => match usize::try_from(rl) {
                                    Ok(rl) if rl <= BLOCK_RAW_MAX && rl <= rem_budget => {
                                        self.history.resize(start + rl, body[bp]);
                                        Ok(())
                                    }
                                    _ => Err("RLE block exceeds limit".to_string()),
                                },
                                _ => Err("invalid PZS v7 RLE block".to_string()),
                            }
                        }
                        TransformId::LzFast => {
                            self.need_window = true;
                            self.fast_dec.decode_block(body, &mut self.history, self.window, rem_budget)
                        }
                        TransformId::LzDense => {
                            self.need_window = true;
                            self.dense_dec.decode_block(body, &mut self.history, self.window, rem_budget)
                        }
                        other => {
                            self.need_window = true;
                            router::decode_transform_block(
                                other,
                                body,
                                &mut self.history,
                                self.window,
                                rem_budget,
                                &mut self.fast_dec,
                                &mut self.dense_dec,
                            )
                        }
                    };
                    res.map_err(map_v7_err)?;

                    let produced_now = &self.history[start..];
                    if self.has_crc {
                        self.hasher.update(produced_now);
                    }
                    self.produced = self
                        .produced
                        .checked_add(produced_now.len() as u64)
                        .ok_or_else(|| FfiError::limit("decoded output length overflow"))?;
                    if let Some(t) = self.known_total {
                        if self.produced > t {
                            return Err(FfiError::corrupt("output exceeds content_size"));
                        }
                    }
                    out.extend_from_slice(produced_now);

                    let crc_start = self.pos + body_rel + csize;
                    self.pos += total_need;
                    if last {
                        let crc_slice = if self.has_crc {
                            &self.pending[crc_start..crc_start + 4]
                        } else {
                            &[]
                        };
                        self.verify_final(crc_slice)?;
                        self.state = DecState::Done;
                    }
                    self.compact();
                }
                DecState::Segments { segs, idx } => {
                    let (raw_len, comp_len) = segs[*idx];
                    let last = *idx + 1 == segs.len();
                    let crc_need = if last && self.has_crc { 4usize } else { 0usize };
                    let total_need = comp_len
                        .checked_add(crc_need)
                        .ok_or_else(|| FfiError::corrupt("segment length overflow"))?;
                    if self.pending.len() - self.pos < total_need {
                        return Ok(());
                    }
                    let seg = &self.pending[self.pos..self.pos + comp_len];
                    let decoded = decompress_segment(seg, raw_len).map_err(map_v7_err)?;
                    if self.has_crc {
                        self.hasher.update(&decoded);
                    }
                    self.produced = self
                        .produced
                        .checked_add(decoded.len() as u64)
                        .ok_or_else(|| FfiError::limit("decoded output length overflow"))?;
                    out.extend_from_slice(&decoded);
                    let crc_start = self.pos + comp_len;
                    self.pos += total_need;
                    *idx += 1;
                    if last {
                        let crc_slice = if self.has_crc {
                            &self.pending[crc_start..crc_start + 4]
                        } else {
                            &[]
                        };
                        self.verify_final(crc_slice)?;
                        self.state = DecState::Done;
                    }
                    self.compact();
                }
                DecState::Done => {
                    if self.pos < self.pending.len() {
                        return Err(FfiError::corrupt("trailing bytes after PZS v7 stream"));
                    }
                    return Ok(());
                }
            }
        }
    }

    fn push(&mut self, data: &[u8]) -> Result<Vec<u8>, FfiError> {
        let mut out = Vec::new();
        if !data.is_empty() {
            if matches!(self.state, DecState::Done) {
                return Err(FfiError::corrupt("trailing bytes after PZS v7 stream"));
            }
            let max_pending = self.max_output.saturating_add(2 * 1024 * 1024);
            if self.pending.len().saturating_sub(self.pos).saturating_add(data.len()) > max_pending {
                return Err(FfiError::limit("streaming decoder input buffer exceeds limit"));
            }
            self.pending.extend_from_slice(data);
        }
        self.drain_ready(&mut out)?;
        Ok(out)
    }

    fn finish(&mut self) -> Result<Vec<u8>, FfiError> {
        let mut out = Vec::new();
        self.drain_ready(&mut out)?;
        if !matches!(self.state, DecState::Done) {
            return Err(FfiError::corrupt("truncated PZS v7 stream"));
        }
        if self.pos < self.pending.len() {
            return Err(FfiError::corrupt("trailing bytes after PZS v7 stream"));
        }
        Ok(out)
    }
}

/// Allocate a streaming `PZS\x07` decoder handle.
///
/// Passing `max_output == 0` selects the default 1 GiB bound (`DEFAULT_MAX_OUTPUT`).
#[no_mangle]
pub extern "C" fn prism_v7_decoder_new(
    max_output: usize,
    out_handle: *mut *mut PrismV7Decoder,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(FfiError::arg("out_handle pointer is NULL"));
        }
        unsafe { *out_handle = Box::into_raw(Box::new(PrismV7Decoder::new(max_output))) };
        Ok(())
    })
}

/// Feed compressed chunk `[data, data + len)` into `handle`, writing any decoded bytes to `*out_buf`.
///
/// Always release `*out_buf` with `prism_buf_free()`.
#[no_mangle]
pub extern "C" fn prism_v7_decoder_push(
    handle: *mut PrismV7Decoder,
    data: *const u8,
    len: usize,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        if handle.is_null() {
            return Err(FfiError::arg("decoder handle is NULL"));
        }
        let src = unsafe { read_input_slice(data, len) }?;
        let dec = unsafe { &mut *handle };
        let decoded = dec.push(src)?;
        *out_slot = PrismBuffer::from_vec(decoded);
        Ok(())
    })
}

/// Assert the stream ended cleanly on a verified `last` block (and CRC32C footer if enabled).
///
/// Returns `PRISM_ERR_CORRUPT` if truncated or if trailing bytes remain.
#[no_mangle]
pub extern "C" fn prism_v7_decoder_finish(
    handle: *mut PrismV7Decoder,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        if handle.is_null() {
            return Err(FfiError::arg("decoder handle is NULL"));
        }
        let dec = unsafe { &mut *handle };
        let tail = dec.finish()?;
        *out_slot = PrismBuffer::from_vec(tail);
        Ok(())
    })
}

/// Release a streaming decoder handle. Passing NULL is a safe no-op.
#[no_mangle]
pub extern "C" fn prism_v7_decoder_free(handle: *mut PrismV7Decoder) {
    if !handle.is_null() {
        let _ = unsafe { Box::from_raw(handle) };
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PRISM_ERR_ARG, PRISM_ERR_CORRUPT, PRISM_ERR_NOT_FOUND, PRISM_OK};

    fn buf_to_vec(buf: &PrismBuffer) -> Vec<u8> {
        if buf.data.is_null() || buf.len == 0 {
            return Vec::new();
        }
        unsafe { slice::from_raw_parts(buf.data, buf.len) }.to_vec()
    }

    #[test]
    fn v7_one_shot_roundtrip_and_bounds() {
        let payload = b"Prism v7 C ABI test payload. ".repeat(2000);
        let bound = prism_v7_compress_bound(payload.len());
        let mut comp = vec![0u8; bound];
        let mut comp_len = 0usize;
        assert_eq!(
            prism_v7_compress(
                payload.as_ptr(),
                payload.len(),
                3,
                comp.as_mut_ptr(),
                comp.len(),
                &mut comp_len,
            ),
            PRISM_OK
        );
        comp.truncate(comp_len);

        let mut dec_bound = 0usize;
        assert_eq!(
            prism_v7_decompress_bound(comp.as_ptr(), comp.len(), &mut dec_bound),
            PRISM_OK
        );
        assert_eq!(dec_bound, payload.len());

        // Too-small output buffer rejected cleanly.
        let mut tiny = vec![0u8; 8];
        let mut out_len = 0usize;
        assert_eq!(
            prism_v7_decompress(
                comp.as_ptr(),
                comp.len(),
                tiny.as_mut_ptr(),
                tiny.len(),
                &mut out_len,
            ),
            PRISM_ERR_LIMIT
        );

        let mut out = vec![0u8; dec_bound];
        assert_eq!(
            prism_v7_decompress(
                comp.as_ptr(),
                comp.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            ),
            PRISM_OK
        );
        assert_eq!(out_len, payload.len());
        assert_eq!(out, payload);

        // Corrupt last byte (CRC32C) rejected.
        let mut bad = comp.clone();
        *bad.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            prism_v7_decompress(
                bad.as_ptr(),
                bad.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut out_len,
            ),
            PRISM_ERR_CORRUPT
        );
        assert_eq!(
            prism_v7_compress(payload.as_ptr(), payload.len(), 99, comp.as_mut_ptr(), comp.len(), &mut out_len),
            PRISM_ERR_ARG
        );
    }

    #[test]
    fn v7_streaming_chunked_roundtrip() {
        let payload: Vec<u8> = (0..700_000u32)
            .map(|i| ((i.wrapping_mul(17) ^ (i >> 5)) & 0x7F) as u8)
            .collect();

        let mut eh: *mut PrismV7Encoder = ptr::null_mut();
        assert_eq!(prism_v7_encoder_new(3, &mut eh), PRISM_OK);
        let mut wire = Vec::new();
        for chunk in payload.chunks(17_777) {
            let mut buf = PrismBuffer::empty();
            assert_eq!(
                prism_v7_encoder_push(eh, chunk.as_ptr(), chunk.len(), &mut buf),
                PRISM_OK
            );
            wire.extend_from_slice(&buf_to_vec(&buf));
            unsafe { crate::prism_buf_free(&mut buf) };
        }
        let mut tail = PrismBuffer::empty();
        assert_eq!(prism_v7_encoder_finish(eh, &mut tail), PRISM_OK);
        wire.extend_from_slice(&buf_to_vec(&tail));
        unsafe { crate::prism_buf_free(&mut tail) };
        prism_v7_encoder_free(eh);

        // Streaming frame omits content_size -> PRISM_ERR_NOT_FOUND.
        let mut dec_bound = 0usize;
        assert_eq!(
            prism_v7_decompress_bound(wire.as_ptr(), wire.len(), &mut dec_bound),
            PRISM_ERR_NOT_FOUND
        );

        let mut dh: *mut PrismV7Decoder = ptr::null_mut();
        assert_eq!(prism_v7_decoder_new(0, &mut dh), PRISM_OK);
        let mut restored = Vec::new();
        for chunk in wire.chunks(313) {
            let mut buf = PrismBuffer::empty();
            assert_eq!(
                prism_v7_decoder_push(dh, chunk.as_ptr(), chunk.len(), &mut buf),
                PRISM_OK
            );
            restored.extend_from_slice(&buf_to_vec(&buf));
            unsafe { crate::prism_buf_free(&mut buf) };
        }
        let mut dt = PrismBuffer::empty();
        assert_eq!(prism_v7_decoder_finish(dh, &mut dt), PRISM_OK);
        restored.extend_from_slice(&buf_to_vec(&dt));
        unsafe { crate::prism_buf_free(&mut dt) };
        prism_v7_decoder_free(dh);

        assert_eq!(restored, payload);
    }
}
