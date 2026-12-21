#![deny(unsafe_op_in_unsafe_fn)]

//! Stable, minimal C ABI for Prism (`.pzm`) archives.
//!
//! All `unsafe` code is confined to thin boundary wrappers validating raw
//! pointers, byte-slice lengths, and null-terminated UTF-8 strings before
//! handing off to safe Rust APIs in `prism-isa`, `prism-vm`, and
//! `prism-archive`. Every `extern "C"` entry point catches panics via
//! `std::panic::catch_unwind` and records human-readable diagnostics in a
//! thread-local buffer readable via [`prism_last_error`].

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, CStr, CString};
use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::slice;

use prism_archive::{
    build_path_index, pack_path_with_profile, FileRangeRead, PackOptions, PackProfile,
    ResourceLimits, StreamArchiveReader, StreamClass, INDEX_FRAME_ID, STREAM_LRU_CLUSTERS,
};
use prism_isa::crypto::aead_open_frame;
use prism_isa::{
    crc32_ieee, hex_sha256, parse_header_v1, sha256, DagRecipe, IsaError, PZM_AAD_CLUSTER,
    PZM_AAD_INDEX, PZM_FLAG_ENCRYPTED, PZM_FLAG_PARITY, PZM_MAGIC_TAIL, PZM_PARITY_MAGIC,
};
use prism_vm::archive_reader::{
    eval_formula_with_scratch, ArchiveIndex, ClusterSource, FileFormula,
};
use prism_vm::deflate_replay::ReferenceLzPredictor;
use prism_vm::execute_cluster_frame;

mod v7;
pub use v7::*;

// ---------------------------------------------------------------------------
// Public C ABI Constants & Types
// ---------------------------------------------------------------------------

pub const PRISM_OK: i32 = 0;
pub const PRISM_ERR_ARG: i32 = 1;
pub const PRISM_ERR_IO: i32 = 2;
pub const PRISM_ERR_CORRUPT: i32 = 3;
pub const PRISM_ERR_AUTH: i32 = 4;
pub const PRISM_ERR_LIMIT: i32 = 5;
pub const PRISM_ERR_RANGE_UNSUPPORTED: i32 = 6;
pub const PRISM_ERR_NOT_FOUND: i32 = 7;
pub const PRISM_ERR_PANIC: i32 = 8;

pub const PRISM_RANGE_PARTIAL: u32 = 1;
pub const PRISM_RANGE_FULL_RECONSTRUCTION: u32 = 2;

pub const PRISM_PROFILE_FAST: u32 = 0;
pub const PRISM_PROFILE_BALANCED: u32 = 1;
pub const PRISM_PROFILE_DENSE: u32 = 2;
pub const PRISM_PROFILE_SEEKABLE: u32 = 3;

static FFI_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap_or_default());
}

/// Owned byte buffer returned by `prism_*` functions.
///
/// Always release non-empty buffers with [`prism_buf_free`]. Empty outputs are
/// normalized to `{ data: NULL, len: 0, cap: 0 }`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrismBuffer {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl PrismBuffer {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    fn from_vec(vec: Vec<u8>) -> Self {
        if vec.is_empty() {
            return Self::empty();
        }
        let mut md = ManuallyDrop::new(vec);
        Self {
            data: md.as_mut_ptr(),
            len: md.len(),
            cap: md.capacity(),
        }
    }
}

/// Explicit bounded-resource limits enforced when opening and reading archives.
///
/// Fixed-width `u64` fields guarantee a uniform 72-byte ABI layout with zero
/// implicit padding across platforms.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrismLimits {
    pub max_index_frame_bytes: u64,
    pub max_index_raw_bytes: u64,
    pub max_files: u64,
    pub max_path_bytes: u64,
    pub max_symlink_target_bytes: u64,
    pub max_cluster_comp_bytes: u64,
    pub max_cluster_uncomp_bytes: u64,
    pub max_parity_stripe_bytes: u64,
    pub max_total_uncompressed_bytes: u64,
}

impl PrismLimits {
    fn from_resource_limits(lim: ResourceLimits) -> Self {
        Self {
            max_index_frame_bytes: lim.max_index_frame_bytes,
            max_index_raw_bytes: lim.max_index_raw_bytes,
            max_files: lim.max_files as u64,
            max_path_bytes: lim.max_path_bytes as u64,
            max_symlink_target_bytes: lim.max_symlink_target_bytes,
            max_cluster_comp_bytes: lim.max_cluster_comp_bytes,
            max_cluster_uncomp_bytes: lim.max_cluster_uncomp_bytes,
            max_parity_stripe_bytes: lim.max_parity_stripe_bytes,
            max_total_uncompressed_bytes: lim.max_total_uncompressed_bytes,
        }
    }

    fn to_resource_limits(self) -> Result<ResourceLimits, FfiError> {
        let max_files = usize::try_from(self.max_files)
            .map_err(|_| FfiError::arg("max_files exceeds platform usize"))?;
        let max_path_bytes = usize::try_from(self.max_path_bytes)
            .map_err(|_| FfiError::arg("max_path_bytes exceeds platform usize"))?;
        Ok(ResourceLimits {
            max_index_frame_bytes: self.max_index_frame_bytes,
            max_index_raw_bytes: self.max_index_raw_bytes,
            max_files,
            max_path_bytes,
            max_symlink_target_bytes: self.max_symlink_target_bytes,
            max_cluster_comp_bytes: self.max_cluster_comp_bytes,
            max_cluster_uncomp_bytes: self.max_cluster_uncomp_bytes,
            max_parity_stripe_bytes: self.max_parity_stripe_bytes,
            max_total_uncompressed_bytes: self.max_total_uncompressed_bytes,
            ..ResourceLimits::default()
        })
    }
}

/// Opaque handle representing an opened `.pzm` archive (file- or memory-backed).
pub struct PrismArchive {
    backend: ArchiveBackend,
}

enum ArchiveBackend {
    File(StreamArchiveReader),
    Memory(MemoryArchiveState),
}

// ---------------------------------------------------------------------------
// Error Handling & Thread-Local Diagnostics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct FfiError {
    code: i32,
    message: String,
}

impl FfiError {
    fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn arg(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_ARG, message)
    }

    fn io(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_IO, message)
    }

    fn corrupt(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_CORRUPT, message)
    }

    fn auth(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_AUTH, message)
    }

    fn limit(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_LIMIT, message)
    }

    fn range_unsupported(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_RANGE_UNSUPPORTED, message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(PRISM_ERR_NOT_FOUND, message)
    }

    fn from_isa(err: IsaError) -> Self {
        let code = match err {
            IsaError::AuthRequired | IsaError::AuthFailed => PRISM_ERR_AUTH,
            IsaError::TooManyNodes(_)
            | IsaError::TooManyInputs(_)
            | IsaError::WorkingSetExceeded { .. } => PRISM_ERR_LIMIT,
            IsaError::UnexpectedEof
            | IsaError::InvalidMagic
            | IsaError::UnknownOpcode(_)
            | IsaError::EmptyDag
            | IsaError::CycleOrForwardRef { .. }
            | IsaError::PayloadOutOfBounds { .. }
            | IsaError::CorruptStream(_)
            | IsaError::ChecksumMismatch => PRISM_ERR_CORRUPT,
        };
        Self::new(code, err.to_string())
    }

    fn from_archive_msg(msg: String) -> Self {
        let lower = msg.to_ascii_lowercase();
        if lower.contains("strict range refused") {
            return Self::range_unsupported(msg);
        }
        if (lower.contains("encrypted") && lower.contains("required"))
            || lower.contains("aead authentication failed")
            || lower.contains("wrong password")
        {
            return Self::auth(msg);
        }
        if lower.contains("resource limit:")
            || lower.contains("exceeds limit")
            || lower.contains("exceeds cap")
            || lower.contains("working set")
        {
            return Self::limit(msg);
        }
        if lower.contains("os error")
            || lower.contains("no such file or directory")
            || lower.contains("permission denied")
            || lower.contains("is a directory")
            || lower.contains("not a directory")
            || lower.contains("broken pipe")
            || lower.contains("i/o error")
        {
            return Self::io(msg);
        }
        if lower.contains("file index out of bounds") || lower.contains("range start") {
            return Self::arg(msg);
        }
        Self::corrupt(msg)
    }
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        if !cell.borrow().as_bytes().is_empty() {
            *cell.borrow_mut() = CString::new("").unwrap_or_default();
        }
    });
}

fn set_last_error(message: &str) {
    let sanitized = if message.as_bytes().contains(&0) {
        message.replace('\0', " ")
    } else {
        message.to_owned()
    };
    let cstr = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("prism-ffi: error formatting diagnostic").unwrap());
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cstr;
    });
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("panic inside prism-ffi: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("panic inside prism-ffi: {s}")
    } else {
        "panic inside prism-ffi".to_string()
    }
}

fn ffi_guard<F>(f: F) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            PRISM_OK
        }
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.code
        }
        Err(payload) => {
            set_last_error(&panic_payload_message(payload));
            PRISM_ERR_PANIC
        }
    }
}

// ---------------------------------------------------------------------------
// Boundary Validation Helpers (All Unsafe Dereferences Confined Here)
// ---------------------------------------------------------------------------

unsafe fn read_required_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::arg(format!("{name} pointer is NULL")));
    }
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map_err(|_| FfiError::arg(format!("{name} is not valid UTF-8")))
}

unsafe fn read_optional_cstr<'a>(ptr: *const c_char, name: &str) -> Result<Option<&'a str>, FfiError> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = unsafe { read_required_cstr(ptr, name) }?;
    Ok(Some(s))
}

unsafe fn read_optional_limits(ptr: *const PrismLimits) -> Result<ResourceLimits, FfiError> {
    if ptr.is_null() {
        return Ok(ResourceLimits::default());
    }
    let raw = unsafe { *ptr };
    raw.to_resource_limits()
}

unsafe fn read_byte_slice<'a>(data: *const u8, len: usize) -> Result<&'a [u8], FfiError> {
    if data.is_null() {
        return Err(FfiError::arg("data pointer is NULL"));
    }
    if len > isize::MAX as usize {
        return Err(FfiError::arg("data length exceeds isize::MAX"));
    }
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

unsafe fn init_out_buf<'a>(out_buf: *mut PrismBuffer) -> Result<&'a mut PrismBuffer, FfiError> {
    if out_buf.is_null() {
        return Err(FfiError::arg("out_buf pointer is NULL"));
    }
    let slot = unsafe { &mut *out_buf };
    *slot = PrismBuffer::empty();
    Ok(slot)
}

unsafe fn init_out_handle<'a>(
    out_handle: *mut *mut PrismArchive,
) -> Result<&'a mut *mut PrismArchive, FfiError> {
    if out_handle.is_null() {
        return Err(FfiError::arg("out_handle pointer is NULL"));
    }
    let slot = unsafe { &mut *out_handle };
    *slot = ptr::null_mut();
    Ok(slot)
}

unsafe fn borrow_archive_ref<'a>(handle: *const PrismArchive) -> Result<&'a PrismArchive, FfiError> {
    if handle.is_null() {
        return Err(FfiError::arg("archive handle is NULL"));
    }
    Ok(unsafe { &*handle })
}

unsafe fn borrow_archive_mut<'a>(handle: *mut PrismArchive) -> Result<&'a mut PrismArchive, FfiError> {
    if handle.is_null() {
        return Err(FfiError::arg("archive handle is NULL"));
    }
    Ok(unsafe { &mut *handle })
}

// ---------------------------------------------------------------------------
// Owned Memory-Backed Archive Reader (Bounded by ResourceLimits)
// ---------------------------------------------------------------------------

struct MemoryArchiveState {
    bytes: Box<[u8]>,
    archive_len: u64,
    flags: u32,
    aead_key: Option<[u8; 32]>,
    parity_range: Option<(usize, usize)>,
    index: ArchiveIndex,
    path_index: HashMap<String, usize>,
    lru_order: VecDeque<usize>,
    lru_map: HashMap<usize, Vec<u8>>,
    max_cached_clusters: usize,
    lz_pred: Box<ReferenceLzPredictor>,
    clusters_healed: usize,
    limits: ResourceLimits,
}

struct MemClusterSource<'a> {
    bytes: &'a [u8],
    index: &'a ArchiveIndex,
    aead_key: &'a Option<[u8; 32]>,
    parity_range: Option<(usize, usize)>,
    lru_order: &'a mut VecDeque<usize>,
    lru_map: &'a mut HashMap<usize, Vec<u8>>,
    max_cached_clusters: usize,
    clusters_healed: &'a mut usize,
    limits: ResourceLimits,
}

impl<'a> MemClusterSource<'a> {
    fn try_recover_cluster(&self, broken_id: usize) -> Result<Vec<u8>, IsaError> {
        let (p_off, p_len) = self.parity_range.ok_or(IsaError::ChecksumMismatch)?;
        let parity = self
            .bytes
            .get(p_off..p_off.saturating_add(p_len))
            .ok_or(IsaError::UnexpectedEof)?;
        let target_cd = self.index.clusters[broken_id];
        let target_len = target_cd.compressed_len as usize;
        if target_len > parity.len() {
            return Err(IsaError::ChecksumMismatch);
        }
        let mut healed = parity[..target_len].to_vec();
        for (cid, cd) in self.index.clusters.iter().enumerate() {
            if cid == broken_id {
                continue;
            }
            let s = usize::try_from(cd.file_offset)
                .map_err(|_| IsaError::CorruptStream("cluster offset overflow"))?;
            let e = s
                .checked_add(cd.compressed_len as usize)
                .ok_or(IsaError::CorruptStream("cluster range overflow"))?;
            let other = self.bytes.get(s..e).ok_or(IsaError::UnexpectedEof)?;
            if crc32_ieee(other) != cd.crc32 {
                return Err(IsaError::ChecksumMismatch);
            }
            let overlap = target_len.min(other.len());
            for i in 0..overlap {
                healed[i] ^= other[i];
            }
        }
        if crc32_ieee(&healed) != target_cd.crc32 {
            return Err(IsaError::ChecksumMismatch);
        }
        Ok(healed)
    }

    fn decode_cluster(&self, cluster_id: usize) -> Result<(Vec<u8>, bool), IsaError> {
        let cd = self
            .index
            .clusters
            .get(cluster_id)
            .ok_or(IsaError::CorruptStream("cluster_id out of bounds"))?;
        if (cd.compressed_len as u64) > self.limits.max_cluster_comp_bytes
            || (cd.uncompressed_len as u64) > self.limits.max_cluster_uncomp_bytes
        {
            return Err(IsaError::WorkingSetExceeded {
                total: cd.uncompressed_len as usize,
                limit: self.limits.max_cluster_uncomp_bytes as usize,
            });
        }
        let start = usize::try_from(cd.file_offset)
            .map_err(|_| IsaError::CorruptStream("cluster offset overflow"))?;
        let end = start
            .checked_add(cd.compressed_len as usize)
            .ok_or(IsaError::CorruptStream("cluster range overflow"))?;
        let raw_slice = self.bytes.get(start..end).ok_or(IsaError::UnexpectedEof)?;
        let (recovered_buf, healed) = if crc32_ieee(raw_slice) != cd.crc32 {
            (Some(self.try_recover_cluster(cluster_id)?), true)
        } else {
            (None, false)
        };
        let valid_frame = recovered_buf.as_deref().unwrap_or(raw_slice);
        let raw = if let Some(ref key) = self.aead_key {
            let plain = aead_open_frame(key, cluster_id as u32, PZM_AAD_CLUSTER, valid_frame)?;
            execute_cluster_frame(&plain)?
        } else {
            execute_cluster_frame(valid_frame)?
        };
        if raw.len() != cd.uncompressed_len as usize {
            return Err(IsaError::CorruptStream("cluster uncompressed length mismatch"));
        }
        Ok((raw, healed))
    }
}

impl<'a> ClusterSource for MemClusterSource<'a> {
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError> {
        if self.lru_map.contains_key(&cluster_id) {
            if let Some(pos) = self.lru_order.iter().position(|&id| id == cluster_id) {
                self.lru_order.remove(pos);
            }
            self.lru_order.push_back(cluster_id);
            return Ok(self.lru_map.get(&cluster_id).unwrap().as_slice());
        }
        let (raw, healed) = self.decode_cluster(cluster_id)?;
        if healed {
            *self.clusters_healed += 1;
        }
        if self.lru_map.len() >= self.max_cached_clusters {
            if let Some(evict_id) = self.lru_order.pop_front() {
                self.lru_map.remove(&evict_id);
            }
        }
        self.lru_order.push_back(cluster_id);
        self.lru_map.insert(cluster_id, raw);
        Ok(self.lru_map.get(&cluster_id).unwrap().as_slice())
    }
}

impl MemoryArchiveState {
    fn open(
        input: &[u8],
        passphrase: Option<&[u8]>,
        limits: ResourceLimits,
    ) -> Result<Self, FfiError> {
        let archive_len = input.len() as u64;
        if archive_len < 36 {
            return Err(FfiError::corrupt("archive too small"));
        }
        let header = parse_header_v1(input).map_err(FfiError::from_isa)?;
        let aead_key = if header.is_encrypted() {
            let pass = passphrase.ok_or_else(|| {
                FfiError::auth(
                    "archive is encrypted with ChaCha20-Poly1305 (passphrase required)",
                )
            })?;
            header.derive_key(pass).map_err(FfiError::from_isa)?
        } else {
            None
        };

        let fstart = input.len() - 28;
        let footer = &input[fstart..];
        if footer[24..28] != PZM_MAGIC_TAIL {
            return Err(FfiError::corrupt("invalid MZP\\x01 footer magic"));
        }

        let idx_offset = u64::from_le_bytes(footer[0..8].try_into().unwrap());
        let idx_comp_len = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let idx_raw_len = u32::from_le_bytes(footer[16..20].try_into().unwrap());
        let idx_crc = u32::from_le_bytes(footer[20..24].try_into().unwrap());

        limits
            .validate_index_frame_bounds(archive_len, idx_offset, idx_comp_len, idx_raw_len)
            .map_err(FfiError::from_archive_msg)?;

        let idx_start = usize::try_from(idx_offset)
            .map_err(|_| FfiError::corrupt("index offset overflow"))?;
        let idx_len = usize::try_from(idx_comp_len)
            .map_err(|_| FfiError::corrupt("index length overflow"))?;
        let idx_end = idx_start
            .checked_add(idx_len)
            .ok_or_else(|| FfiError::corrupt("index offset+length overflow"))?;
        let idx_disk_frame = input
            .get(idx_start..idx_end)
            .ok_or_else(|| FfiError::corrupt("index frame out of bounds"))?;
        if crc32_ieee(idx_disk_frame) != idx_crc {
            return Err(FfiError::corrupt("index frame CRC32 mismatch"));
        }

        let idx_raw = if let Some(ref key) = aead_key {
            let plain = aead_open_frame(key, INDEX_FRAME_ID, PZM_AAD_INDEX, idx_disk_frame)
                .map_err(FfiError::from_isa)?;
            execute_cluster_frame(&plain).map_err(FfiError::from_isa)?
        } else {
            execute_cluster_frame(idx_disk_frame).map_err(FfiError::from_isa)?
        };
        if (idx_raw.len() as u64) > limits.max_index_raw_bytes {
            return Err(FfiError::limit(format!(
                "resource limit: decoded index size {} B exceeds limit {} B",
                idx_raw.len(),
                limits.max_index_raw_bytes
            )));
        }
        if idx_raw.len() != idx_raw_len as usize {
            return Err(FfiError::corrupt(format!(
                "index decoded length mismatch: declared {} B, decoded {} B",
                idx_raw_len,
                idx_raw.len()
            )));
        }
        let index = ArchiveIndex::decode(&idx_raw).map_err(FfiError::from_isa)?;
        limits
            .validate_index(&index, archive_len)
            .map_err(FfiError::from_archive_msg)?;

        let parity_range = if (header.flags & PZM_FLAG_PARITY) != 0 {
            let last_end_u64 = index
                .clusters
                .last()
                .and_then(|c| c.file_offset.checked_add(c.compressed_len as u64))
                .unwrap_or(header.data_offset as u64);
            let last_end = usize::try_from(last_end_u64).ok();
            if let Some(le) = last_end {
                if idx_start >= le.saturating_add(12)
                    && input.get(le..le + 8) == Some(PZM_PARITY_MAGIC.as_slice())
                {
                    let plen = u32::from_le_bytes(input[le + 8..le + 12].try_into().unwrap());
                    if (plen as u64) <= limits.max_parity_stripe_bytes
                        && le
                            .checked_add(12)
                            .and_then(|v| v.checked_add(plen as usize))
                            == Some(idx_start)
                    {
                        Some((le + 12, plen as usize))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let path_index = build_path_index(&index.files);

        Ok(Self {
            bytes: input.to_vec().into_boxed_slice(),
            archive_len,
            flags: header.flags,
            aead_key,
            parity_range,
            index,
            path_index,
            lru_order: VecDeque::with_capacity(STREAM_LRU_CLUSTERS),
            lru_map: HashMap::with_capacity(STREAM_LRU_CLUSTERS),
            max_cached_clusters: STREAM_LRU_CLUSTERS,
            lz_pred: Box::new(ReferenceLzPredictor::new(0)),
            clusters_healed: 0,
            limits,
        })
    }

    fn inspect_cluster_recipe(&self, cluster_id: usize) -> Result<DagRecipe, FfiError> {
        let cd = self
            .index
            .clusters
            .get(cluster_id)
            .ok_or_else(|| FfiError::arg("cluster_id out of bounds"))?;
        if (cd.compressed_len as u64) > self.limits.max_cluster_comp_bytes {
            return Err(FfiError::limit(format!(
                "resource limit: cluster {} compressed size {} B exceeds limit {} B",
                cluster_id, cd.compressed_len, self.limits.max_cluster_comp_bytes
            )));
        }
        let start = usize::try_from(cd.file_offset)
            .map_err(|_| FfiError::corrupt("cluster offset overflow"))?;
        let end = start
            .checked_add(cd.compressed_len as usize)
            .ok_or_else(|| FfiError::corrupt("cluster range overflow"))?;
        let disk_frame = self
            .bytes
            .get(start..end)
            .ok_or_else(|| FfiError::corrupt("cluster frame out of bounds"))?;
        if let Some(ref key) = self.aead_key {
            let plain = aead_open_frame(key, cluster_id as u32, PZM_AAD_CLUSTER, disk_frame)
                .map_err(FfiError::from_isa)?;
            let mut cur = 0usize;
            DagRecipe::decode(&plain, &mut cur).map_err(FfiError::from_isa)
        } else {
            let probe_len = disk_frame.len().min(2048);
            let mut cur = 0usize;
            DagRecipe::decode(&disk_frame[..probe_len], &mut cur).map_err(FfiError::from_isa)
        }
    }

    fn file_index_by_path(&self, path: &str) -> Option<usize> {
        if let Some(&idx) = self.path_index.get(path) {
            if self.index.files.get(idx).map(|f| f.path.as_str()) == Some(path) {
                return Some(idx);
            }
        }
        self.index.files.iter().position(|f| f.path == path)
    }

    fn extract_file_by_index(&mut self, file_idx: usize) -> Result<Vec<u8>, FfiError> {
        let (original_size, expected_sha, path) = {
            let entry = self
                .index
                .files
                .get(file_idx)
                .ok_or_else(|| FfiError::arg("file index out of bounds"))?;
            (entry.original_size, entry.sha256, entry.path.clone())
        };
        let mut src = MemClusterSource {
            bytes: &self.bytes,
            index: &self.index,
            aead_key: &self.aead_key,
            parity_range: self.parity_range,
            lru_order: &mut self.lru_order,
            lru_map: &mut self.lru_map,
            max_cached_clusters: self.max_cached_clusters,
            clusters_healed: &mut self.clusters_healed,
            limits: self.limits,
        };
        let bytes = eval_formula_with_scratch(
            &self.index,
            &self.index.files[file_idx].formula,
            &mut src,
            &mut self.lz_pred,
        )
        .map_err(FfiError::from_isa)?;
        if bytes.len() as u64 != original_size || sha256(&bytes) != expected_sha {
            return Err(FfiError::corrupt(format!(
                "SHA-256 verification failed on {path}"
            )));
        }
        Ok(bytes)
    }

    fn read_file_range_with_options(
        &mut self,
        file_idx: usize,
        start: u64,
        len: u64,
        strict: bool,
    ) -> Result<FileRangeRead, FfiError> {
        let (expected_total, expected_sha, path, formula_label, chunk_ids) = {
            let entry = self
                .index
                .files
                .get(file_idx)
                .ok_or_else(|| FfiError::arg("file index out of bounds"))?;
            let chunks = match &entry.formula {
                FileFormula::DirectChunks(ids) => Some(ids.clone()),
                _ => None,
            };
            (
                entry.original_size,
                entry.sha256,
                entry.path.clone(),
                entry.formula.label(),
                chunks,
            )
        };
        let Some(chunk_ids) = chunk_ids else {
            if strict {
                return Err(FfiError::range_unsupported(format!(
                    "strict range refused: entry '{path}' (formula {formula_label}) requires full reconstruction, not DirectChunks"
                )));
            }
            return Ok(FileRangeRead::NeedsFullReconstruction);
        };

        let mut total: u64 = 0;
        for &cid in &chunk_ids {
            let ch = self
                .index
                .chunks
                .get(cid as usize)
                .ok_or_else(|| FfiError::corrupt(format!("chunk_id {cid} out of bounds")))?;
            total = total
                .checked_add(ch.len as u64)
                .ok_or_else(|| FfiError::corrupt("DirectChunks length overflow"))?;
        }
        if total != expected_total {
            return Err(FfiError::corrupt(format!(
                "DirectChunks length {total} does not match file size {expected_total}"
            )));
        }
        if start > total {
            return Err(FfiError::arg(format!(
                "range start {start} beyond EOF ({total})"
            )));
        }
        let end = start.saturating_add(len).min(total);
        let out_len = (end - start) as usize;
        let mut out = vec![0u8; out_len];

        let mut src = MemClusterSource {
            bytes: &self.bytes,
            index: &self.index,
            aead_key: &self.aead_key,
            parity_range: self.parity_range,
            lru_order: &mut self.lru_order,
            lru_map: &mut self.lru_map,
            max_cached_clusters: self.max_cached_clusters,
            clusters_healed: &mut self.clusters_healed,
            limits: self.limits,
        };

        let mut file_off: u64 = 0;
        for &cid in &chunk_ids {
            let ch = self.index.chunks[cid as usize];
            let chunk_end = file_off + ch.len as u64;
            let ov_start = start.max(file_off);
            let ov_end = end.min(chunk_end);
            if ov_start < ov_end {
                let cluster = src
                    .get_cluster(ch.cluster_id as usize)
                    .map_err(FfiError::from_isa)?;
                let cs = ch.offset_in_cluster as usize + (ov_start - file_off) as usize;
                let ce = ch.offset_in_cluster as usize + (ov_end - file_off) as usize;
                let fetched = cluster.get(cs..ce).ok_or_else(|| {
                    FfiError::corrupt(format!(
                        "chunk slice {cs}..{ce} exceeds cluster {} ({} B)",
                        ch.cluster_id,
                        cluster.len()
                    ))
                })?;
                let dst_off = (ov_start - start) as usize;
                out[dst_off..dst_off + fetched.len()].copy_from_slice(fetched);
            }
            file_off = chunk_end;
        }
        if start == 0 && out_len as u64 == expected_total && sha256(&out) != expected_sha {
            return Err(FfiError::corrupt(
                "SHA-256 verification failed on whole-file range",
            ));
        }
        Ok(FileRangeRead::Partial(out))
    }
}

// ---------------------------------------------------------------------------
// Unified Backend Operations & RFC 8259 JSON Formatting
// ---------------------------------------------------------------------------

impl PrismArchive {
    fn index(&self) -> &ArchiveIndex {
        match &self.backend {
            ArchiveBackend::File(r) => &r.index,
            ArchiveBackend::Memory(r) => &r.index,
        }
    }

    fn archive_len(&self) -> u64 {
        match &self.backend {
            ArchiveBackend::File(r) => r.archive_len,
            ArchiveBackend::Memory(r) => r.archive_len,
        }
    }

    fn flags(&self) -> u32 {
        match &self.backend {
            ArchiveBackend::File(r) => r.flags,
            ArchiveBackend::Memory(r) => r.flags,
        }
    }

    fn file_count(&self) -> usize {
        self.index().files.len()
    }

    fn file_index_by_path(&self, path: &str) -> Option<usize> {
        match &self.backend {
            ArchiveBackend::File(r) => r.file_index_by_path(path),
            ArchiveBackend::Memory(r) => r.file_index_by_path(path),
        }
    }

    fn inspect_cluster_recipe(&mut self, cluster_id: usize) -> Result<DagRecipe, FfiError> {
        match &mut self.backend {
            ArchiveBackend::File(r) => r
                .inspect_cluster_recipe(cluster_id)
                .map_err(FfiError::from_archive_msg),
            ArchiveBackend::Memory(r) => r.inspect_cluster_recipe(cluster_id),
        }
    }

    fn extract_file_by_index(&mut self, file_idx: usize) -> Result<Vec<u8>, FfiError> {
        match &mut self.backend {
            ArchiveBackend::File(r) => r
                .extract_file_by_index(file_idx)
                .map_err(FfiError::from_archive_msg),
            ArchiveBackend::Memory(r) => r.extract_file_by_index(file_idx),
        }
    }

    fn read_range(
        &mut self,
        file_idx: usize,
        start: u64,
        len: u64,
        strict: bool,
    ) -> Result<(Vec<u8>, u32), FfiError> {
        let outcome = match &mut self.backend {
            ArchiveBackend::File(r) => r
                .read_file_range_with_options(file_idx, start, len, strict)
                .map_err(FfiError::from_archive_msg)?,
            ArchiveBackend::Memory(r) => {
                r.read_file_range_with_options(file_idx, start, len, strict)?
            }
        };
        match outcome {
            FileRangeRead::Partial(bytes) => Ok((bytes, PRISM_RANGE_PARTIAL)),
            FileRangeRead::NeedsFullReconstruction => {
                if strict {
                    return Err(FfiError::range_unsupported(
                        "strict range refused: entry requires full reconstruction",
                    ));
                }
                let full = self.extract_file_by_index(file_idx)?;
                let total = full.len() as u64;
                if start > total {
                    return Err(FfiError::arg(format!(
                        "range start {start} beyond EOF ({total})"
                    )));
                }
                let end = start.saturating_add(len).min(total);
                Ok((
                    full[start as usize..end as usize].to_vec(),
                    PRISM_RANGE_FULL_RECONSTRUCTION,
                ))
            }
        }
    }

    fn verify_all(&mut self) -> Result<(), FfiError> {
        let order: Vec<usize> = {
            let index = self.index();
            let mut pairs: Vec<(u32, usize)> = index
                .files
                .iter()
                .enumerate()
                .map(|(f_idx, f)| {
                    let mut cids = Vec::new();
                    f.formula.referenced_chunks(&mut cids);
                    let primary_cl = cids
                        .first()
                        .and_then(|&chid| index.chunks.get(chid as usize))
                        .map(|c| c.cluster_id)
                        .unwrap_or(0);
                    (primary_cl, f_idx)
                })
                .collect();
            pairs.sort_unstable();
            pairs.into_iter().map(|(_, f_idx)| f_idx).collect()
        };
        for f_idx in order {
            self.extract_file_by_index(f_idx)?;
        }
        Ok(())
    }

    fn inspect_json(&mut self) -> Result<String, FfiError> {
        let archive_len = self.archive_len();
        let flags = self.flags();
        let (total_orig, total_cl_uncomp, total_cl_comp, file_count, chunk_count, n_cl) = {
            let idx = self.index();
            (
                idx.files.iter().map(|f| f.original_size).sum::<u64>(),
                idx.clusters
                    .iter()
                    .map(|c| c.uncompressed_len as u64)
                    .sum::<u64>(),
                idx.clusters
                    .iter()
                    .map(|c| c.compressed_len as u64)
                    .sum::<u64>(),
                idx.files.len(),
                idx.chunks.len(),
                idx.clusters.len(),
            )
        };

        let mut s = String::with_capacity(4096);
        s.push_str("{\"archive_bytes\":");
        s.push_str(&archive_len.to_string());
        s.push_str(",\"flags\":");
        s.push_str(&flags.to_string());
        s.push_str(",\"encrypted\":");
        s.push_str(if (flags & PZM_FLAG_ENCRYPTED) != 0 {
            "true"
        } else {
            "false"
        });
        s.push_str(",\"has_parity\":");
        s.push_str(if (flags & PZM_FLAG_PARITY) != 0 {
            "true"
        } else {
            "false"
        });
        s.push_str(",\"original_bytes\":");
        s.push_str(&total_orig.to_string());
        s.push_str(",\"unique_cluster_raw_bytes\":");
        s.push_str(&total_cl_uncomp.to_string());
        s.push_str(",\"cluster_compressed_bytes\":");
        s.push_str(&total_cl_comp.to_string());
        s.push_str(",\"file_count\":");
        s.push_str(&file_count.to_string());
        s.push_str(",\"chunk_count\":");
        s.push_str(&chunk_count.to_string());
        s.push_str(",\"clusters\":[");

        for cid in 0..n_cl {
            if cid > 0 {
                s.push(',');
            }
            let cd = self.index().clusters[cid];
            let recipe = self.inspect_cluster_recipe(cid)?;
            let cls = StreamClass::from_u8(cd.stream_class);
            s.push_str("{\"id\":");
            s.push_str(&cid.to_string());
            s.push_str(",\"class\":");
            push_json_string(&mut s, cls.name());
            s.push_str(",\"raw_bytes\":");
            s.push_str(&cd.uncompressed_len.to_string());
            s.push_str(",\"comp_bytes\":");
            s.push_str(&cd.compressed_len.to_string());
            s.push_str(",\"node_count\":");
            s.push_str(&recipe.nodes.len().to_string());
            s.push_str(",\"pipeline\":");
            push_json_string(&mut s, &recipe.describe_pipeline());
            s.push('}');
        }

        s.push_str("],\"files\":[");
        let idx = self.index();
        for (fid, f) in idx.files.iter().enumerate() {
            if fid > 0 {
                s.push(',');
            }
            let mut cids = Vec::new();
            f.formula.referenced_chunks(&mut cids);
            let mut touched_clusters: Vec<u32> = cids
                .iter()
                .filter_map(|&chid| idx.chunks.get(chid as usize).map(|c| c.cluster_id))
                .collect();
            touched_clusters.sort_unstable();
            touched_clusters.dedup();

            s.push_str("{\"index\":");
            s.push_str(&fid.to_string());
            s.push_str(",\"path\":");
            push_json_string(&mut s, &f.path);
            s.push_str(",\"size\":");
            s.push_str(&f.original_size.to_string());
            s.push_str(",\"formula\":");
            push_json_string(&mut s, f.formula.label());
            s.push_str(",\"sha256\":");
            push_json_string(&mut s, &hex_sha256(&f.sha256));
            s.push_str(",\"clusters_touched\":");
            s.push_str(&touched_clusters.len().to_string());
            s.push('}');
        }
        s.push_str("]}");
        Ok(s)
    }
}

/// Escape any UTF-8 string as an RFC 8259 quoted JSON string literal,
/// escaping quotes, backslashes, and all control characters `U+0000..=U+001F`.
pub(crate) fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn profile_from_u32(profile: u32) -> Result<PackProfile, FfiError> {
    match profile {
        PRISM_PROFILE_FAST => Ok(PackProfile::Fast),
        PRISM_PROFILE_BALANCED => Ok(PackProfile::Balanced),
        PRISM_PROFILE_DENSE => Ok(PackProfile::Dense),
        PRISM_PROFILE_SEEKABLE => Ok(PackProfile::Seekable),
        _ => Err(FfiError::arg(format!(
            "invalid pack profile {profile} (expected 0=fast, 1=balanced, 2=dense, 3=seekable)"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Exported C ABI Functions
// ---------------------------------------------------------------------------

/// Return the static null-terminated UTF-8 library version string.
#[no_mangle]
pub extern "C" fn prism_ffi_version() -> *const c_char {
    FFI_VERSION_CSTR.as_ptr() as *const c_char
}

/// Return the thread-local null-terminated UTF-8 error message from the most
/// recent failing call on this thread (empty string after a successful call).
///
/// The returned pointer remains valid until the next `prism_*` call on the
/// calling thread.
#[no_mangle]
pub extern "C" fn prism_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Populate `out_limits` with the safe default [`ResourceLimits`] values.
///
/// # Safety
/// `out_limits` must be either NULL (returns `PRISM_ERR_ARG`) or a valid,
/// writable pointer to a `PrismLimits`.
#[no_mangle]
pub unsafe extern "C" fn prism_default_limits(out_limits: *mut PrismLimits) -> i32 {
    ffi_guard(|| {
        if out_limits.is_null() {
            return Err(FfiError::arg("out_limits pointer is NULL"));
        }
        let defaults = PrismLimits::from_resource_limits(ResourceLimits::default());
        unsafe {
            *out_limits = defaults;
        }
        Ok(())
    })
}

/// Open a `.pzm` archive from disk with optional passphrase and resource limits.
///
/// # Safety
/// All non-NULL pointers must be valid for reads/writes of the indicated types;
/// string pointers must be NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn prism_open_file(
    path: *const c_char,
    passphrase_or_null: *const c_char,
    limits_or_null: *const PrismLimits,
    out_handle: *mut *mut PrismArchive,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_handle(out_handle) }?;
        let path_str = unsafe { read_required_cstr(path, "path") }?;
        let pass = unsafe { read_optional_cstr(passphrase_or_null, "passphrase") }?;
        let limits = unsafe { read_optional_limits(limits_or_null) }?;

        let reader = StreamArchiveReader::open_with_passphrase_and_limits(
            Path::new(path_str),
            pass.map(str::as_bytes),
            limits,
        )
        .map_err(FfiError::from_archive_msg)?;
        let boxed = Box::new(PrismArchive {
            backend: ArchiveBackend::File(reader),
        });
        *out_slot = Box::into_raw(boxed);
        Ok(())
    })
}

/// Open a `.pzm` archive from an in-memory byte slice, copying the archive bytes
/// into the returned handle so the caller may immediately free `data`.
///
/// # Safety
/// `data` must point to at least `len` readable bytes (or be NULL, returning
/// `PRISM_ERR_ARG`). Optional pointers must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_open_memory(
    data: *const u8,
    len: usize,
    passphrase_or_null: *const c_char,
    limits_or_null: *const PrismLimits,
    out_handle: *mut *mut PrismArchive,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_handle(out_handle) }?;
        let bytes = unsafe { read_byte_slice(data, len) }?;
        let pass = unsafe { read_optional_cstr(passphrase_or_null, "passphrase") }?;
        let limits = unsafe { read_optional_limits(limits_or_null) }?;

        let state = MemoryArchiveState::open(bytes, pass.map(str::as_bytes), limits)?;
        let boxed = Box::new(PrismArchive {
            backend: ArchiveBackend::Memory(state),
        });
        *out_slot = Box::into_raw(boxed);
        Ok(())
    })
}

/// Close and free an archive handle. Passing NULL is a safe no-op.
///
/// # Safety
/// `handle` must be NULL or a live pointer previously returned by
/// `prism_open_file` or `prism_open_memory`, and must not be closed twice.
#[no_mangle]
pub unsafe extern "C" fn prism_close(handle: *mut PrismArchive) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            unsafe {
                drop(Box::from_raw(handle));
            }
        }
    }));
}

/// Write the number of file entries in `handle` into `out_count`.
///
/// # Safety
/// `handle` and `out_count` must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_file_count(
    handle: *const PrismArchive,
    out_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let archive = unsafe { borrow_archive_ref(handle) }?;
        if out_count.is_null() {
            return Err(FfiError::arg("out_count pointer is NULL"));
        }
        unsafe {
            *out_count = archive.file_count();
        }
        Ok(())
    })
}

/// Inspect archive metadata as UTF-8 JSON with full RFC 8259 control-character
/// escaping. Free `out_buf` with [`prism_buf_free`].
///
/// # Safety
/// `handle` and `out_buf` must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_inspect_json(
    handle: *mut PrismArchive,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        let archive = unsafe { borrow_archive_mut(handle) }?;
        let json = archive.inspect_json()?;
        *out_slot = PrismBuffer::from_vec(json.into_bytes());
        Ok(())
    })
}

/// Extract and SHA-256-verify the entry at `index`. Free `out_buf` with
/// [`prism_buf_free`].
///
/// # Safety
/// `handle` and `out_buf` must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_extract_file(
    handle: *mut PrismArchive,
    index: usize,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        let archive = unsafe { borrow_archive_mut(handle) }?;
        let data = archive.extract_file_by_index(index)?;
        *out_slot = PrismBuffer::from_vec(data);
        Ok(())
    })
}

/// Extract and SHA-256-verify the entry matching `path` (O(1) hash lookup).
/// Returns `PRISM_ERR_NOT_FOUND` if no entry has that path. Free `out_buf` with
/// [`prism_buf_free`].
///
/// # Safety
/// `handle`, `path` (NUL-terminated), and `out_buf` must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_extract_by_path(
    handle: *mut PrismArchive,
    path: *const c_char,
    out_buf: *mut PrismBuffer,
) -> i32 {
    ffi_guard(|| {
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        let archive = unsafe { borrow_archive_mut(handle) }?;
        let path_str = unsafe { read_required_cstr(path, "path") }?;
        let idx = archive
            .file_index_by_path(path_str)
            .ok_or_else(|| FfiError::not_found(format!("archive entry not found: {path_str}")))?;
        let data = archive.extract_file_by_index(idx)?;
        *out_slot = PrismBuffer::from_vec(data);
        Ok(())
    })
}

/// Read byte range `[start, start + len)` from file entry `index`.
///
/// If the entry uses `DirectChunks`, only overlapping clusters are decoded and
/// `*out_mode` is set to `PRISM_RANGE_PARTIAL` (1). Otherwise:
/// - when `strict != 0`, returns `PRISM_ERR_RANGE_UNSUPPORTED` (6);
/// - when `strict == 0`, reconstructs the full file, slices the range, and sets
///   `*out_mode` to `PRISM_RANGE_FULL_RECONSTRUCTION` (2).
///
/// # Safety
/// `handle`, `out_buf`, and optional `out_mode` must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_read_range(
    handle: *mut PrismArchive,
    index: usize,
    start: u64,
    len: u64,
    strict: i32,
    out_buf: *mut PrismBuffer,
    out_mode: *mut u32,
) -> i32 {
    ffi_guard(|| {
        if !out_mode.is_null() {
            unsafe {
                *out_mode = 0;
            }
        }
        let out_slot = unsafe { init_out_buf(out_buf) }?;
        let archive = unsafe { borrow_archive_mut(handle) }?;
        let (data, mode) = archive.read_range(index, start, len, strict != 0)?;
        *out_slot = PrismBuffer::from_vec(data);
        if !out_mode.is_null() {
            unsafe {
                *out_mode = mode;
            }
        }
        Ok(())
    })
}

/// Extract and SHA-256-verify every entry in `handle` in cluster order.
///
/// # Safety
/// `handle` must be valid if non-NULL.
#[no_mangle]
pub unsafe extern "C" fn prism_verify_all(handle: *mut PrismArchive) -> i32 {
    ffi_guard(|| {
        let archive = unsafe { borrow_archive_mut(handle) }?;
        archive.verify_all()
    })
}

/// Pack a file or directory at `input_path` into a `.pzm` archive at
/// `output_path`.
///
/// `profile` selects `0=fast`, `1=balanced`, `2=dense`, or `3=seekable`.
/// Passing non-NULL `passphrase_or_null` encrypts the archive with
/// ChaCha20-Poly1305. Passing non-zero `parity` embeds a striped XOR parity
/// recovery block.
///
/// # Safety
/// Non-NULL string pointers must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn prism_pack_path(
    input_path: *const c_char,
    output_path: *const c_char,
    profile: u32,
    passphrase_or_null: *const c_char,
    parity: i32,
) -> i32 {
    ffi_guard(|| {
        let input_str = unsafe { read_required_cstr(input_path, "input_path") }?;
        let output_str = unsafe { read_required_cstr(output_path, "output_path") }?;
        let prof = profile_from_u32(profile)?;
        let pass = unsafe { read_optional_cstr(passphrase_or_null, "passphrase") }?;

        let opts = PackOptions {
            level: prof.default_level(),
            verify_after: false,
            passphrase: pass.map(str::to_owned),
            parity: parity != 0,
        };
        pack_path_with_profile(Path::new(input_str), Path::new(output_str), prof, &opts)
            .map(|_| ())
            .map_err(FfiError::from_archive_msg)
    })
}

/// Free a [`PrismBuffer`] returned by `prism_*` and reset its fields to zero.
/// Passing NULL or an already-freed buffer is a safe no-op.
///
/// # Safety
/// `buf` must be NULL or point to a `PrismBuffer` returned by this library
/// (or zero-initialized).
#[no_mangle]
pub unsafe extern "C" fn prism_buf_free(buf: *mut PrismBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() {
            return;
        }
        let slot = unsafe { &mut *buf };
        let data = slot.data;
        let len = slot.len;
        let cap = slot.cap;
        *slot = PrismBuffer::empty();
        if !data.is_null() && cap > 0 && len <= cap {
            unsafe {
                drop(Vec::from_raw_parts(data, len, cap));
            }
        }
    }));
}

// ---------------------------------------------------------------------------
// Rust Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "prism_ffi_test_{}_{}_{}",
            std::process::id(),
            label,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn read_cstr(ptr: *const c_char) -> String {
        assert!(!ptr.is_null());
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned()
    }

    fn buf_to_vec(buf: &PrismBuffer) -> Vec<u8> {
        if buf.len == 0 {
            return Vec::new();
        }
        assert!(!buf.data.is_null());
        unsafe { slice::from_raw_parts(buf.data, buf.len) }.to_vec()
    }

    #[test]
    fn version_and_limits_abi_layout() {
        assert_eq!(read_cstr(prism_ffi_version()), env!("CARGO_PKG_VERSION"));
        assert_eq!(std::mem::size_of::<PrismLimits>(), 72);
        assert_eq!(std::mem::size_of::<PrismBuffer>(), 3 * std::mem::size_of::<usize>());

        let mut lim = PrismLimits {
            max_index_frame_bytes: 0,
            max_index_raw_bytes: 0,
            max_files: 0,
            max_path_bytes: 0,
            max_symlink_target_bytes: 0,
            max_cluster_comp_bytes: 0,
            max_cluster_uncomp_bytes: 0,
            max_parity_stripe_bytes: 0,
            max_total_uncompressed_bytes: 0,
        };
        assert_eq!(unsafe { prism_default_limits(&mut lim) }, PRISM_OK);
        let def = ResourceLimits::default();
        assert_eq!(lim.max_index_frame_bytes, def.max_index_frame_bytes);
        assert_eq!(lim.max_index_raw_bytes, def.max_index_raw_bytes);
        assert_eq!(lim.max_files, def.max_files as u64);
        assert_eq!(lim.max_path_bytes, def.max_path_bytes as u64);
        assert_eq!(lim.max_symlink_target_bytes, def.max_symlink_target_bytes);
        assert_eq!(lim.max_cluster_comp_bytes, def.max_cluster_comp_bytes);
        assert_eq!(lim.max_cluster_uncomp_bytes, def.max_cluster_uncomp_bytes);
        assert_eq!(lim.max_parity_stripe_bytes, def.max_parity_stripe_bytes);
        assert_eq!(
            lim.max_total_uncompressed_bytes,
            def.max_total_uncompressed_bytes
        );
    }

    #[test]
    fn null_pointer_and_bad_arg_safety() {
        let mut handle: *mut PrismArchive = ptr::null_mut();
        let mut buf = PrismBuffer::empty();
        let mut count: usize = 0;
        let mut mode: u32 = 0;

        unsafe {
            assert_eq!(prism_default_limits(ptr::null_mut()), PRISM_ERR_ARG);
            assert!(!read_cstr(prism_last_error()).is_empty());

            assert_eq!(
                prism_open_file(ptr::null(), ptr::null(), ptr::null(), &mut handle),
                PRISM_ERR_ARG
            );
            assert_eq!(
                prism_open_file(c"x.pzm".as_ptr(), ptr::null(), ptr::null(), ptr::null_mut()),
                PRISM_ERR_ARG
            );
            assert_eq!(
                prism_open_memory(ptr::null(), 10, ptr::null(), ptr::null(), &mut handle),
                PRISM_ERR_ARG
            );
            assert_eq!(
                prism_open_memory(b"abc".as_ptr(), 3, ptr::null(), ptr::null(), ptr::null_mut()),
                PRISM_ERR_ARG
            );
            assert_eq!(
                prism_open_memory(
                    b"abc".as_ptr(),
                    usize::MAX,
                    ptr::null(),
                    ptr::null(),
                    &mut handle
                ),
                PRISM_ERR_ARG
            );
            assert_eq!(prism_file_count(ptr::null(), &mut count), PRISM_ERR_ARG);
            assert_eq!(prism_inspect_json(ptr::null_mut(), &mut buf), PRISM_ERR_ARG);
            assert_eq!(prism_extract_file(ptr::null_mut(), 0, &mut buf), PRISM_ERR_ARG);
            assert_eq!(
                prism_extract_by_path(ptr::null_mut(), c"a".as_ptr(), &mut buf),
                PRISM_ERR_ARG
            );
            assert_eq!(
                prism_read_range(ptr::null_mut(), 0, 0, 4, 0, &mut buf, &mut mode),
                PRISM_ERR_ARG
            );
            assert_eq!(prism_verify_all(ptr::null_mut()), PRISM_ERR_ARG);
            assert_eq!(
                prism_pack_path(ptr::null(), c"out.pzm".as_ptr(), 0, ptr::null(), 0),
                PRISM_ERR_ARG
            );
            assert_eq!(
                prism_pack_path(c"in".as_ptr(), c"out.pzm".as_ptr(), 99, ptr::null(), 0),
                PRISM_ERR_ARG
            );

            // NULL close and buf_free must be safe no-ops.
            prism_close(ptr::null_mut());
            prism_buf_free(ptr::null_mut());
            prism_buf_free(&mut buf);
        }

        // Invalid UTF-8 rejected with PRISM_ERR_ARG.
        let bad_utf8 = [0xFFu8, 0xFEu8, 0x00u8];
        unsafe {
            assert_eq!(
                prism_open_file(
                    bad_utf8.as_ptr() as *const c_char,
                    ptr::null(),
                    ptr::null(),
                    &mut handle
                ),
                PRISM_ERR_ARG
            );
        }
    }

    #[test]
    fn json_escaping_handles_control_chars() {
        let mut out = String::new();
        push_json_string(&mut out, "a\"b\\c\n\r\t\u{08}\u{0C}\u{00}\u{1F}ok");
        assert_eq!(out, "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0000\\u001fok\"");
    }

    #[test]
    fn pack_open_memory_verify_encrypt_limits_and_io_errors() {
        let dir = temp_dir("roundtrip");
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        let payload = b"Prism FFI roundtrip payload!\n".repeat(200);
        fs::write(src_dir.join("hello.txt"), &payload).unwrap();
        fs::write(src_dir.join("empty.bin"), b"").unwrap();

        let pzm_path = dir.join("enc.pzm");
        let c_in = CString::new(src_dir.to_str().unwrap()).unwrap();
        let c_out = CString::new(pzm_path.to_str().unwrap()).unwrap();
        let c_pass = CString::new("s3cr3t-pass").unwrap();
        let c_wrong = CString::new("wrong-pass").unwrap();

        // Missing file -> PRISM_ERR_IO.
        let c_missing = CString::new(dir.join("does_not_exist.pzm").to_str().unwrap()).unwrap();
        let mut h: *mut PrismArchive = ptr::null_mut();
        assert_eq!(
            unsafe { prism_open_file(c_missing.as_ptr(), ptr::null(), ptr::null(), &mut h) },
            PRISM_ERR_IO
        );

        // Pack encrypted seekable archive with parity.
        assert_eq!(
            unsafe {
                prism_pack_path(
                    c_in.as_ptr(),
                    c_out.as_ptr(),
                    PRISM_PROFILE_SEEKABLE,
                    c_pass.as_ptr(),
                    1,
                )
            },
            PRISM_OK
        );

        // Missing password -> PRISM_ERR_AUTH.
        assert_eq!(
            unsafe { prism_open_file(c_out.as_ptr(), ptr::null(), ptr::null(), &mut h) },
            PRISM_ERR_AUTH
        );
        // Wrong password -> PRISM_ERR_AUTH.
        assert_eq!(
            unsafe { prism_open_file(c_out.as_ptr(), c_wrong.as_ptr(), ptr::null(), &mut h) },
            PRISM_ERR_AUTH
        );

        // Corrupt bytes in memory -> PRISM_ERR_CORRUPT.
        assert_eq!(
            unsafe {
                prism_open_memory(b"NOT_A_PRISM_ARCHIVE_AT_ALL_0123456789".as_ptr(), 37, ptr::null(), ptr::null(), &mut h)
            },
            PRISM_ERR_CORRUPT
        );

        // Tight file-count limit -> PRISM_ERR_LIMIT.
        let mut lim = PrismLimits::from_resource_limits(ResourceLimits::default());
        lim.max_files = 1;
        assert_eq!(
            unsafe { prism_open_file(c_out.as_ptr(), c_pass.as_ptr(), &lim, &mut h) },
            PRISM_ERR_LIMIT
        );

        // Open from memory, check missing pass/wrong pass/limit, then succeed.
        let raw_bytes = fs::read(&pzm_path).unwrap();
        assert_eq!(
            unsafe {
                prism_open_memory(raw_bytes.as_ptr(), raw_bytes.len(), ptr::null(), ptr::null(), &mut h)
            },
            PRISM_ERR_AUTH
        );
        assert_eq!(
            unsafe {
                prism_open_memory(
                    raw_bytes.as_ptr(),
                    raw_bytes.len(),
                    c_wrong.as_ptr(),
                    ptr::null(),
                    &mut h,
                )
            },
            PRISM_ERR_AUTH
        );
        assert_eq!(
            unsafe {
                prism_open_memory(raw_bytes.as_ptr(), raw_bytes.len(), c_pass.as_ptr(), &lim, &mut h)
            },
            PRISM_ERR_LIMIT
        );
        assert_eq!(
            unsafe {
                prism_open_memory(
                    raw_bytes.as_ptr(),
                    raw_bytes.len(),
                    c_pass.as_ptr(),
                    ptr::null(),
                    &mut h,
                )
            },
            PRISM_OK
        );
        assert!(!h.is_null());

        let mut count = 0usize;
        assert_eq!(unsafe { prism_file_count(h, &mut count) }, PRISM_OK);
        assert_eq!(count, 2);
        assert_eq!(unsafe { prism_verify_all(h) }, PRISM_OK);

        // Extract by path (found & not found) and empty entry.
        let mut buf = PrismBuffer::empty();
        assert_eq!(
            unsafe { prism_extract_by_path(h, c"hello.txt".as_ptr(), &mut buf) },
            PRISM_OK
        );
        assert_eq!(buf_to_vec(&buf), payload);
        unsafe { prism_buf_free(&mut buf) };
        assert!(buf.data.is_null() && buf.len == 0 && buf.cap == 0);

        assert_eq!(
            unsafe { prism_extract_by_path(h, c"empty.bin".as_ptr(), &mut buf) },
            PRISM_OK
        );
        assert!(buf.data.is_null() && buf.len == 0 && buf.cap == 0);

        assert_eq!(
            unsafe { prism_extract_by_path(h, c"missing.txt".as_ptr(), &mut buf) },
            PRISM_ERR_NOT_FOUND
        );

        // Partial range read on seekable archive.
        let hello_idx = unsafe { (*h).file_index_by_path("hello.txt").unwrap() };
        let mut mode = 0u32;
        assert_eq!(
            unsafe { prism_read_range(h, hello_idx, 6, 12, 1, &mut buf, &mut mode) },
            PRISM_OK
        );
        assert_eq!(mode, PRISM_RANGE_PARTIAL);
        assert_eq!(buf_to_vec(&buf), &payload[6..18]);
        unsafe { prism_buf_free(&mut buf) };

        // Inspect JSON works on memory handle too.
        assert_eq!(unsafe { prism_inspect_json(h, &mut buf) }, PRISM_OK);
        let json = String::from_utf8(buf_to_vec(&buf)).unwrap();
        assert!(json.contains("\"encrypted\":true"));
        assert!(json.contains("\"has_parity\":true"));
        assert!(json.contains("hello.txt"));
        unsafe { prism_buf_free(&mut buf) };

        unsafe { prism_close(h) };
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn panic_is_caught_at_boundary() {
        let code = ffi_guard(|| panic!("synthetic boom"));
        assert_eq!(code, PRISM_ERR_PANIC);
        assert!(read_cstr(prism_last_error()).contains("synthetic boom"));
    }

    #[test]
    fn demo_showcase_and_strict_range_rejection() {
        let sample = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../samples/demo_showcase.pzm");
        let c_sample = CString::new(sample.to_str().unwrap()).unwrap();
        let mut h: *mut PrismArchive = ptr::null_mut();
        assert_eq!(
            unsafe { prism_open_file(c_sample.as_ptr(), ptr::null(), ptr::null(), &mut h) },
            PRISM_OK
        );
        assert_eq!(unsafe { prism_verify_all(h) }, PRISM_OK);

        let mut count = 0usize;
        assert_eq!(unsafe { prism_file_count(h, &mut count) }, PRISM_OK);
        assert_eq!(count, 12);

        // Verify range read modes across all entries in demo_showcase.
        let mut saw_partial = false;
        let mut saw_full = false;
        let mut buf = PrismBuffer::empty();
        let mut mode = 0u32;
        for i in 0..count {
            let strict_rc =
                unsafe { prism_read_range(h, i, 0, 16, 1, &mut buf, &mut mode) };
            if strict_rc == PRISM_OK {
                assert_eq!(mode, PRISM_RANGE_PARTIAL);
                saw_partial = true;
                unsafe { prism_buf_free(&mut buf) };
            } else {
                assert_eq!(strict_rc, PRISM_ERR_RANGE_UNSUPPORTED);
                let fallback_rc =
                    unsafe { prism_read_range(h, i, 0, 16, 0, &mut buf, &mut mode) };
                assert_eq!(fallback_rc, PRISM_OK);
                assert_eq!(mode, PRISM_RANGE_FULL_RECONSTRUCTION);
                saw_full = true;
                unsafe { prism_buf_free(&mut buf) };
            }
        }
        assert!(saw_partial && saw_full);
        unsafe { prism_close(h) };
    }
}
