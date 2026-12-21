#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use prism_isa::crypto::aead_open_frame;
use prism_isa::{
    crc32_ieee, parse_header_v1, read_varint, sha256, write_varint, DagRecipe, IsaError,
    PZM_FLAG_PARITY, PZM_MAGIC_TAIL,
};

use crate::deflate_replay::{replay_deflate_decode_with_scratch, ReferenceLzPredictor};
use crate::execute_cluster_frame;
use crate::jpeg_replay::{replay_jpeg_10streams, replay_jpeg_v2_multiscan};
use crate::transforms::{png_apply_filters, ycocg8_decode};

pub const PZM_PARITY_MAGIC: [u8; 8] = *b"PZMPAR01";
const MAX_FORMULA_DEPTH: usize = 32;
const MAX_PREALLOC_BYTES: usize = 4 * 1024 * 1024;

#[inline]
fn read_varint_u32(buf: &[u8], cur: &mut usize) -> Result<u32, IsaError> {
    u32::try_from(read_varint(buf, cur)?).map_err(|_| IsaError::CorruptStream("varint exceeds u32"))
}

#[inline]
fn read_varint_usize(buf: &[u8], cur: &mut usize) -> Result<usize, IsaError> {
    usize::try_from(read_varint(buf, cur)?).map_err(|_| IsaError::CorruptStream("varint exceeds usize"))
}

#[inline]
fn checked_count(buf: &[u8], cur: &mut usize, min_bytes_per_item: usize) -> Result<usize, IsaError> {
    let n = read_varint_usize(buf, cur)?;
    let rem = buf.len().saturating_sub(*cur);
    let max_possible = if min_bytes_per_item <= 1 {
        rem
    } else {
        rem / min_bytes_per_item
    };
    if n > max_possible {
        return Err(IsaError::UnexpectedEof);
    }
    Ok(n)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkDescriptor {
    pub cluster_id: u32,
    pub offset_in_cluster: u32,
    pub len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterDescriptor {
    pub file_offset: u64,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
    pub stream_class: u8,
    pub crc32: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipEntryBinding {
    pub prefix_gap_chunk: u32,
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub is_deflated: bool,
    pub inner_formula: BoxFormula,
    pub deflate_recipe_chunk: Option<u32>,
    pub expected_compressed_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TarEntryBinding {
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub inner_formula: BoxFormula,
    pub expected_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentedStreamBinding {
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub canonical_chunks: Vec<u32>,
    pub recipe_chunk: u32,
    pub expected_compressed_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestedPdfSegmentBinding {
    pub prefix_offset: u32,
    pub prefix_len: u32,
    pub inner_formula: BoxFormula,
    pub recipe_chunk: u32,
    pub expected_compressed_len: u32,
}

/// Self-describing bit-exact reconstruction formula for each file in the `.pzm` Directory Index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileFormula {
    /// `0x00`: Direct concatenation of canonical content-defined chunks (`FastCDC`).
    DirectChunks(Vec<u32>),
    /// `0x01`: Single-stream DEFLATE/zlib/gzip container reconstructed via `ReplayDeflate`.
    PeeledDeflate {
        canonical_chunks: Vec<u32>,
        recipe_chunk: u32,
        original_len: u32,
    },
    /// `0x02`: Peeled PNG image with canonical unfiltered YCoCgR-8 pixel planes + exact filter/IDAT replay.
    PeeledPng {
        bpp: u8,
        stride_bytes: u32,
        ycocg: bool,
        filter_chunk: u32,
        pixel_chunks: Vec<u32>,
        recipe_chunk: u32,
        original_len: u32,
    },
    /// `0x03`: Multi-entry `.zip` / `.docx` / `.xlsx` / `.epub` / `.whl` container.
    PeeledZip {
        gap_blob_chunk: u32,
        entries: Vec<ZipEntryBinding>,
        suffix_offset: u32,
        suffix_len: u32,
        original_len: u32,
    },
    /// `0x04`: Multi-stream **PDF `/FlateDecode`** container.
    PeeledPdf {
        gap_blob_chunk: u32,
        segments: Vec<SegmentedStreamBinding>,
        suffix_offset: u32,
        suffix_len: u32,
        original_len: u32,
    },
    /// `0x05`: Legacy v0.2 10-band Baseline Sequential JPEG (`SOF0`).
    PeeledJpeg {
        stream_chunks: [u32; 10],
        recipe_chunk: u32,
        original_len: u32,
    },
    /// `0x06`: Prism v1.0 2D Spatial-DCT (`Opcode::DctSpatial`) + Multi-Scan Progressive/Baseline
    /// (`SOF0`/`SOF1`/`SOF2`) bit-exact JPEG reconstruction!
    PeeledJpegV2 {
        comp_grid_chunks: Vec<Vec<u32>>,
        recipe_chunk: u32,
        original_len: u32,
    },
    /// `0x07`: Multi-entry POSIX `ustar` / GNU `.tar` container (recursive inner peeling!).
    PeeledTar {
        gap_blob_chunk: u32,
        entries: Vec<TarEntryBinding>,
        suffix_offset: u32,
        suffix_len: u32,
        original_len: u32,
    },
    /// `0x08` (format 1.2): the output of `base` with the outputs of other
    /// formulas inserted at given offsets. Used for PDFs whose embedded
    /// `/DCTDecode` JPEG images are peeled on their own while the rest of the
    /// PDF keeps its `/FlateDecode` peeling.
    Spliced {
        base: BoxFormula,
        inserts: Vec<SpliceInsert>,
        original_len: u32,
    },
    /// `0x09` (format 1.3): DEFLATE/zlib/gzip container whose decompressed
    /// payload is itself reconstructed by `inner_formula` (e.g. `.tar.gz` ->
    /// `PeeledTar` with inner files routed to matching solid clusters).
    PeeledDeflateNested {
        inner_formula: BoxFormula,
        recipe_chunk: u32,
        original_len: u32,
    },
    /// `0x0A`: Multi-stream PDF container whose `/FlateDecode` payloads can
    /// themselves be nested containers (`PDF -> PDF -> XLSX/JPEG/Flate`).
    PeeledPdfNested {
        gap_blob_chunk: u32,
        segments: Vec<NestedPdfSegmentBinding>,
        suffix_offset: u32,
        suffix_len: u32,
        original_len: u32,
    },
}

/// One insertion for [`FileFormula::Spliced`]: `inner` is evaluated and placed
/// at byte `at` of the base output (offsets are in base coordinates and must
/// not decrease).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpliceInsert {
    pub at: u32,
    pub inner: BoxFormula,
    pub expected_len: u32,
}

pub type BoxFormula = Box<FileFormula>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileEntry {
    pub path: String,
    pub original_size: u64,
    pub mode: u32,
    pub mtime: u64,
    pub sha256: [u8; 32],
    pub formula: FileFormula,
}

pub const PMX1_MAGIC: [u8; 4] = *b"PMX1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtXattr {
    pub name: String,
    pub value: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseExtent {
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtFileMeta {
    pub file_idx: u32,
    pub mtime_ns: Option<(i64, u32)>,
    pub hardlink_target_idx: Option<u32>,
    pub sparse: Option<(u64, Vec<SparseExtent>)>,
    pub xattrs: Vec<ExtXattr>,
}

impl ExtFileMeta {
    pub fn is_empty(&self) -> bool {
        self.mtime_ns.is_none()
            && self.hardlink_target_idx.is_none()
            && self.sparse.is_none()
            && self.xattrs.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtDirMeta {
    pub path: String,
    pub mode: u32,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub xattrs: Vec<ExtXattr>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtMetadataTable {
    pub files: Vec<ExtFileMeta>,
    pub dirs: Vec<ExtDirMeta>,
}

impl ExtMetadataTable {
    pub fn is_empty(&self) -> bool {
        self.files.is_empty() && self.dirs.is_empty()
    }

    pub fn find_file(&self, file_idx: usize) -> Option<&ExtFileMeta> {
        let target = file_idx as u32;
        self.files
            .binary_search_by_key(&target, |f| f.file_idx)
            .ok()
            .map(|i| &self.files[i])
    }
}

#[derive(Debug, Clone)]
pub struct ArchiveIndex {
    pub clusters: Vec<ClusterDescriptor>,
    pub chunks: Vec<ChunkDescriptor>,
    pub files: Vec<FileEntry>,
    pub ext_meta: Option<ExtMetadataTable>,
}

impl FileFormula {
    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::DirectChunks(ids) => {
                out.push(0);
                write_varint(ids.len() as u64, out);
                for &id in ids {
                    write_varint(id as u64, out);
                }
            }
            Self::PeeledDeflate {
                canonical_chunks,
                recipe_chunk,
                original_len,
            } => {
                out.push(1);
                write_varint(canonical_chunks.len() as u64, out);
                for &id in canonical_chunks {
                    write_varint(id as u64, out);
                }
                write_varint(*recipe_chunk as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledPng {
                bpp,
                stride_bytes,
                ycocg,
                filter_chunk,
                pixel_chunks,
                recipe_chunk,
                original_len,
            } => {
                out.push(2);
                out.push(*bpp);
                write_varint(*stride_bytes as u64, out);
                out.push(u8::from(*ycocg));
                write_varint(*filter_chunk as u64, out);
                write_varint(pixel_chunks.len() as u64, out);
                for &id in pixel_chunks {
                    write_varint(id as u64, out);
                }
                write_varint(*recipe_chunk as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledZip {
                gap_blob_chunk,
                entries,
                suffix_offset,
                suffix_len,
                original_len,
            } => {
                out.push(3);
                write_varint(*gap_blob_chunk as u64, out);
                write_varint(entries.len() as u64, out);
                for e in entries {
                    write_varint(e.prefix_gap_chunk as u64, out);
                    write_varint(e.prefix_offset as u64, out);
                    write_varint(e.prefix_len as u64, out);
                    out.push(u8::from(e.is_deflated));
                    e.inner_formula.encode(out);
                    match e.deflate_recipe_chunk {
                        Some(rc) => {
                            out.push(1);
                            write_varint(rc as u64, out);
                        }
                        None => out.push(0),
                    }
                    write_varint(e.expected_compressed_len as u64, out);
                }
                write_varint(*suffix_offset as u64, out);
                write_varint(*suffix_len as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledPdf {
                gap_blob_chunk,
                segments,
                suffix_offset,
                suffix_len,
                original_len,
            } => {
                out.push(4);
                write_varint(*gap_blob_chunk as u64, out);
                write_varint(segments.len() as u64, out);
                for seg in segments {
                    write_varint(seg.prefix_offset as u64, out);
                    write_varint(seg.prefix_len as u64, out);
                    write_varint(seg.canonical_chunks.len() as u64, out);
                    for &cid in &seg.canonical_chunks {
                        write_varint(cid as u64, out);
                    }
                    write_varint(seg.recipe_chunk as u64, out);
                    write_varint(seg.expected_compressed_len as u64, out);
                }
                write_varint(*suffix_offset as u64, out);
                write_varint(*suffix_len as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledJpeg {
                stream_chunks,
                recipe_chunk,
                original_len,
            } => {
                out.push(5);
                for &cid in stream_chunks {
                    write_varint(cid as u64, out);
                }
                write_varint(*recipe_chunk as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledJpegV2 {
                comp_grid_chunks,
                recipe_chunk,
                original_len,
            } => {
                out.push(6);
                write_varint(comp_grid_chunks.len() as u64, out);
                for cvec in comp_grid_chunks {
                    write_varint(cvec.len() as u64, out);
                    for &cid in cvec {
                        write_varint(cid as u64, out);
                    }
                }
                write_varint(*recipe_chunk as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledTar {
                gap_blob_chunk,
                entries,
                suffix_offset,
                suffix_len,
                original_len,
            } => {
                out.push(7);
                write_varint(*gap_blob_chunk as u64, out);
                write_varint(entries.len() as u64, out);
                for e in entries {
                    write_varint(e.prefix_offset as u64, out);
                    write_varint(e.prefix_len as u64, out);
                    e.inner_formula.encode(out);
                    write_varint(e.expected_len as u64, out);
                }
                write_varint(*suffix_offset as u64, out);
                write_varint(*suffix_len as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::Spliced {
                base,
                inserts,
                original_len,
            } => {
                out.push(8);
                base.encode(out);
                write_varint(inserts.len() as u64, out);
                for ins in inserts {
                    write_varint(ins.at as u64, out);
                    ins.inner.encode(out);
                    write_varint(ins.expected_len as u64, out);
                }
                write_varint(*original_len as u64, out);
            }
            Self::PeeledDeflateNested {
                inner_formula,
                recipe_chunk,
                original_len,
            } => {
                out.push(9);
                inner_formula.encode(out);
                write_varint(*recipe_chunk as u64, out);
                write_varint(*original_len as u64, out);
            }
            Self::PeeledPdfNested {
                gap_blob_chunk,
                segments,
                suffix_offset,
                suffix_len,
                original_len,
            } => {
                out.push(10);
                write_varint(*gap_blob_chunk as u64, out);
                write_varint(segments.len() as u64, out);
                for seg in segments {
                    write_varint(seg.prefix_offset as u64, out);
                    write_varint(seg.prefix_len as u64, out);
                    seg.inner_formula.encode(out);
                    write_varint(seg.recipe_chunk as u64, out);
                    write_varint(seg.expected_compressed_len as u64, out);
                }
                write_varint(*suffix_offset as u64, out);
                write_varint(*suffix_len as u64, out);
                write_varint(*original_len as u64, out);
            }
        }
    }

    pub fn decode(buf: &[u8], cur: &mut usize) -> Result<Self, IsaError> {
        Self::decode_with_depth(buf, cur, 0)
    }

    fn decode_with_depth(buf: &[u8], cur: &mut usize, depth: usize) -> Result<Self, IsaError> {
        if depth > MAX_FORMULA_DEPTH {
            return Err(IsaError::CorruptStream("FileFormula nesting depth exceeded"));
        }
        if *cur >= buf.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let tag = buf[*cur];
        *cur += 1;
        match tag {
            0 => {
                let n = checked_count(buf, cur, 1)?;
                let mut ids = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    ids.push(read_varint_u32(buf, cur)?);
                }
                Ok(Self::DirectChunks(ids))
            }
            1 => {
                let n = checked_count(buf, cur, 1)?;
                let mut canonical_chunks = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    canonical_chunks.push(read_varint_u32(buf, cur)?);
                }
                let recipe_chunk = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledDeflate {
                    canonical_chunks,
                    recipe_chunk,
                    original_len,
                })
            }
            2 => {
                if *cur >= buf.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let bpp = buf[*cur];
                *cur += 1;
                let stride_bytes = read_varint_u32(buf, cur)?;
                if *cur >= buf.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let ycocg = buf[*cur] != 0;
                *cur += 1;
                let filter_chunk = read_varint_u32(buf, cur)?;
                let n = checked_count(buf, cur, 1)?;
                let mut pixel_chunks = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    pixel_chunks.push(read_varint_u32(buf, cur)?);
                }
                let recipe_chunk = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledPng {
                    bpp,
                    stride_bytes,
                    ycocg,
                    filter_chunk,
                    pixel_chunks,
                    recipe_chunk,
                    original_len,
                })
            }
            3 => {
                let gap_blob_chunk = read_varint_u32(buf, cur)?;
                let n = checked_count(buf, cur, 7)?;
                let mut entries = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    let prefix_gap_chunk = read_varint_u32(buf, cur)?;
                    let prefix_offset = read_varint_u32(buf, cur)?;
                    let prefix_len = read_varint_u32(buf, cur)?;
                    if *cur >= buf.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let is_deflated = buf[*cur] != 0;
                    *cur += 1;
                    let inner_formula = Box::new(Self::decode_with_depth(buf, cur, depth + 1)?);
                    if *cur >= buf.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let has_rc = buf[*cur] != 0;
                    *cur += 1;
                    let deflate_recipe_chunk = if has_rc {
                        Some(read_varint_u32(buf, cur)?)
                    } else {
                        None
                    };
                    let expected_compressed_len = read_varint_u32(buf, cur)?;
                    entries.push(ZipEntryBinding {
                        prefix_gap_chunk,
                        prefix_offset,
                        prefix_len,
                        is_deflated,
                        inner_formula,
                        deflate_recipe_chunk,
                        expected_compressed_len,
                    });
                }
                let suffix_offset = read_varint_u32(buf, cur)?;
                let suffix_len = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledZip {
                    gap_blob_chunk,
                    entries,
                    suffix_offset,
                    suffix_len,
                    original_len,
                })
            }
            4 => {
                let gap_blob_chunk = read_varint_u32(buf, cur)?;
                let n = checked_count(buf, cur, 5)?;
                let mut segments = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    let prefix_offset = read_varint_u32(buf, cur)?;
                    let prefix_len = read_varint_u32(buf, cur)?;
                    let cn = checked_count(buf, cur, 1)?;
                    let mut canonical_chunks = Vec::with_capacity(cn.min(4096));
                    for _ in 0..cn {
                        canonical_chunks.push(read_varint_u32(buf, cur)?);
                    }
                    let recipe_chunk = read_varint_u32(buf, cur)?;
                    let expected_compressed_len = read_varint_u32(buf, cur)?;
                    segments.push(SegmentedStreamBinding {
                        prefix_offset,
                        prefix_len,
                        canonical_chunks,
                        recipe_chunk,
                        expected_compressed_len,
                    });
                }
                let suffix_offset = read_varint_u32(buf, cur)?;
                let suffix_len = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledPdf {
                    gap_blob_chunk,
                    segments,
                    suffix_offset,
                    suffix_len,
                    original_len,
                })
            }
            5 => {
                let mut stream_chunks = [0u32; 10];
                for slot in &mut stream_chunks {
                    *slot = read_varint_u32(buf, cur)?;
                }
                let recipe_chunk = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledJpeg {
                    stream_chunks,
                    recipe_chunk,
                    original_len,
                })
            }
            6 => {
                let ncomp = read_varint_usize(buf, cur)?;
                if ncomp == 0 || ncomp > 4 {
                    return Err(IsaError::CorruptStream("invalid PeeledJpegV2 component count"));
                }
                let mut comp_grid_chunks = Vec::with_capacity(ncomp);
                for _ in 0..ncomp {
                    let cn = checked_count(buf, cur, 1)?;
                    let mut cvec = Vec::with_capacity(cn.min(4096));
                    for _ in 0..cn {
                        cvec.push(read_varint_u32(buf, cur)?);
                    }
                    comp_grid_chunks.push(cvec);
                }
                let recipe_chunk = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledJpegV2 {
                    comp_grid_chunks,
                    recipe_chunk,
                    original_len,
                })
            }
            7 => {
                let gap_blob_chunk = read_varint_u32(buf, cur)?;
                let n = checked_count(buf, cur, 4)?;
                let mut entries = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    let prefix_offset = read_varint_u32(buf, cur)?;
                    let prefix_len = read_varint_u32(buf, cur)?;
                    let inner_formula = Box::new(Self::decode_with_depth(buf, cur, depth + 1)?);
                    let expected_len = read_varint_u32(buf, cur)?;
                    entries.push(TarEntryBinding {
                        prefix_offset,
                        prefix_len,
                        inner_formula,
                        expected_len,
                    });
                }
                let suffix_offset = read_varint_u32(buf, cur)?;
                let suffix_len = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledTar {
                    gap_blob_chunk,
                    entries,
                    suffix_offset,
                    suffix_len,
                    original_len,
                })
            }
            8 => {
                let base = Box::new(Self::decode_with_depth(buf, cur, depth + 1)?);
                let n = checked_count(buf, cur, 3)?;
                let mut inserts = Vec::with_capacity(n.min(65536));
                for _ in 0..n {
                    let at = read_varint_u32(buf, cur)?;
                    let inner = Box::new(Self::decode_with_depth(buf, cur, depth + 1)?);
                    let expected_len = read_varint_u32(buf, cur)?;
                    inserts.push(SpliceInsert { at, inner, expected_len });
                }
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::Spliced {
                    base,
                    inserts,
                    original_len,
                })
            }
            9 => {
                let inner_formula = Box::new(Self::decode_with_depth(buf, cur, depth + 1)?);
                let recipe_chunk = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledDeflateNested {
                    inner_formula,
                    recipe_chunk,
                    original_len,
                })
            }
            10 => {
                let gap_blob_chunk = read_varint_u32(buf, cur)?;
                let n = checked_count(buf, cur, 5)?;
                let mut segments = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    let prefix_offset = read_varint_u32(buf, cur)?;
                    let prefix_len = read_varint_u32(buf, cur)?;
                    let inner_formula = Box::new(Self::decode_with_depth(buf, cur, depth + 1)?);
                    let recipe_chunk = read_varint_u32(buf, cur)?;
                    let expected_compressed_len = read_varint_u32(buf, cur)?;
                    segments.push(NestedPdfSegmentBinding {
                        prefix_offset,
                        prefix_len,
                        inner_formula,
                        recipe_chunk,
                        expected_compressed_len,
                    });
                }
                let suffix_offset = read_varint_u32(buf, cur)?;
                let suffix_len = read_varint_u32(buf, cur)?;
                let original_len = read_varint_u32(buf, cur)?;
                Ok(Self::PeeledPdfNested {
                    gap_blob_chunk,
                    segments,
                    suffix_offset,
                    suffix_len,
                    original_len,
                })
            }
            _ => Err(IsaError::CorruptStream(
                "unknown FileFormula tag (archive is corrupt or needs a newer Prism)",
            )),
        }
    }

    pub fn referenced_chunks(&self, out: &mut Vec<u32>) {
        match self {
            Self::DirectChunks(ids) => out.extend_from_slice(ids),
            Self::PeeledDeflate {
                canonical_chunks,
                recipe_chunk,
                ..
            } => {
                out.extend_from_slice(canonical_chunks);
                out.push(*recipe_chunk);
            }
            Self::PeeledPng {
                filter_chunk,
                pixel_chunks,
                recipe_chunk,
                ..
            } => {
                out.push(*filter_chunk);
                out.extend_from_slice(pixel_chunks);
                out.push(*recipe_chunk);
            }
            Self::PeeledZip {
                gap_blob_chunk,
                entries,
                ..
            } => {
                out.push(*gap_blob_chunk);
                for e in entries {
                    out.push(e.prefix_gap_chunk);
                    e.inner_formula.referenced_chunks(out);
                    if let Some(rc) = e.deflate_recipe_chunk {
                        out.push(rc);
                    }
                }
            }
            Self::PeeledPdf {
                gap_blob_chunk,
                segments,
                ..
            } => {
                out.push(*gap_blob_chunk);
                for s in segments {
                    out.extend_from_slice(&s.canonical_chunks);
                    out.push(s.recipe_chunk);
                }
            }
            Self::PeeledJpeg {
                stream_chunks,
                recipe_chunk,
                ..
            } => {
                out.extend_from_slice(stream_chunks);
                out.push(*recipe_chunk);
            }
            Self::PeeledJpegV2 {
                comp_grid_chunks,
                recipe_chunk,
                ..
            } => {
                for cvec in comp_grid_chunks {
                    out.extend_from_slice(cvec);
                }
                out.push(*recipe_chunk);
            }
            Self::PeeledTar {
                gap_blob_chunk,
                entries,
                ..
            } => {
                out.push(*gap_blob_chunk);
                for e in entries {
                    e.inner_formula.referenced_chunks(out);
                }
            }
            Self::Spliced { base, inserts, .. } => {
                base.referenced_chunks(out);
                for ins in inserts {
                    ins.inner.referenced_chunks(out);
                }
            }
            Self::PeeledDeflateNested {
                inner_formula,
                recipe_chunk,
                ..
            } => {
                inner_formula.referenced_chunks(out);
                out.push(*recipe_chunk);
            }
            Self::PeeledPdfNested {
                gap_blob_chunk,
                segments,
                ..
            } => {
                out.push(*gap_blob_chunk);
                for seg in segments {
                    seg.inner_formula.referenced_chunks(out);
                    out.push(seg.recipe_chunk);
                }
            }
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::DirectChunks(_) => "Canonical",
            Self::PeeledDeflate { .. } => "PeeledDeflate",
            Self::PeeledPng { .. } => "PeeledPNG+YCoCgR",
            Self::PeeledZip { .. } => "PeeledZIP/Office",
            Self::PeeledPdf { .. } => "PeeledPDF/Flate",
            Self::PeeledJpeg { .. } => "PeeledJPEG/DCT",
            Self::PeeledJpegV2 { .. } => "PeeledJPEG/Spatial",
            Self::PeeledTar { .. } => "PeeledTAR",
            Self::Spliced { .. } => "Spliced",
            Self::PeeledDeflateNested { .. } => "PeeledDeflate+Nested",
            Self::PeeledPdfNested { .. } => "PeeledPDF+Nested",
        }
    }
}

impl ArchiveIndex {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        write_varint(self.clusters.len() as u64, &mut out);
        for c in &self.clusters {
            write_varint(c.file_offset, &mut out);
            write_varint(c.compressed_len as u64, &mut out);
            write_varint(c.uncompressed_len as u64, &mut out);
            out.push(c.stream_class);
            out.extend_from_slice(&c.crc32.to_le_bytes());
        }

        write_varint(self.chunks.len() as u64, &mut out);
        for ch in &self.chunks {
            write_varint(ch.cluster_id as u64, &mut out);
            write_varint(ch.offset_in_cluster as u64, &mut out);
            write_varint(ch.len as u64, &mut out);
        }

        write_varint(self.files.len() as u64, &mut out);
        for f in &self.files {
            let pb = f.path.as_bytes();
            write_varint(pb.len() as u64, &mut out);
            out.extend_from_slice(pb);
            write_varint(f.original_size, &mut out);
            write_varint(f.mode as u64, &mut out);
            write_varint(f.mtime, &mut out);
            out.extend_from_slice(&f.sha256);
            f.formula.encode(&mut out);
        }
        if let Some(ref ext) = self.ext_meta {
            if !ext.is_empty() {
                out.extend_from_slice(&PMX1_MAGIC);
                out.push(1u8); // version
                write_varint(ext.files.len() as u64, &mut out);
                for ef in &ext.files {
                    write_varint(ef.file_idx as u64, &mut out);
                    let mut mask = 0u8;
                    if ef.mtime_ns.is_some() {
                        mask |= 1;
                    }
                    if ef.hardlink_target_idx.is_some() {
                        mask |= 2;
                    }
                    if ef.sparse.is_some() {
                        mask |= 4;
                    }
                    if !ef.xattrs.is_empty() {
                        mask |= 8;
                    }
                    out.push(mask);
                    if let Some((sec, nsec)) = ef.mtime_ns {
                        write_varint(prism_isa::zig_zag_encode(sec), &mut out);
                        write_varint(nsec as u64, &mut out);
                    }
                    if let Some(tgt) = ef.hardlink_target_idx {
                        write_varint(tgt as u64, &mut out);
                    }
                    if let Some((logical_sz, ref exts)) = ef.sparse {
                        write_varint(logical_sz, &mut out);
                        write_varint(exts.len() as u64, &mut out);
                        for ex in exts {
                            write_varint(ex.offset, &mut out);
                            write_varint(ex.len, &mut out);
                        }
                    }
                    if !ef.xattrs.is_empty() {
                        write_varint(ef.xattrs.len() as u64, &mut out);
                        for xa in &ef.xattrs {
                            let nb = xa.name.as_bytes();
                            write_varint(nb.len() as u64, &mut out);
                            out.extend_from_slice(nb);
                            write_varint(xa.value.len() as u64, &mut out);
                            out.extend_from_slice(&xa.value);
                        }
                    }
                }
                write_varint(ext.dirs.len() as u64, &mut out);
                for ed in &ext.dirs {
                    let pb = ed.path.as_bytes();
                    write_varint(pb.len() as u64, &mut out);
                    out.extend_from_slice(pb);
                    write_varint(ed.mode as u64, &mut out);
                    write_varint(prism_isa::zig_zag_encode(ed.mtime_sec), &mut out);
                    write_varint(ed.mtime_nsec as u64, &mut out);
                    write_varint(ed.xattrs.len() as u64, &mut out);
                    for xa in &ed.xattrs {
                        let nb = xa.name.as_bytes();
                        write_varint(nb.len() as u64, &mut out);
                        out.extend_from_slice(nb);
                        write_varint(xa.value.len() as u64, &mut out);
                        out.extend_from_slice(&xa.value);
                    }
                }
            }
        }
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, IsaError> {
        let mut cur = 0usize;
        let num_clusters = checked_count(buf, &mut cur, 8)?;
        let mut clusters = Vec::with_capacity(num_clusters.min(65536));
        for _ in 0..num_clusters {
            let file_offset = read_varint(buf, &mut cur)?;
            let compressed_len = read_varint_u32(buf, &mut cur)?;
            let uncompressed_len = read_varint_u32(buf, &mut cur)?;
            if cur.checked_add(5).map_or(true, |e| e > buf.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            let stream_class = buf[cur];
            let crc32 = u32::from_le_bytes([
                buf[cur + 1],
                buf[cur + 2],
                buf[cur + 3],
                buf[cur + 4],
            ]);
            cur += 5;
            clusters.push(ClusterDescriptor {
                file_offset,
                compressed_len,
                uncompressed_len,
                stream_class,
                crc32,
            });
        }

        let num_chunks = checked_count(buf, &mut cur, 3)?;
        let mut chunks = Vec::with_capacity(num_chunks.min(262144));
        for _ in 0..num_chunks {
            let cluster_id = read_varint_u32(buf, &mut cur)?;
            let offset_in_cluster = read_varint_u32(buf, &mut cur)?;
            let len = read_varint_u32(buf, &mut cur)?;
            chunks.push(ChunkDescriptor {
                cluster_id,
                offset_in_cluster,
                len,
            });
        }

        let num_files = checked_count(buf, &mut cur, 37)?;
        let mut files = Vec::with_capacity(num_files.min(131072));
        for _ in 0..num_files {
            let plen = read_varint_usize(buf, &mut cur)?;
            let pend = cur.checked_add(plen).ok_or(IsaError::UnexpectedEof)?;
            if pend > buf.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let path = core::str::from_utf8(&buf[cur..pend])
                .map_err(|_| IsaError::CorruptStream("non-UTF8 file path"))?;
            cur = pend;
            let original_size = read_varint(buf, &mut cur)?;
            let mode = read_varint_u32(buf, &mut cur)?;
            let mtime = read_varint(buf, &mut cur)?;
            if cur.checked_add(32).map_or(true, |e| e > buf.len()) {
                return Err(IsaError::UnexpectedEof);
            }
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&buf[cur..cur + 32]);
            cur += 32;
            let formula = FileFormula::decode(buf, &mut cur)?;
            files.push(FileEntry {
                path: String::from(path),
                original_size,
                mode,
                mtime,
                sha256: digest,
                formula,
            });
        }

        let ext_meta = if cur + 4 <= buf.len() && buf[cur..cur + 4] == PMX1_MAGIC {
            cur += 4;
            if cur >= buf.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let ver = buf[cur];
            cur += 1;
            if ver != 1 {
                return Err(IsaError::CorruptStream("unsupported PMX1 version"));
            }
            let n_ef = checked_count(buf, &mut cur, 2)?;
            let mut efiles = Vec::with_capacity(n_ef.min(131072));
            let mut prev_idx: Option<u32> = None;
            for _ in 0..n_ef {
                let file_idx = read_varint_u32(buf, &mut cur)?;
                if file_idx as usize >= files.len() || prev_idx.is_some_and(|p| file_idx <= p) {
                    return Err(IsaError::CorruptStream("PMX1 file_idx out of bounds or unsorted"));
                }
                prev_idx = Some(file_idx);
                if cur >= buf.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let mask = buf[cur];
                cur += 1;
                if (mask & !0x0F) != 0 {
                    return Err(IsaError::CorruptStream("PMX1 unknown file metadata bit"));
                }
                let mtime_ns = if (mask & 1) != 0 {
                    let sec = prism_isa::zig_zag_decode(read_varint(buf, &mut cur)?);
                    let nsec = read_varint_u32(buf, &mut cur)?;
                    if nsec >= 1_000_000_000 {
                        return Err(IsaError::CorruptStream("PMX1 mtime_nsec out of range"));
                    }
                    Some((sec, nsec))
                } else {
                    None
                };
                let hardlink_target_idx = if (mask & 2) != 0 {
                    let tgt = read_varint_u32(buf, &mut cur)?;
                    if tgt >= file_idx {
                        return Err(IsaError::CorruptStream("PMX1 hardlink target must precede link"));
                    }
                    Some(tgt)
                } else {
                    None
                };
                let sparse = if (mask & 4) != 0 {
                    let logical_sz = read_varint(buf, &mut cur)?;
                    // Cap single sparse file logical size at 16 GiB against hostile PMX1 bombs.
                    if logical_sz > 16 * 1024 * 1024 * 1024 {
                        return Err(IsaError::CorruptStream("PMX1 sparse logical size exceeds 16 GiB cap"));
                    }
                    let n_ext = checked_count(buf, &mut cur, 2)?;
                    let mut exts = Vec::with_capacity(n_ext.min(65536));
                    let mut prev_end = 0u64;
                    for _ in 0..n_ext {
                        let offset = read_varint(buf, &mut cur)?;
                        let len = read_varint(buf, &mut cur)?;
                        let end = offset
                            .checked_add(len)
                            .ok_or(IsaError::CorruptStream("PMX1 sparse extent overflow"))?;
                        if offset < prev_end || end > logical_sz {
                            return Err(IsaError::CorruptStream("PMX1 invalid sparse extent range"));
                        }
                        prev_end = end;
                        exts.push(SparseExtent { offset, len });
                    }
                    Some((logical_sz, exts))
                } else {
                    None
                };
                let mut xattrs = Vec::new();
                if (mask & 8) != 0 {
                    let n_xa = checked_count(buf, &mut cur, 2)?;
                    xattrs.reserve(n_xa.min(4096));
                    for _ in 0..n_xa {
                        let nlen = read_varint_usize(buf, &mut cur)?;
                        let nend = cur.checked_add(nlen).ok_or(IsaError::UnexpectedEof)?;
                        if nend > buf.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let name = core::str::from_utf8(&buf[cur..nend])
                            .map_err(|_| IsaError::CorruptStream("PMX1 non-UTF8 xattr name"))?;
                        cur = nend;
                        let vlen = read_varint_usize(buf, &mut cur)?;
                        let vend = cur.checked_add(vlen).ok_or(IsaError::UnexpectedEof)?;
                        if vend > buf.len() {
                            return Err(IsaError::UnexpectedEof);
                        }
                        let value = buf[cur..vend].to_vec();
                        cur = vend;
                        xattrs.push(ExtXattr {
                            name: String::from(name),
                            value,
                        });
                    }
                }
                efiles.push(ExtFileMeta {
                    file_idx,
                    mtime_ns,
                    hardlink_target_idx,
                    sparse,
                    xattrs,
                });
            }
            let n_ed = checked_count(buf, &mut cur, 4)?;
            let mut edirs = Vec::with_capacity(n_ed.min(131072));
            for _ in 0..n_ed {
                let plen = read_varint_usize(buf, &mut cur)?;
                let pend = cur.checked_add(plen).ok_or(IsaError::UnexpectedEof)?;
                if pend > buf.len() {
                    return Err(IsaError::UnexpectedEof);
                }
                let path = core::str::from_utf8(&buf[cur..pend])
                    .map_err(|_| IsaError::CorruptStream("PMX1 non-UTF8 dir path"))?;
                cur = pend;
                let mode = read_varint_u32(buf, &mut cur)?;
                let mtime_sec = prism_isa::zig_zag_decode(read_varint(buf, &mut cur)?);
                let mtime_nsec = read_varint_u32(buf, &mut cur)?;
                if mtime_nsec >= 1_000_000_000 {
                    return Err(IsaError::CorruptStream("PMX1 dir mtime_nsec out of range"));
                }
                let n_xa = checked_count(buf, &mut cur, 2)?;
                let mut xattrs = Vec::with_capacity(n_xa.min(4096));
                for _ in 0..n_xa {
                    let nlen = read_varint_usize(buf, &mut cur)?;
                    let nend = cur.checked_add(nlen).ok_or(IsaError::UnexpectedEof)?;
                    if nend > buf.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let name = core::str::from_utf8(&buf[cur..nend])
                        .map_err(|_| IsaError::CorruptStream("PMX1 non-UTF8 dir xattr name"))?;
                    cur = nend;
                    let vlen = read_varint_usize(buf, &mut cur)?;
                    let vend = cur.checked_add(vlen).ok_or(IsaError::UnexpectedEof)?;
                    if vend > buf.len() {
                        return Err(IsaError::UnexpectedEof);
                    }
                    let value = buf[cur..vend].to_vec();
                    cur = vend;
                    xattrs.push(ExtXattr {
                        name: String::from(name),
                        value,
                    });
                }
                edirs.push(ExtDirMeta {
                    path: String::from(path),
                    mode,
                    mtime_sec,
                    mtime_nsec,
                    xattrs,
                });
            }
            Some(ExtMetadataTable {
                files: efiles,
                dirs: edirs,
            })
        } else {
            None
        };

        Ok(Self {
            clusters,
            chunks,
            files,
            ext_meta,
        })
    }
}

pub trait ClusterSource {
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError>;
}

pub fn eval_formula_with<S: ClusterSource>(
    index: &ArchiveIndex,
    formula: &FileFormula,
    source: &mut S,
) -> Result<Vec<u8>, IsaError> {
    let mut pred = Box::new(ReferenceLzPredictor::new(0));
    eval_formula_with_scratch(index, formula, source, &mut pred)
}

pub fn eval_formula_with_scratch<S: ClusterSource>(
    index: &ArchiveIndex,
    formula: &FileFormula,
    source: &mut S,
    pred: &mut ReferenceLzPredictor,
) -> Result<Vec<u8>, IsaError> {
    eval_formula_depth(index, formula, source, pred, 0)
}

fn eval_formula_depth<S: ClusterSource>(
    index: &ArchiveIndex,
    formula: &FileFormula,
    source: &mut S,
    pred: &mut ReferenceLzPredictor,
    depth: usize,
) -> Result<Vec<u8>, IsaError> {
    if depth > MAX_FORMULA_DEPTH {
        return Err(IsaError::CorruptStream("FileFormula nesting depth exceeded"));
    }
    let fetch_chunk = |chunk_id: u32, src: &mut S| -> Result<Vec<u8>, IsaError> {
        let ch = *index
            .chunks
            .get(chunk_id as usize)
            .ok_or(IsaError::CorruptStream("chunk_id out of bounds"))?;
        let cl = src.get_cluster(ch.cluster_id as usize)?;
        let s = ch.offset_in_cluster as usize;
        let e = s
            .checked_add(ch.len as usize)
            .ok_or(IsaError::CorruptStream("chunk slice overflow"))?;
        if e > cl.len() {
            return Err(IsaError::CorruptStream("chunk slice exceeds cluster"));
        }
        Ok(cl[s..e].to_vec())
    };

    let concat_chunks = |ids: &[u32], src: &mut S| -> Result<Vec<u8>, IsaError> {
        let mut total = 0usize;
        for &id in ids {
            let ch = index
                .chunks
                .get(id as usize)
                .ok_or(IsaError::CorruptStream("chunk_id out of bounds"))?;
            total = total
                .checked_add(ch.len as usize)
                .ok_or(IsaError::CorruptStream("concat_chunks size overflow"))?;
        }
        let mut out = Vec::with_capacity(total.min(MAX_PREALLOC_BYTES));
        for &id in ids {
            let ch = *index.chunks.get(id as usize).unwrap();
            let cl = src.get_cluster(ch.cluster_id as usize)?;
            let s = ch.offset_in_cluster as usize;
            let e = s
                .checked_add(ch.len as usize)
                .ok_or(IsaError::CorruptStream("chunk slice overflow"))?;
            if e > cl.len() {
                return Err(IsaError::CorruptStream("chunk slice exceeds cluster"));
            }
            out.extend_from_slice(&cl[s..e]);
        }
        Ok(out)
    };

    match formula {
        FileFormula::DirectChunks(ids) => concat_chunks(ids, source),
        FileFormula::PeeledDeflate {
            canonical_chunks,
            recipe_chunk,
            original_len,
        } => {
            let canonical = concat_chunks(canonical_chunks, source)?;
            let recipe = fetch_chunk(*recipe_chunk, source)?;
            replay_deflate_decode_with_scratch(&canonical, &recipe, *original_len as usize, pred)
        }
        FileFormula::PeeledDeflateNested {
            inner_formula,
            recipe_chunk,
            original_len,
        } => {
            let canonical = eval_formula_depth(index, inner_formula, source, pred, depth + 1)?;
            let recipe = fetch_chunk(*recipe_chunk, source)?;
            replay_deflate_decode_with_scratch(&canonical, &recipe, *original_len as usize, pred)
        }
        FileFormula::PeeledPng {
            bpp,
            stride_bytes,
            ycocg,
            filter_chunk,
            pixel_chunks,
            recipe_chunk,
            original_len,
        } => {
            let mut raw_pixels = concat_chunks(pixel_chunks, source)?;
            if *ycocg {
                raw_pixels = ycocg8_decode(&raw_pixels, *bpp as usize);
            }
            let filters = fetch_chunk(*filter_chunk, source)?;
            let scanlines = png_apply_filters(
                &filters,
                &raw_pixels,
                *bpp as usize,
                *stride_bytes as usize,
            )?;
            let recipe = fetch_chunk(*recipe_chunk, source)?;
            replay_deflate_decode_with_scratch(&scanlines, &recipe, *original_len as usize, pred)
        }
        FileFormula::PeeledZip {
            gap_blob_chunk,
            entries,
            suffix_offset,
            suffix_len,
            original_len,
        } => {
            let gap_buf = fetch_chunk(*gap_blob_chunk, source)?;
            let mut out = Vec::with_capacity((*original_len as usize).min(MAX_PREALLOC_BYTES));
            for e in entries {
                let ps = e.prefix_offset as usize;
                let pe = ps
                    .checked_add(e.prefix_len as usize)
                    .ok_or(IsaError::CorruptStream("ZIP gap slice overflow"))?;
                if pe > gap_buf.len() {
                    return Err(IsaError::CorruptStream("ZIP gap slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ps..pe]);

                let inner_raw = eval_formula_depth(index, &e.inner_formula, source, pred, depth + 1)?;
                if e.is_deflated {
                    let rc_id = e
                        .deflate_recipe_chunk
                        .ok_or(IsaError::CorruptStream("missing ZIP entry deflate recipe"))?;
                    let recipe = fetch_chunk(rc_id, source)?;
                    let comp = replay_deflate_decode_with_scratch(
                        &inner_raw,
                        &recipe,
                        e.expected_compressed_len as usize,
                        pred,
                    )?;
                    out.extend_from_slice(&comp);
                } else {
                    if inner_raw.len() != e.expected_compressed_len as usize {
                        return Err(IsaError::CorruptStream("ZIP stored entry length mismatch"));
                    }
                    out.extend_from_slice(&inner_raw);
                }
            }
            let ss = *suffix_offset as usize;
            let se = ss
                .checked_add(*suffix_len as usize)
                .ok_or(IsaError::CorruptStream("ZIP suffix slice overflow"))?;
            if se > gap_buf.len() {
                return Err(IsaError::CorruptStream("ZIP suffix slice out of bounds"));
            }
            out.extend_from_slice(&gap_buf[ss..se]);
            if out.len() != *original_len as usize {
                return Err(IsaError::CorruptStream("PeeledZip total length mismatch"));
            }
            Ok(out)
        }
        FileFormula::PeeledPdfNested {
            gap_blob_chunk,
            segments,
            suffix_offset,
            suffix_len,
            original_len,
        } => {
            let gap_buf = fetch_chunk(*gap_blob_chunk, source)?;
            let mut out = Vec::with_capacity((*original_len as usize).min(MAX_PREALLOC_BYTES));
            for seg in segments {
                let ps = seg.prefix_offset as usize;
                let pe = ps
                    .checked_add(seg.prefix_len as usize)
                    .ok_or(IsaError::CorruptStream("PDF gap slice overflow"))?;
                if pe > gap_buf.len() {
                    return Err(IsaError::CorruptStream("PDF gap slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ps..pe]);
                let canonical =
                    eval_formula_depth(index, &seg.inner_formula, source, pred, depth + 1)?;
                let recipe = fetch_chunk(seg.recipe_chunk, source)?;
                let comp = replay_deflate_decode_with_scratch(
                    &canonical,
                    &recipe,
                    seg.expected_compressed_len as usize,
                    pred,
                )?;
                out.extend_from_slice(&comp);
            }
            let ss = *suffix_offset as usize;
            let se = ss
                .checked_add(*suffix_len as usize)
                .ok_or(IsaError::CorruptStream("PDF suffix slice overflow"))?;
            if se > gap_buf.len() {
                return Err(IsaError::CorruptStream("PDF suffix slice out of bounds"));
            }
            out.extend_from_slice(&gap_buf[ss..se]);
            if out.len() != *original_len as usize {
                return Err(IsaError::CorruptStream("PeeledPdfNested total length mismatch"));
            }
            Ok(out)
        }
        FileFormula::PeeledPdf {
            gap_blob_chunk,
            segments,
            suffix_offset,
            suffix_len,
            original_len,
        } => {
            let gap_buf = fetch_chunk(*gap_blob_chunk, source)?;
            let mut out = Vec::with_capacity((*original_len as usize).min(MAX_PREALLOC_BYTES));
            for seg in segments {
                let ps = seg.prefix_offset as usize;
                let pe = ps
                    .checked_add(seg.prefix_len as usize)
                    .ok_or(IsaError::CorruptStream("PDF gap slice overflow"))?;
                if pe > gap_buf.len() {
                    return Err(IsaError::CorruptStream("PDF gap slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ps..pe]);

                let canonical = concat_chunks(&seg.canonical_chunks, source)?;
                let recipe = fetch_chunk(seg.recipe_chunk, source)?;
                let comp = replay_deflate_decode_with_scratch(
                    &canonical,
                    &recipe,
                    seg.expected_compressed_len as usize,
                    pred,
                )?;
                out.extend_from_slice(&comp);
            }
            let ss = *suffix_offset as usize;
            let se = ss
                .checked_add(*suffix_len as usize)
                .ok_or(IsaError::CorruptStream("PDF suffix slice overflow"))?;
            if se > gap_buf.len() {
                return Err(IsaError::CorruptStream("PDF suffix slice out of bounds"));
            }
            out.extend_from_slice(&gap_buf[ss..se]);
            if out.len() != *original_len as usize {
                return Err(IsaError::CorruptStream("PeeledPdf total length mismatch"));
            }
            Ok(out)
        }
        FileFormula::PeeledJpeg {
            stream_chunks,
            recipe_chunk,
            original_len,
        } => {
            let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(10);
            for &cid in stream_chunks {
                bufs.push(fetch_chunk(cid, source)?);
            }
            let refs: [&[u8]; 10] = core::array::from_fn(|idx| bufs[idx].as_slice());
            let recipe = fetch_chunk(*recipe_chunk, source)?;
            replay_jpeg_10streams(&refs, &recipe, *original_len as usize)
        }
        FileFormula::PeeledJpegV2 {
            comp_grid_chunks,
            recipe_chunk,
            original_len,
        } => {
            let mut grids: Vec<Vec<u8>> = Vec::with_capacity(comp_grid_chunks.len());
            for cvec in comp_grid_chunks {
                grids.push(concat_chunks(cvec, source)?);
            }
            let refs: Vec<&[u8]> = grids.iter().map(|g| g.as_slice()).collect();
            let recipe = fetch_chunk(*recipe_chunk, source)?;
            replay_jpeg_v2_multiscan(&refs, &recipe, *original_len as usize)
        }
        FileFormula::PeeledTar {
            gap_blob_chunk,
            entries,
            suffix_offset,
            suffix_len,
            original_len,
        } => {
            let gap_buf = fetch_chunk(*gap_blob_chunk, source)?;
            let mut out = Vec::with_capacity((*original_len as usize).min(MAX_PREALLOC_BYTES));
            for e in entries {
                let ps = e.prefix_offset as usize;
                let pe = ps
                    .checked_add(e.prefix_len as usize)
                    .ok_or(IsaError::CorruptStream("TAR gap slice overflow"))?;
                if pe > gap_buf.len() {
                    return Err(IsaError::CorruptStream("TAR gap slice out of bounds"));
                }
                out.extend_from_slice(&gap_buf[ps..pe]);
                let inner_raw = eval_formula_depth(index, &e.inner_formula, source, pred, depth + 1)?;
                if inner_raw.len() != e.expected_len as usize {
                    return Err(IsaError::CorruptStream("TAR inner entry length mismatch"));
                }
                out.extend_from_slice(&inner_raw);
            }
            let ss = *suffix_offset as usize;
            let se = ss
                .checked_add(*suffix_len as usize)
                .ok_or(IsaError::CorruptStream("TAR suffix slice overflow"))?;
            if se > gap_buf.len() {
                return Err(IsaError::CorruptStream("TAR suffix slice out of bounds"));
            }
            out.extend_from_slice(&gap_buf[ss..se]);
            if out.len() != *original_len as usize {
                return Err(IsaError::CorruptStream("PeeledTar total length mismatch"));
            }
            Ok(out)
        }
        FileFormula::Spliced {
            base,
            inserts,
            original_len,
        } => {
            let base_out = eval_formula_depth(index, base, source, pred, depth + 1)?;
            let mut out = Vec::with_capacity((*original_len as usize).min(MAX_PREALLOC_BYTES));
            let mut prev = 0usize;
            for ins in inserts {
                let at = ins.at as usize;
                if at < prev || at > base_out.len() {
                    return Err(IsaError::CorruptStream("Spliced insert offset out of order or bounds"));
                }
                out.extend_from_slice(&base_out[prev..at]);
                prev = at;
                let inner = eval_formula_depth(index, &ins.inner, source, pred, depth + 1)?;
                if inner.len() != ins.expected_len as usize {
                    return Err(IsaError::CorruptStream("Spliced insert length mismatch"));
                }
                if out.len() + inner.len() > *original_len as usize {
                    return Err(IsaError::CorruptStream("Spliced output exceeds original length"));
                }
                out.extend_from_slice(&inner);
            }
            out.extend_from_slice(&base_out[prev..]);
            if out.len() != *original_len as usize {
                return Err(IsaError::CorruptStream("Spliced total length mismatch"));
            }
            Ok(out)
        }
    }
}

pub struct MemoryArchiveReader<'a> {
    archive: &'a [u8],
    pub flags: u32,
    aead_key: Option<[u8; 32]>,
    parity_slice: Option<&'a [u8]>,
    pub index: ArchiveIndex,
}

struct SliceCacheSource<'r, 'a> {
    reader: &'r MemoryArchiveReader<'a>,
    cache: &'r mut [Option<Vec<u8>>],
}

impl<'r, 'a> ClusterSource for SliceCacheSource<'r, 'a> {
    fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError> {
        if cluster_id >= self.cache.len() {
            return Err(IsaError::CorruptStream("cluster_id out of bounds"));
        }
        if self.cache[cluster_id].is_none() {
            self.cache[cluster_id] = Some(self.reader.decode_cluster(cluster_id)?);
        }
        Ok(self.cache[cluster_id].as_ref().unwrap())
    }
}

impl<'a> MemoryArchiveReader<'a> {
    pub fn open(archive: &'a [u8]) -> Result<Self, IsaError> {
        Self::open_with_passphrase(archive, None)
    }

    pub fn open_with_passphrase(archive: &'a [u8], passphrase: Option<&[u8]>) -> Result<Self, IsaError> {
        if archive.len() < 36 {
            return Err(IsaError::UnexpectedEof);
        }
        let header = parse_header_v1(archive)?;
        let flags = header.flags;
        let aead_key = if header.is_encrypted() {
            if archive.len() < header.data_offset + 28 {
                return Err(IsaError::UnexpectedEof);
            }
            let pass = passphrase.ok_or(IsaError::AuthRequired)?;
            header.derive_key(pass)?
        } else {
            None
        };

        let fstart = archive.len() - 28;
        if archive[archive.len() - 4..] != PZM_MAGIC_TAIL {
            return Err(IsaError::InvalidMagic);
        }
        let idx_offset = usize::try_from(u64::from_le_bytes([
            archive[fstart],
            archive[fstart + 1],
            archive[fstart + 2],
            archive[fstart + 3],
            archive[fstart + 4],
            archive[fstart + 5],
            archive[fstart + 6],
            archive[fstart + 7],
        ]))
        .map_err(|_| IsaError::CorruptStream("index offset overflow"))?;
        let idx_comp_len = usize::try_from(u64::from_le_bytes([
            archive[fstart + 8],
            archive[fstart + 9],
            archive[fstart + 10],
            archive[fstart + 11],
            archive[fstart + 12],
            archive[fstart + 13],
            archive[fstart + 14],
            archive[fstart + 15],
        ]))
        .map_err(|_| IsaError::CorruptStream("index length overflow"))?;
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

        if idx_offset.checked_add(idx_comp_len).map_or(true, |e| e > fstart) {
            return Err(IsaError::CorruptStream("index frame out of bounds"));
        }
        let idx_disk_frame = &archive[idx_offset..idx_offset + idx_comp_len];
        if crc32_ieee(idx_disk_frame) != idx_crc {
            return Err(IsaError::ChecksumMismatch);
        }

        let idx_bytes = if let Some(ref key) = aead_key {
            let plain_frame = aead_open_frame(key, 0xFFFF_FFFF, b"PZM1-INDEX", idx_disk_frame)?;
            execute_cluster_frame(&plain_frame)?
        } else {
            execute_cluster_frame(idx_disk_frame)?
        };
        if idx_bytes.len() != idx_raw_len as usize {
            return Err(IsaError::CorruptStream("index decoded length mismatch"));
        }
        let index = ArchiveIndex::decode(&idx_bytes)?;

        // Locate optional striped XOR parity recovery block right before `idx_offset`
        let parity_slice = if (flags & PZM_FLAG_PARITY) != 0 {
            let last_cluster_end = match index.clusters.last() {
                Some(c) => usize::try_from(c.file_offset)
                    .ok()
                    .and_then(|o| o.checked_add(c.compressed_len as usize)),
                None => Some(if aead_key.is_some() { 24 } else { 8 }),
            };
            if let Some(last_end) = last_cluster_end {
                if last_end
                    .checked_add(12)
                    .map_or(false, |e| e <= idx_offset)
                    && archive[last_end..last_end + 8] == PZM_PARITY_MAGIC
                {
                    let plen = u32::from_le_bytes([
                        archive[last_end + 8],
                        archive[last_end + 9],
                        archive[last_end + 10],
                        archive[last_end + 11],
                    ]) as usize;
                    if last_end
                        .checked_add(12)
                        .and_then(|v| v.checked_add(plen))
                        == Some(idx_offset)
                    {
                        Some(&archive[last_end + 12..idx_offset])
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

        Ok(Self {
            archive,
            flags,
            aead_key,
            parity_slice,
            index,
        })
    }

    pub fn inspect_cluster_recipe(&self, cluster_id: usize) -> Result<DagRecipe, IsaError> {
        let cd = self
            .index
            .clusters
            .get(cluster_id)
            .ok_or(IsaError::CorruptStream("cluster_id out of bounds"))?;
        let start = usize::try_from(cd.file_offset)
            .map_err(|_| IsaError::CorruptStream("cluster offset overflow"))?;
        let end = start
            .checked_add(cd.compressed_len as usize)
            .ok_or(IsaError::CorruptStream("cluster range overflow"))?;
        if end > self.archive.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let disk_frame = &self.archive[start..end];
        if let Some(ref key) = self.aead_key {
            let plain_frame = aead_open_frame(key, cluster_id as u32, b"PZM1-CLUSTER", disk_frame)?;
            let mut cur = 0usize;
            DagRecipe::decode(&plain_frame, &mut cur)
        } else {
            let mut cur = 0usize;
            DagRecipe::decode(disk_frame, &mut cur)
        }
    }

    fn try_recover_cluster_via_parity(&self, broken_id: usize) -> Result<Vec<u8>, IsaError> {
        let parity = self.parity_slice.ok_or(IsaError::ChecksumMismatch)?;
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
            if e > self.archive.len() {
                return Err(IsaError::UnexpectedEof);
            }
            let other = &self.archive[s..e];
            if crc32_ieee(other) != cd.crc32 {
                // More than 1 damaged cluster cannot be recovered by single-parity XOR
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

    pub fn decode_cluster(&self, cluster_id: usize) -> Result<Vec<u8>, IsaError> {
        self.decode_cluster_with(cluster_id, execute_cluster_frame)
    }

    pub fn decode_cluster_with<F>(&self, cluster_id: usize, decode_fn: F) -> Result<Vec<u8>, IsaError>
    where
        F: FnOnce(&[u8]) -> Result<Vec<u8>, IsaError>,
    {
        let cd = self
            .index
            .clusters
            .get(cluster_id)
            .ok_or(IsaError::CorruptStream("cluster_id out of bounds"))?;
        let start = usize::try_from(cd.file_offset)
            .map_err(|_| IsaError::CorruptStream("cluster offset overflow"))?;
        let end = start
            .checked_add(cd.compressed_len as usize)
            .ok_or(IsaError::CorruptStream("cluster range overflow"))?;
        if end > self.archive.len() {
            return Err(IsaError::UnexpectedEof);
        }
        let raw_slice = &self.archive[start..end];
        let recovered_buf: Option<Vec<u8>> = if crc32_ieee(raw_slice) != cd.crc32 {
            Some(self.try_recover_cluster_via_parity(cluster_id)?)
        } else {
            None
        };
        let valid_disk_frame = recovered_buf.as_deref().unwrap_or(raw_slice);

        let raw = if let Some(ref key) = self.aead_key {
            let plain_frame =
                aead_open_frame(key, cluster_id as u32, b"PZM1-CLUSTER", valid_disk_frame)?;
            decode_fn(&plain_frame)?
        } else {
            decode_fn(valid_disk_frame)?
        };
        if raw.len() != cd.uncompressed_len as usize {
            return Err(IsaError::CorruptStream("cluster uncompressed length mismatch"));
        }
        Ok(raw)
    }

    pub fn extract_file(&self, file_idx: usize) -> Result<Vec<u8>, IsaError> {
        let entry = self
            .index
            .files
            .get(file_idx)
            .ok_or(IsaError::CorruptStream("file index out of bounds"))?;

        let mut cluster_cache: Vec<Option<Vec<u8>>> = vec![None; self.index.clusters.len()];
        let out = self.eval_formula(&entry.formula, &mut cluster_cache)?;
        if out.len() as u64 != entry.original_size || sha256(&out) != entry.sha256 {
            return Err(IsaError::ChecksumMismatch);
        }
        Ok(out)
    }

    pub fn eval_formula(
        &self,
        formula: &FileFormula,
        cache: &mut [Option<Vec<u8>>],
    ) -> Result<Vec<u8>, IsaError> {
        let mut src = SliceCacheSource {
            reader: self,
            cache,
        };
        eval_formula_with(&self.index, formula, &mut src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummySource(Vec<u8>);
    impl ClusterSource for DummySource {
        fn get_cluster(&mut self, cluster_id: usize) -> Result<&[u8], IsaError> {
            if cluster_id == 0 {
                Ok(&self.0)
            } else {
                Err(IsaError::CorruptStream("bad cluster"))
            }
        }
    }

    #[test]
    fn archive_reader_rejects_forged_lengths_and_deep_nesting() {
        let index = ArchiveIndex {
            clusters: vec![ClusterDescriptor {
                file_offset: 0,
                compressed_len: 0,
                uncompressed_len: 0,
                stream_class: 0,
                crc32: 0,
            }],
            chunks: vec![ChunkDescriptor {
                cluster_id: 0,
                offset_in_cluster: 0,
                len: 0,
            }],
            files: Vec::new(),
            ext_meta: None,
        };
        let mut src = DummySource(Vec::new());
        // Forged u32::MAX original_len must NOT OOM-panic.
        for formula in [
            FileFormula::PeeledZip {
                gap_blob_chunk: 0,
                entries: Vec::new(),
                suffix_offset: 0,
                suffix_len: 0,
                original_len: u32::MAX,
            },
            FileFormula::PeeledPdf {
                gap_blob_chunk: 0,
                segments: Vec::new(),
                suffix_offset: 0,
                suffix_len: 0,
                original_len: u32::MAX,
            },
            FileFormula::PeeledTar {
                gap_blob_chunk: 0,
                entries: Vec::new(),
                suffix_offset: 0,
                suffix_len: 0,
                original_len: u32::MAX,
            },
        ] {
            assert!(eval_formula_with(&index, &formula, &mut src).is_err());
        }

        // Huge element counts rejected immediately in decode.
        let mut bad_idx = Vec::new();
        write_varint(u64::MAX, &mut bad_idx);
        assert!(ArchiveIndex::decode(&bad_idx).is_err());

        let mut bad_formula = vec![0u8]; // DirectChunks
        write_varint(1_000_000, &mut bad_formula);
        let mut cur = 0usize;
        assert!(FileFormula::decode(&bad_formula, &mut cur).is_err());

        // Deeply nested PeeledTar (> MAX_FORMULA_DEPTH) rejected cleanly.
        let mut nested = FileFormula::DirectChunks(vec![0]);
        for _ in 0..=MAX_FORMULA_DEPTH + 2 {
            nested = FileFormula::PeeledTar {
                gap_blob_chunk: 0,
                entries: vec![TarEntryBinding {
                    prefix_offset: 0,
                    prefix_len: 0,
                    inner_formula: Box::new(nested),
                    expected_len: 0,
                }],
                suffix_offset: 0,
                suffix_len: 0,
                original_len: 0,
            };
        }
        let mut enc = Vec::new();
        nested.encode(&mut enc);
        let mut cur = 0usize;
        assert!(FileFormula::decode(&enc, &mut cur).is_err());
        assert!(eval_formula_with(&index, &nested, &mut src).is_err());
    }

    #[test]
    fn spliced_formula_roundtrips_and_rejects_forgeries() {
        let index = ArchiveIndex {
            clusters: vec![ClusterDescriptor {
                file_offset: 0,
                compressed_len: 0,
                uncompressed_len: 0,
                stream_class: 0,
                crc32: 0,
            }],
            chunks: vec![ChunkDescriptor { cluster_id: 0, offset_in_cluster: 0, len: 0 }],
            files: Vec::new(),
            ext_meta: None,
        };
        let mut src = DummySource(Vec::new());
        let empty = || Box::new(FileFormula::DirectChunks(vec![0]));
        let spliced = |at: u32, expected_len: u32, original_len: u32| FileFormula::Spliced {
            base: empty(),
            inserts: vec![SpliceInsert { at, inner: empty(), expected_len }],
            original_len,
        };

        let ok = spliced(0, 0, 0);
        let mut enc = Vec::new();
        ok.encode(&mut enc);
        let mut cur = 0usize;
        assert_eq!(FileFormula::decode(&enc, &mut cur).unwrap(), ok);
        assert_eq!(cur, enc.len());
        assert_eq!(eval_formula_with(&index, &ok, &mut src).unwrap(), Vec::<u8>::new());
        let mut refs = Vec::new();
        ok.referenced_chunks(&mut refs);
        assert_eq!(refs, vec![0, 0]);

        // Offset past the base, wrong inner length, forged total length.
        for bad in [spliced(5, 0, 0), spliced(0, 3, 3), spliced(0, 0, u32::MAX)] {
            assert!(eval_formula_with(&index, &bad, &mut src).is_err());
        }
        // Two inserts at the same offset are allowed (offsets only must not decrease).
        let backwards = FileFormula::Spliced {
            base: empty(),
            inserts: vec![
                SpliceInsert { at: 0, inner: empty(), expected_len: 0 },
                SpliceInsert { at: 0, inner: empty(), expected_len: 0 },
            ],
            original_len: 0,
        };
        assert!(eval_formula_with(&index, &backwards, &mut src).is_ok());

        // Truncated encodings fail cleanly at every cut.
        for cut in 0..enc.len() {
            let mut cur = 0usize;
            assert!(FileFormula::decode(&enc[..cut], &mut cur).is_err());
        }

        // Deep nesting through `base` is rejected like any other formula.
        let mut nested = FileFormula::DirectChunks(vec![0]);
        for _ in 0..=MAX_FORMULA_DEPTH + 2 {
            nested = FileFormula::Spliced { base: Box::new(nested), inserts: Vec::new(), original_len: 0 };
        }
        let mut enc = Vec::new();
        nested.encode(&mut enc);
        let mut cur = 0usize;
        assert!(FileFormula::decode(&enc, &mut cur).is_err());
        assert!(eval_formula_with(&index, &nested, &mut src).is_err());
    }
}
