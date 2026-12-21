//! True partial reads for live serving: `DirectChunks` files are read by decoding
//! only the clusters that overlap the requested byte range, straight from the
//! on-disk archive through the reader's LRU cluster cache (`ClusterSource`).
//! All other formulas need full reconstruction (their output bytes are a function
//! of the whole file), so callers are told explicitly instead of being handed a
//! sliced full extract dressed up as a partial read.

use prism_vm::archive_reader::{ArchiveIndex, ClusterSource, FileFormula};

use crate::StreamArchiveReader;

/// Outcome of a range read against one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileRangeRead {
    /// Bytes were produced by decoding only the overlapping clusters.
    /// Length is `min(len, file_size - start)` (short at EOF, empty when
    /// `start == file_size`).
    Partial(Vec<u8>),
    /// The file's formula cannot be ranged. The caller must reconstruct the
    /// whole file (e.g. `extract_file_by_index`) and slice the range out.
    NeedsFullReconstruction,
}

struct SlicePiece {
    cluster_id: usize,
    cluster_start: usize,
    cluster_end: usize,
    dst_offset: usize,
}

/// Validates `chunk_ids` against `index` and plans the `[start, start+len)`
/// window as cluster slices. Returns `(pieces, total_file_len, out_len)`.
/// The requested end is clamped to EOF; `start > total` is an error, while
/// `start == total` yields an empty plan (zero bytes written).
fn plan_direct_range(
    index: &ArchiveIndex,
    chunk_ids: &[u32],
    expected_total: u64,
    start: u64,
    len: u64,
) -> Result<(Vec<SlicePiece>, u64), String> {
    let mut total: u64 = 0;
    for &cid in chunk_ids {
        let ch = index
            .chunks
            .get(cid as usize)
            .ok_or_else(|| format!("chunk_id {} out of bounds", cid))?;
        total = total
            .checked_add(ch.len as u64)
            .ok_or_else(|| "DirectChunks length overflow".to_string())?;
    }
    if total != expected_total {
        return Err(format!(
            "DirectChunks length {} does not match file size {}",
            total, expected_total
        ));
    }
    if start > total {
        return Err(format!(
            "range start {} beyond EOF ({})",
            start, total
        ));
    }
    let end = start.saturating_add(len).min(total);
    let mut pieces = Vec::new();
    let mut file_off: u64 = 0;
    for &cid in chunk_ids {
        let ch = index.chunks[cid as usize];
        let chunk_end = file_off + ch.len as u64;
        let ov_start = start.max(file_off);
        let ov_end = end.min(chunk_end);
        if ov_start < ov_end {
            pieces.push(SlicePiece {
                cluster_id: ch.cluster_id as usize,
                cluster_start: ch.offset_in_cluster as usize
                    + (ov_start - file_off) as usize,
                cluster_end: ch.offset_in_cluster as usize
                    + (ov_end - file_off) as usize,
                dst_offset: (ov_start - start) as usize,
            });
        }
        file_off = chunk_end;
    }
    Ok((pieces, (end - start)))
}

impl StreamArchiveReader {
    /// Reads `[start, start+len)` of file `file_idx`, decoding only the
    /// clusters overlapped by that window for `DirectChunks` files. Other
    /// formulas return [`FileRangeRead::NeedsFullReconstruction`] without
    /// decoding anything.
    ///
    /// Read semantics are `pread`-like: the end is clamped at EOF,
    /// `start == file_size` yields an empty partial, and `start > file_size`
    /// is an error. Integrity: each fetched cluster is CRC32/AEAD-verified
    /// by the cluster source (the v1 wire format has no per-chunk CRC, so a
    /// partial slice is exactly as trustworthy as the clusters it came
    /// from). When the clamped range covers the whole file, the result is
    /// additionally verified against the per-file SHA-256.
    pub fn read_file_range(
        &mut self,
        file_idx: usize,
        start: u64,
        len: u64,
    ) -> Result<FileRangeRead, String> {
        let (expected_total, expected_sha256, formula) = {
            let entry = self
                .index
                .files
                .get(file_idx)
                .ok_or_else(|| "file index out of bounds".to_string())?;
            (entry.original_size, entry.sha256, entry.formula.clone())
        };
        let chunk_ids = match &formula {
            FileFormula::DirectChunks(ids) => ids.clone(),
            _ => return Ok(FileRangeRead::NeedsFullReconstruction),
        };
        let (pieces, out_len) = plan_direct_range(
            &self.index,
            &chunk_ids,
            expected_total,
            start,
            len,
        )?;
        let mut out = vec![0u8; out_len as usize];
        for piece in &pieces {
            let cluster = self
                .get_cluster(piece.cluster_id)
                .map_err(|e| e.to_string())?;
            let fetched = cluster
                .get(piece.cluster_start..piece.cluster_end)
                .ok_or_else(|| {
                    format!(
                        "chunk slice {}..{} exceeds cluster {} ({} B)",
                        piece.cluster_start,
                        piece.cluster_end,
                        piece.cluster_id,
                        cluster.len()
                    )
                })?;
            out[piece.dst_offset..piece.dst_offset + fetched.len()]
                .copy_from_slice(fetched);
        }
        if start == 0 && out_len == expected_total && prism_isa::sha256(&out) != expected_sha256 {
            return Err("SHA-256 verification failed on whole-file range".to_string());
        }
        Ok(FileRangeRead::Partial(out))
    }

    /// Reads `[start, start+len)` of file `file_idx`, decoding only the
    /// clusters overlapped by that window for `DirectChunks` files. Other
    /// formulas return [`FileRangeRead::NeedsFullReconstruction`] without
    /// decoding anything when `strict == false`, or return `Err` refusing
    /// full reconstruction when `strict == true`.
    pub fn read_file_range_with_options(
        &mut self,
        file_idx: usize,
        start: u64,
        len: u64,
        strict: bool,
    ) -> Result<FileRangeRead, String> {
        let (path, formula_label, is_direct) = {
            let entry = self
                .index
                .files
                .get(file_idx)
                .ok_or_else(|| "file index out of bounds".to_string())?;
            (
                entry.path.clone(),
                entry.formula.label(),
                matches!(entry.formula, FileFormula::DirectChunks(_)),
            )
        };
        if strict && !is_direct {
            return Err(format!(
                "strict range refused: entry '{}' (formula {}) requires full reconstruction, not DirectChunks",
                path, formula_label
            ));
        }
        self.read_file_range(file_idx, start, len)
    }

    /// Strict partial range read: refuses non-`DirectChunks` entries with an
    /// explicit error instead of returning [`FileRangeRead::NeedsFullReconstruction`].
    pub fn read_file_range_strict(
        &mut self,
        file_idx: usize,
        start: u64,
        len: u64,
    ) -> Result<Vec<u8>, String> {
        match self.read_file_range_with_options(file_idx, start, len, true)? {
            FileRangeRead::Partial(bytes) => Ok(bytes),
            FileRangeRead::NeedsFullReconstruction => Err(
                "strict range refused: entry requires full reconstruction".to_string(),
            ),
        }
    }

    /// Whether file `file_idx` can be served by true partial reads.
    pub fn file_is_direct_chunks(&self, file_idx: usize) -> bool {
        match self.index.files.get(file_idx) {
            Some(entry) => matches!(entry.formula, FileFormula::DirectChunks(_)),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_vm::archive_reader::{
        ArchiveIndex, ChunkDescriptor, ClusterDescriptor, FileEntry,
    };

    fn fixture_index() -> ArchiveIndex {
        // File "a.bin" (10 B) = chunk0 (cluster0[2..6], 4 B) + chunk1 (cluster1[0..6], 6 B)
        // File "b.bin" (3 B)  = chunk2 (cluster0[6..9], 3 B)
        ArchiveIndex {
            clusters: vec![
                ClusterDescriptor {
                    file_offset: 0,
                    compressed_len: 0,
                    uncompressed_len: 10,
                    stream_class: 0,
                    crc32: 0,
                },
                ClusterDescriptor {
                    file_offset: 0,
                    compressed_len: 0,
                    uncompressed_len: 6,
                    stream_class: 0,
                    crc32: 0,
                },
            ],
            chunks: vec![
                ChunkDescriptor {
                    cluster_id: 0,
                    offset_in_cluster: 2,
                    len: 4,
                },
                ChunkDescriptor {
                    cluster_id: 1,
                    offset_in_cluster: 0,
                    len: 6,
                },
                ChunkDescriptor {
                    cluster_id: 0,
                    offset_in_cluster: 6,
                    len: 3,
                },
            ],
            files: vec![
                FileEntry {
                    path: "a.bin".into(),
                    original_size: 10,
                    mode: 0,
                    mtime: 0,
                    sha256: [0; 32],
                    formula: FileFormula::DirectChunks(vec![0, 1]),
                },
                FileEntry {
                    path: "b.bin".into(),
                    original_size: 3,
                    mode: 0,
                    mtime: 0,
                    sha256: [0; 32],
                    formula: FileFormula::DirectChunks(vec![2]),
                },
            ],
            ext_meta: None,
        }
    }

    #[test]
    fn plan_spans_chunk_and_cluster_boundaries() {
        let idx = fixture_index();
        let (pieces, out_len) = plan_direct_range(&idx, &[0, 1], 10, 3, 5).unwrap();
        assert_eq!(out_len, 5);
        assert_eq!(pieces.len(), 2);
        assert_eq!(
            (pieces[0].cluster_id, pieces[0].cluster_start, pieces[0].cluster_end, pieces[0].dst_offset),
            (0, 5, 6, 0)
        );
        assert_eq!(
            (pieces[1].cluster_id, pieces[1].cluster_start, pieces[1].cluster_end, pieces[1].dst_offset),
            (1, 0, 4, 1)
        );
    }

    #[test]
    fn plan_clamps_at_eof_and_allows_empty_at_eof() {
        let idx = fixture_index();
        let (pieces, out_len) = plan_direct_range(&idx, &[0, 1], 10, 8, 100).unwrap();
        assert_eq!(out_len, 2);
        assert_eq!(pieces.len(), 1);
        let (pieces, out_len) = plan_direct_range(&idx, &[0, 1], 10, 10, 5).unwrap();
        assert_eq!(out_len, 0);
        assert!(pieces.is_empty());
    }

    #[test]
    fn plan_rejects_start_beyond_eof_and_bad_sizes() {
        let idx = fixture_index();
        assert!(plan_direct_range(&idx, &[0, 1], 10, 11, 1).is_err());
        assert!(plan_direct_range(&idx, &[0, 1], 9, 0, 1).is_err());
        assert!(plan_direct_range(&idx, &[99], 4, 0, 1).is_err());
    }

    #[test]
    fn plan_skips_disjoint_chunks_and_keeps_file_order() {
        let idx = fixture_index();
        // Second file starts inside cluster0; range covering all of it touches one piece.
        let (pieces, out_len) = plan_direct_range(&idx, &[2], 3, 0, 3).unwrap();
        assert_eq!(out_len, 3);
        assert_eq!(pieces[0].cluster_id, 0);
        assert_eq!(pieces[0].cluster_start, 6);
    }
}
