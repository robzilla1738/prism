#![forbid(unsafe_code)]

//! Warm resident [`VaultSession`] for sub-2ms incremental snapshots
//! (daemon / FSEvents / `PrismDrive` / editor-hook integration).
//!
//! Caches the validated parent manifest, `ChunkIndex`, `StatCache`, and lazy
//! `SimilarityIndex` in memory across consecutive snapshots so a 1-file edit
//! with known changed path(s) avoids walking the directory tree, decompressing
//! `chunks.idx`, or re-reading ancestor `PVM3` manifests.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use prism_isa::{hex_sha256, sha256};

use crate::cdc;
use crate::crypto;
use crate::index::{save_index, ChunkIndex, ChunkLoc};
use crate::manifest::{
    compute_pack_id_v7, compute_snapshot_id, safe_rel_path, ChunkRef, FileRepr, ManifestV2Entry,
};
use crate::metadata_v3::{self, MetadataFormat};
use crate::stat_cache::{self, FileStatKey, StatCache, StatCacheEntry};
use crate::v7_pack::{self, PackCodec};
use crate::{PendingPackQueue, Result, SnapshotCreateStats, SnapshotId, Vault};

/// Resident in-process handle accelerating consecutive incremental snapshots.
///
/// Assumes exclusive writer ownership over the vault directory while open.
pub struct VaultSession<'a> {
    vault: &'a Vault,
    parent_id: Option<SnapshotId>,
    parent_entries: Option<Vec<ManifestV2Entry>>,
    parent_depth: u16,
    parent_by_path: HashMap<String, usize>,
    logical_bytes: u64,
    total_chunk_refs: usize,
    peeled_files: usize,
    chunk_refcounts: HashMap<[u8; 32], usize>,
    chunk_index: ChunkIndex,
    stat_cache: StatCache,
    stat_cache_loaded: bool,
    maps_built: bool,
    index_exists: bool,
    dirty_wal: bool,
}

impl<'a> VaultSession<'a> {
    /// Open a warm session anchored at `vault`'s current `HEAD`.
    pub fn open(vault: &'a Vault) -> Result<Self> {
        Self::open_with_opts(vault, true, None, None, true)
    }

    /// Open a warm session with optional preloaded `ChunkIndex` / `HEAD` (avoids
    /// duplicate reads after WAL recovery), lazy stat-cache loading, and lazy
    /// resident index maps (skipping 600+ `String` clones on single-shot CLI `--changed`).
    pub(crate) fn open_with_opts(
        vault: &'a Vault,
        load_stat_cache: bool,
        preloaded_index: Option<ChunkIndex>,
        preloaded_head: Option<Option<SnapshotId>>,
        resident: bool,
    ) -> Result<Self> {
        let parent_id = match preloaded_head {
            Some(h) => h,
            None => vault.head()?,
        };
        let (parent_entries, parent_depth) = match &parent_id {
            Some(id) => {
                let (pm, _, depth) = vault.load_manifest_any_depth(id, 0)?;
                match pm {
                    crate::manifest::ParsedManifest::V2(m) => (Some(m.entries), depth),
                    crate::manifest::ParsedManifest::V1(_) => (None, 0),
                }
            }
            None => (None, 0),
        };
        let mut parent_by_path = HashMap::new();
        let mut logical_bytes = 0u64;
        let mut total_chunk_refs = 0usize;
        let mut peeled_files = 0usize;
        let mut chunk_refcounts: HashMap<[u8; 32], usize> = HashMap::new();
        if let Some(entries) = &parent_entries {
            if resident {
                parent_by_path.reserve(entries.len());
                chunk_refcounts.reserve(entries.len());
            }
            for (i, e) in entries.iter().enumerate() {
                if resident {
                    parent_by_path.insert(e.path.clone(), i);
                }
                logical_bytes = logical_bytes.saturating_add(e.size);
                if let FileRepr::Peeled { recipe } = &e.repr {
                    peeled_files += 1;
                    if resident {
                        *chunk_refcounts.entry(recipe.sha256).or_insert(0) += 1;
                    }
                    total_chunk_refs += 1;
                }
                for c in &e.chunks {
                    if resident {
                        *chunk_refcounts.entry(c.sha256).or_insert(0) += 1;
                    }
                    total_chunk_refs += 1;
                }
            }
        }
        let (chunk_index, index_exists) = match preloaded_index {
            Some(idx) => (idx, true),
            None => (
                vault.load_or_init_index()?,
                crate::index::index_path(vault.root()).exists(),
            ),
        };
        let stat_cache_loaded = load_stat_cache && vault.config().use_stat_cache;
        let stat_cache = if stat_cache_loaded {
            stat_cache::load_or_empty(vault.root())
        } else {
            StatCache::default()
        };
        Ok(Self {
            vault,
            parent_id,
            parent_entries,
            parent_depth,
            parent_by_path,
            logical_bytes,
            total_chunk_refs,
            peeled_files,
            chunk_refcounts,
            chunk_index,
            stat_cache,
            stat_cache_loaded,
            maps_built: resident,
            index_exists,
            dirty_wal: false,
        })
    }

    fn find_parent_idx(&self, rel: &str) -> Option<usize> {
        if self.maps_built {
            self.parent_by_path.get(rel).copied()
        } else {
            self.parent_entries
                .as_ref()
                .and_then(|es| es.binary_search_by(|e| e.path.as_str().cmp(rel)).ok())
        }
    }

    fn ensure_maps(&mut self) {
        if self.maps_built {
            return;
        }
        if let Some(entries) = &self.parent_entries {
            self.parent_by_path.reserve(entries.len());
            self.chunk_refcounts.reserve(entries.len());
            for (i, e) in entries.iter().enumerate() {
                self.parent_by_path.insert(e.path.clone(), i);
                if let FileRepr::Peeled { recipe } = &e.repr {
                    *self.chunk_refcounts.entry(recipe.sha256).or_insert(0) += 1;
                }
                for c in &e.chunks {
                    *self.chunk_refcounts.entry(c.sha256).or_insert(0) += 1;
                }
            }
        }
        self.maps_built = true;
    }

    pub fn head(&self) -> Option<&SnapshotId> {
        self.parent_id.as_ref()
    }

    /// Flush buffered [`crate::DurabilityMode::DeferredFlush`] commits with a
    /// single hardware `F_FULLFSYNC` barrier on `commit.wal` (and checkpoint if
    /// over the compaction threshold). No-op if nothing is pending.
    pub fn flush(&mut self) -> Result<()> {
        if self.dirty_wal {
            metadata_v3::sync_commit_wal(self.vault.root())?;
            self.dirty_wal = false;
        }
        Ok(())
    }

    /// Incrementally snapshot known changed relative paths without walking the
    /// full directory tree. Falls back cleanly to a full snapshot scan if the
    /// vault has no v2/v3 parent, the chunk index does not exist yet, or any
    /// changed path is a directory, symlink, or special file.
    pub fn snapshot_changed(
        &mut self,
        src_dir: &Path,
        changed_rel_paths: &[String],
        label: &str,
    ) -> Result<(SnapshotId, SnapshotCreateStats)> {
        let cfg = self.vault.config();
        let meta_fmt = cfg.metadata_format.unwrap_or(match cfg.pack_codec {
            PackCodec::LegacyPzm => MetadataFormat::LegacyTextV2,
            PackCodec::V7Auto | PackCodec::V7Ultra => MetadataFormat::BinaryDeltaV3,
        });
        let can_fast_path = self.parent_id.is_some()
            && self.parent_entries.is_some()
            && self.parent_depth < metadata_v3::MAX_MANIFEST_DELTA_DEPTH
            && self.index_exists
            && meta_fmt == MetadataFormat::BinaryDeltaV3
            && matches!(cfg.pack_codec, PackCodec::V7Auto | PackCodec::V7Ultra);

        if !can_fast_path {
            let res = self.vault.create_snapshot_with_stats(src_dir, label)?;
            *self = Self::open(self.vault)?;
            return Ok(res);
        }
        if changed_rel_paths.len() > 8 {
            self.ensure_maps();
        }

        // Deduplicate & validate listed relative paths.
        let mut unique_changed: Vec<String> = Vec::with_capacity(changed_rel_paths.len());
        let mut seen = HashSet::with_capacity(changed_rel_paths.len());
        for raw in changed_rel_paths {
            let rel = raw.replace('\\', "/");
            if safe_rel_path(&rel).is_err() {
                let res = self.vault.create_snapshot_with_stats(src_dir, label)?;
                *self = Self::open(self.vault)?;
                return Ok(res);
            }
            if seen.insert(rel.clone()) {
                unique_changed.push(rel);
            }
        }
        unique_changed.sort();

        // Check every listed path on disk; bail cleanly to full scan for dirs/symlinks.
        let mut updates: Vec<(String, Option<(ManifestV2Entry, StatCacheEntry)>)> =
            Vec::with_capacity(unique_changed.len());
        let mut pending = PendingPackQueue::new();
        let mut files_hashed = 0usize;
        let mut stat_cache_hits = 0usize;
        let mut files_reused_whole = 0usize;
        let mut empty_files = 0usize;

        for rel in &unique_changed {
            let abs = src_dir.join(rel);
            let meta = match fs::symlink_metadata(&abs) {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    updates.push((rel.clone(), None));
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let ft = meta.file_type();
            if !ft.is_file() {
                // Directory/symlink/special change -> full reconciled snapshot.
                let res = self.vault.create_snapshot_with_stats(src_dir, label)?;
                *self = Self::open(self.vault)?;
                return Ok(res);
            }
            let stat = FileStatKey::from_metadata(&meta);
            if self.stat_cache_loaded {
                if let (Some(ce), Some(pidx)) =
                    (self.stat_cache.get(rel), self.find_parent_idx(rel))
                {
                    let pe = &self.parent_entries.as_ref().unwrap()[pidx];
                    if ce.stat == stat && pe.size == stat.size && pe.sha256 == hex_sha256(&ce.file_sha256)
                    {
                        stat_cache_hits += 1;
                        files_reused_whole += 1;
                        updates.push((rel.clone(), Some((pe.clone(), ce.clone()))));
                        continue;
                    }
                }
            }

            // Read & hash single modified/added file.
            let mut f = File::open(&abs)?;
            let mut bytes = Vec::with_capacity(stat.size as usize);
            f.read_to_end(&mut bytes)?;
            let file_sha = sha256(&bytes);
            let file_hex = hex_sha256(&file_sha);
            files_hashed += 1;

            if bytes.is_empty() {
                empty_files += 1;
                let entry = ManifestV2Entry {
                    path: rel.clone(),
                    sha256: file_hex,
                    mode: stat.mode,
                    size: 0,
                    mtime: stat.mtime_secs_u64(),
                    repr: FileRepr::Raw,
                    pack_id: String::new(),
                    pack_path: rel.clone(),
                    chunks: Vec::new(),
                };
                let sc = StatCacheEntry {
                    stat,
                    file_sha256: file_sha,
                    chunks: Vec::new(),
                };
                updates.push((rel.clone(), Some((entry, sc))));
                continue;
            }

            let ranges = cdc::fastcdc_ranges(&bytes, cfg.cdc);
            let single = ranges.len() == 1;
            let mut chunk_refs = Vec::with_capacity(ranges.len());
            let mut first_loc: Option<(Option<String>, String)> = None;
            for (s, e) in ranges {
                let slice = &bytes[s..e];
                let d = sha256(slice);
                let pref = if single { Some(rel.as_str()) } else { None };
                let (pid_opt, ppath) = if self.chunk_index.contains_key(&d) || pending.contains(&d)
                {
                    let (_, pid, p) =
                        pending.intern(d, Vec::new(), pref, stat.mtime_secs_u64(), &self.chunk_index);
                    (pid, p)
                } else {
                    let (_, pid, p) = pending.intern(
                        d,
                        slice.to_vec(),
                        pref,
                        stat.mtime_secs_u64(),
                        &self.chunk_index,
                    );
                    (pid, p)
                };
                if first_loc.is_none() {
                    first_loc = Some((pid_opt, ppath));
                }
                chunk_refs.push(ChunkRef {
                    sha256: d,
                    len: slice.len() as u64,
                });
            }
            let (rep_pid, rep_ppath) = first_loc.unwrap_or((None, rel.clone()));
            let entry = ManifestV2Entry {
                path: rel.clone(),
                sha256: file_hex,
                mode: stat.mode,
                size: bytes.len() as u64,
                mtime: stat.mtime_secs_u64(),
                repr: FileRepr::Raw,
                pack_id: rep_pid.unwrap_or_default(),
                pack_path: rep_ppath,
                chunks: chunk_refs,
            };
            let sc = StatCacheEntry {
                stat,
                file_sha256: file_sha,
                chunks: Vec::new(),
            };
            updates.push((rel.clone(), Some((entry, sc))));
        }

        let parent_id = self.parent_id.clone().unwrap();
        let prev_entries = self.parent_entries.as_ref().unwrap();
        let (level, _) = cfg.pack_codec.v7_level_and_flags().unwrap_or((3, 0));
        let pack_id = compute_pack_id_v7(&Some(parent_id.clone()), &pending.keys, level);
        let packed_chunks = pending.inputs.len();
        let raw_pack_bytes = v7_pack::encode_pack(&pending.inputs, cfg.pack_codec)?;
        let pack_bytes_vec = match &cfg.encryption_key {
            Some(k) => crypto::seal(k, &crypto::pack_aad(&pack_id), &raw_pack_bytes)?,
            None => raw_pack_bytes,
        };
        if pack_bytes_vec.len() > metadata_v3::COMMIT_WAL_MAX_RECORD_BYTES {
            let res = self.vault.create_snapshot_with_stats(src_dir, label)?;
            *self = Self::open(self.vault)?;
            return Ok(res);
        }

        // Compute O(changed) manifest delta & metadata counter adjustments.
        let mut removed_paths = Vec::new();
        let mut upserted_entries = Vec::new();
        let mut stat_upserts = Vec::new();
        let mut stat_removed = Vec::new();
        let mut replaced_existing = 0usize;

        for (rel, opt) in &updates {
            let old_ent = self.find_parent_idx(rel).map(|idx| &prev_entries[idx]);
            match (old_ent, opt) {
                (Some(_), None) => {
                    removed_paths.push(rel.clone());
                    stat_removed.push(rel.clone());
                }
                (None, None) => {}
                (Some(old), Some((new_e, new_sc))) => {
                    let mut finalized = new_e.clone();
                    if finalized.pack_id.is_empty() {
                        finalized.pack_id = pack_id.clone();
                    }
                    if *old != finalized {
                        upserted_entries.push(finalized);
                        replaced_existing += 1;
                    }
                    stat_upserts.push((rel.clone(), new_sc.clone()));
                }
                (None, Some((new_e, new_sc))) => {
                    let mut finalized = new_e.clone();
                    if finalized.pack_id.is_empty() {
                        finalized.pack_id = pack_id.clone();
                    }
                    upserted_entries.push(finalized);
                    stat_upserts.push((rel.clone(), new_sc.clone()));
                }
            }
        }
        removed_paths.sort();
        upserted_entries.sort_by(|a, b| a.path.cmp(&b.path));

        let unchanged_count = prev_entries
            .len()
            .saturating_sub(removed_paths.len())
            .saturating_sub(replaced_existing);
        stat_cache_hits += unchanged_count;
        files_reused_whole += unchanged_count;

        // Compute next counters in O(changed) without cloning the full entry table.
        let mut next_logical = self.logical_bytes;
        let mut next_total_refs = self.total_chunk_refs;
        let mut next_peeled = self.peeled_files;
        let mut next_file_count = prev_entries.len();
        let mut ref_deltas: HashMap<[u8; 32], isize> = HashMap::new();
        let mut dec_entry = |e: &ManifestV2Entry| {
            next_logical = next_logical.saturating_sub(e.size);
            next_file_count = next_file_count.saturating_sub(1);
            if let FileRepr::Peeled { recipe } = &e.repr {
                next_peeled = next_peeled.saturating_sub(1);
                *ref_deltas.entry(recipe.sha256).or_insert(0) -= 1;
                next_total_refs = next_total_refs.saturating_sub(1);
            }
            for c in &e.chunks {
                *ref_deltas.entry(c.sha256).or_insert(0) -= 1;
                next_total_refs = next_total_refs.saturating_sub(1);
            }
        };
        for rpath in &removed_paths {
            if let Some(idx) = self.find_parent_idx(rpath) {
                dec_entry(&prev_entries[idx]);
            }
        }
        for ne in &upserted_entries {
            if let Some(idx) = self.find_parent_idx(&ne.path) {
                dec_entry(&prev_entries[idx]);
            }
        }
        for ne in &upserted_entries {
            next_logical = next_logical.saturating_add(ne.size);
            next_file_count += 1;
            if let FileRepr::Peeled { recipe } = &ne.repr {
                next_peeled += 1;
                *ref_deltas.entry(recipe.sha256).or_insert(0) += 1;
                next_total_refs += 1;
            }
            for c in &ne.chunks {
                *ref_deltas.entry(c.sha256).or_insert(0) += 1;
                next_total_refs += 1;
            }
        }
        let unique_chunks = if self.maps_built {
            let mut unique_delta: isize = 0;
            for (h, d) in &ref_deltas {
                let old_c = self.chunk_refcounts.get(h).copied().unwrap_or(0) as isize;
                let new_c = old_c + *d;
                if old_c == 0 && new_c > 0 {
                    unique_delta += 1;
                } else if old_c > 0 && new_c <= 0 {
                    unique_delta -= 1;
                }
            }
            (self.chunk_refcounts.len() as isize + unique_delta).max(0) as usize
        } else {
            let mut seen_all: HashSet<[u8; 32]> = HashSet::with_capacity(prev_entries.len());
            let mut removed_set: HashSet<&str> =
                removed_paths.iter().map(|s| s.as_str()).collect();
            for ne in &upserted_entries {
                removed_set.insert(ne.path.as_str());
                if let FileRepr::Peeled { recipe } = &ne.repr {
                    seen_all.insert(recipe.sha256);
                }
                for c in &ne.chunks {
                    seen_all.insert(c.sha256);
                }
            }
            for e in prev_entries {
                if removed_set.contains(e.path.as_str()) {
                    continue;
                }
                if let FileRepr::Peeled { recipe } = &e.repr {
                    seen_all.insert(recipe.sha256);
                }
                for c in &e.chunks {
                    seen_all.insert(c.sha256);
                }
            }
            seen_all.len()
        };
        let reused_chunks = next_total_refs.saturating_sub(packed_chunks);
        let actual_raw = next_file_count.saturating_sub(next_peeled);

        let pvm = metadata_v3::Pvm3Manifest {
            kind: metadata_v3::MANIFEST_KIND_DELTA,
            chain_depth: self.parent_depth + 1,
            parent: Some(parent_id.clone()),
            label: label.to_string(),
            pack_id: pack_id.clone(),
            cdc_config: cfg.cdc,
            peeling_enabled: cfg.enable_peeling,
            packed_chunks,
            unique_chunks,
            reused_chunks,
            peeled_files: next_peeled,
            raw_files: actual_raw,
            removed_paths: removed_paths.clone(),
            entries: upserted_entries.clone(),
        };
        let plain_manifest = metadata_v3::encode_pvm3(&pvm)?;
        let snapshot_id = compute_snapshot_id(&Some(parent_id.clone()), &plain_manifest);
        let stored_manifest = match &cfg.encryption_key {
            Some(k) => crypto::seal(k, &crypto::manifest_aad(snapshot_id.as_str()), &plain_manifest)?,
            None => plain_manifest,
        };

        let mut new_index_entries = Vec::with_capacity(pending.keys.len());
        for (entry_path, entry_digest) in &pending.keys {
            let digest = pending.delta_targets.get(entry_path).unwrap_or(entry_digest);
            let raw_len = pending.by_hash.get(digest).map(|(_, l)| *l).unwrap_or(0);
            let loc = ChunkLoc {
                pack_id: pack_id.clone(),
                pack_path: entry_path.clone(),
                raw_len,
            };
            new_index_entries.push((*digest, loc));
        }

        // Single atomic WAL commit barrier (FullFsync or SyncData per config!).
        let rec = metadata_v3::CommitRecord {
            snapshot_id: snapshot_id.clone(),
            parent_id: Some(parent_id.clone()),
            pack_id: pack_id.clone(),
            pack_bytes: pack_bytes_vec,
            manifest_bytes: stored_manifest.clone(),
            index_entries: new_index_entries,
        };
        let wal_total = metadata_v3::append_commit_wal_mode(
            self.vault.root(),
            &rec,
            cfg.durability,
        )?;
        if cfg.durability == crypto::DurabilityMode::DeferredFlush {
            self.dirty_wal = true;
        }
        // Only mutate resident ChunkIndex and parent state after WAL commit succeeds.
        for (digest, loc) in &rec.index_entries {
            self.chunk_index.insert_if_absent(*digest, loc.clone());
        }
        let pack_dest = self.vault.root().join("packs").join(format!("{pack_id}.pzm"));
        metadata_v3::write_fast_atomic(&pack_dest, &rec.pack_bytes, &pack_id[..8])?;
        let man_dest = self
            .vault
            .root()
            .join("manifests")
            .join(format!("{}.manifest", snapshot_id.as_str()));
        metadata_v3::write_fast_atomic(&man_dest, &rec.manifest_bytes, &snapshot_id.0[..8])?;
        let cwal_len = metadata_v3::append_chunks_wal(self.vault.root(), &rec.index_entries, false)?;
        if cwal_len >= metadata_v3::CHUNKS_WAL_COMPACT_BYTES
            || rec.index_entries.len() >= metadata_v3::CHUNKS_WAL_COMPACT_ENTRIES
        {
            let _ = save_index(self.vault.root(), &self.chunk_index);
        }
        metadata_v3::write_fast_atomic(
            &self.vault.root().join("HEAD"),
            format!("{}\n", snapshot_id.as_str()).as_bytes(),
            "head",
        )?;
        if cfg.durability != crypto::DurabilityMode::DeferredFlush
            && wal_total >= metadata_v3::COMMIT_WAL_COMPACT_BYTES
        {
            let _ = metadata_v3::checkpoint_commit_wal(self.vault.root());
        }
        if cfg.use_stat_cache && (!stat_upserts.is_empty() || !stat_removed.is_empty()) {
            let _ = metadata_v3::append_stat_wal(self.vault.root(), &stat_upserts, &stat_removed, false);
            if self.stat_cache_loaded {
                for p in &stat_removed {
                    self.stat_cache.remove(p);
                }
                for (p, e) in stat_upserts {
                    self.stat_cache.insert(p, e);
                }
            }
        }

        // Apply O(changed) updates directly to resident parent table & refcounts.
        if self.maps_built {
            let entries_mut = self.parent_entries.as_mut().unwrap();
            for rpath in &removed_paths {
                if let Some(idx) = self.parent_by_path.remove(rpath) {
                    let last_idx = entries_mut.len() - 1;
                    entries_mut.swap_remove(idx);
                    if idx < last_idx {
                        let moved_path = entries_mut[idx].path.clone();
                        self.parent_by_path.insert(moved_path, idx);
                    }
                }
            }
            for ne in upserted_entries {
                if let Some(&idx) = self.parent_by_path.get(&ne.path) {
                    entries_mut[idx] = ne;
                } else {
                    let idx = entries_mut.len();
                    self.parent_by_path.insert(ne.path.clone(), idx);
                    entries_mut.push(ne);
                }
            }
            for (h, d) in ref_deltas {
                let new_c = self.chunk_refcounts.get(&h).copied().unwrap_or(0) as isize + d;
                if new_c <= 0 {
                    self.chunk_refcounts.remove(&h);
                } else {
                    self.chunk_refcounts.insert(h, new_c as usize);
                }
            }
        } else {
            let entries_mut = self.parent_entries.as_mut().unwrap();
            let mut need_sort = false;
            for rpath in &removed_paths {
                if let Ok(idx) = entries_mut.binary_search_by(|e| e.path.as_str().cmp(rpath.as_str())) {
                    entries_mut.remove(idx);
                }
            }
            for ne in upserted_entries {
                if let Some(e) = entries_mut.iter_mut().find(|e| e.path == ne.path) {
                    *e = ne;
                } else {
                    entries_mut.push(ne);
                    need_sort = true;
                }
            }
            if need_sort {
                entries_mut.sort_by(|a, b| a.path.cmp(&b.path));
            }
        }
        self.logical_bytes = next_logical;
        self.total_chunk_refs = next_total_refs;
        self.peeled_files = next_peeled;
        self.parent_id = Some(snapshot_id.clone());
        self.parent_depth += 1;

        let stats = SnapshotCreateStats {
            snapshot_id: snapshot_id.clone(),
            logical_bytes: next_logical,
            pack_bytes: rec.pack_bytes.len() as u64,
            manifest_bytes: stored_manifest.len() as u64,
            new_chunks: packed_chunks,
            unique_chunks,
            reused_chunks,
            peeled_files: next_peeled,
            raw_chunked_files: actual_raw,
            empty_files,
            files_reused_whole,
            delta_chunks: 0,
            stat_cache_hits,
            files_hashed,
        };
        Ok((snapshot_id, stats))
    }
}
