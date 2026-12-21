# Prism Search — Lossless, Natively Searchable Compressed Information Platform

> **Status:** Source preview (`crates/prism-search`, pure Rust, `#![forbid(unsafe_code)]`, **zero external crate dependencies**, depending only on workspace-internal `prism-lzx` and `prism-vault`; crate version `0.1.0`, separate from `.pzm` archive formats). [`MOONSHOT.md`](MOONSHOT.md) referenced below is preserved as a **superseded historical research directive** (its §8 accounting rules remain cited for context).

Prism Search investigates whether a **single compressed representation** can serve as storage format, search index, computational substrate, and deduplication unit — while enforcing **100% exact-match accuracy**, **100% byte-exact recovery (SHA-256)**, and **CRC32C integrity verification on every accessed region**.

---

## 1. Honest Architectural Analysis: Unified Representation vs Compact Sidecars

Per [`MOONSHOT.md`](./MOONSHOT.md) §8, we strictly separate structures that are **genuinely unified** from **compact derived sidecar indexes**:

| Capability | Representation | Unified or Sidecar? | What Is Charged in Storage Accounting |
| --- | --- | --- | --- |
| Full-text `count` / `locate` / `snippet` | **`PSFM\x01`** (BWT + sampled `Occ`/wavelet + sampled `SA`) | **Unified** for compression + search (single BWT stream replaces separate raw/compressed payload & inverted index for that object) | Complete `PSFM\x01` bytes (BWT stream + `C[256]` + `Occ` checkpoints + `SA` samples + CRC32C) |
| Grammar-domain pattern matching | `Re-Pair` DAG (`prism_lzx::v7::grammar`) | **Unified** (queries execute directly over rules + compressed symbol tape without expanding untouched regions) | Complete grammar stream + any rule prefix/suffix metadata |
| Compressed tabular computation | `TableV2` / `Records` / `NumericVec` (`prism_lzx::v7`) | **Unified** (filter, `GROUP BY`, `ORDER BY`, Top-K, dictionary-ID join, Welford stats, `Const`/`RLE`/`TypedArith` `O(1)` shortcuts execute directly on encoded columns) | Complete encoded frame bytes |
| Multi-format lossless documents (DOCX/XLSX/PPTX/PDF/SQLite/mbox/ZIP/HTML/CSV/JSONL/code) | **`PSDC\x01`** | **Hybrid** (original file preserved verbatim inside `PZS\x07` for 100% byte-exact recovery + compact searchable projection/citations) | Complete `PSDC\x01` container (verbatim compressed payload + projection + CRC32C) |
| Multi-revision Prism Vault search | **`PVSI\x01`** + **`PVSL\x01`** WAL (`.prism/search/`) | **Compact deduplicated sidecar** alongside Vault's solid `PV7P\x01` packs (stores zero duplicate payload bytes in `SidecarTrigram` mode; optionally stores deduplicated `PSFM\x01` chunk blobs in `UnifiedFmIndex` mode) | Complete `.prism/search/` directory (`index.pvsi` + `index.wal` + optional `fm_chunks.psfs`) |

**Key trade-off:** Solid Vault packs (`PV7P\x01` / `PV7P\x02`) compress across many chunks/files for maximum archival density (`-19.3%` vs `git gc` `.git/` at `--ultra` in Phase 12B.2 `497a83d`; `-16.5%` in earlier Phase 9B.2 `8928447`). Adding a small `PVSI\x01` sidecar keeps pack density untouched while enabling instant cross-revision search, reading & decompressing **only matching unique chunks** (deduplicated once across all revisions in a query).

---

## 2. Exact On-Disk Format Specifications

### 2.1 `PVSI\x01\0\0\0` — Deduplicated Multi-Revision Vault Search Index

Stored at `<vault_root>/.prism/search/index.pvsi`. All integers are **little-endian**. Strictly derived and rebuildable from Vault `HEAD` without risking primary data.

```text
Header (72 bytes):
  [0..8]   magic               b"PVSI\x01\0\0\0"
  [8]      version             1u8
  [9]      mode                0 = SidecarTrigram, 1 = UnifiedFmIndex
  [10..12] flags               0u16 (reserved; non-zero rejected)
  [12..16] has_head            u32 (0 or 1)
  [16..48] indexed_head        [u8; 32] (zeros iff has_head == 0)
  [48..52] chunk_count         u32
  [52..56] file_ver_count      u32
  [56..60] snapshot_count      u32
  [60..64] seam_count          u32
  [64..68] chunk_posting_cnt   u32
  [68..72] seam_posting_cnt    u32

Body:
  Chunks[chunk_count]:
    sha256: [u8; 32]           # unique FastCDC chunk digest (indexed ONCE)
    pack_id: [u8; 32]          # introducing Vault pack id (for exact pack byte accounting)
    raw_len: u64
    line_count: u32            # exact '\n' count inside chunk
    flags: u8                  # bit0=binary, bit1=has_fm, bit2=unindexed_high_entropy
    rep_ver_id: u32
    rep_chunk_idx: u32
    fm_offset: u64             # reserved PSFM\x01 blob offset in fm_chunks.psfs
    fm_len: u32
    fm_crc32c: u32

  FileVersions[file_ver_count]:   # unchanged files share ONE entry across revisions
    path_len: u16 | path_utf8
    file_sha256: [u8; 32]
    size: u64
    mtime: u64
    is_peeled: u8              # 0 = Raw CDC chunks, 1 = Vault-peeled container
    ref_count: varint | (chunk_id: varint, start_offset: varint, start_line: varint) * ref_count

  Snapshots[snapshot_count]:      # delta-encoded relative to parent_idx
    snapshot_id: [u8; 32]
    has_parent: u8 | parent_idx: u32
    seq: u64
    max_mtime: u64
    label_len: u16 | label_utf8
    removed_ver_ids: delta_varint_u32_list
    added_ver_ids:   delta_varint_u32_list

  Seams[seam_count]:              # unique adjacent chunk pairs (prev, next)
    prev_chunk_id: u32
    next_chunk_id: u32
    gram0: u32                 # folded trigram (L-2, L-1, L) or u32::MAX
    gram1: u32                 # folded trigram (L-1, L, L+1) or u32::MAX
    rep_ver_id: u32
    rep_prev_idx: u32

  ChunkPostings[chunk_posting_cnt]:   # sorted by packed ASCII-folded trigram u32
    gram: u32 | delta_varint_u32_list(chunk_ids)

  SeamPostings[seam_posting_cnt]:     # sorted by packed ASCII-folded trigram u32
    gram: u32 | delta_varint_u32_list(seam_ids)

Footer (36 bytes):
  body_crc32c: u32             # Castagnoli CRC32C over bytes [0..body_len]
  body_sha256: [u8; 32]        # SHA-256 over bytes [0..body_len]
```

### 2.2 `PVSL\x01\0\0\0` / `PVSE\x01\0\0\0` — Append-Only Incremental Search WAL & `PVAE` Encryption

Stored at `<vault_root>/.prism/search/index.wal`. Each committed snapshot appends one record containing **only** newly introduced chunks, file versions, seams, and trigram deltas (`O(changed chunks)`):

```text
Plaintext vault:
  [0..8]           magic       b"PVSL\x01\0\0\0"
  [8..12]          len         u32 LE (<= 32 MiB)
  [12..12+len]     payload     SnapshotRecord + new_chunks + new_file_versions + new_seams + chunk/seam trigrams
  [12+len..16+len] crc32c      u32 LE Castagnoli CRC32C over payload

Encrypted PVAE vault (automatic when vault.config().encryption_key is Some):
  [0..8]           magic       b"PVSE\x01\0\0\0"
  [8..12]          len         u32 LE (<= 32 MiB)
  [12..12+len]     sealed      prism_vault::crypto::seal(key, b"PS-VSL-V1\0" || wal_seq_le, payload)
```

**Domain-separated `PVAE` AEAD encryption (ChaCha20-Poly1305):**
- `index.pvsi`: sealed with AAD `b"PS-VSI-V1\0"`.
- `index.wal`: each `PVSE\x01` record sealed with AAD `b"PS-VSL-V1\0" || wal_seq_le` (prevents record reordering/swapping).
- `fm_chunks.psfs`: each `PSFM\x01` blob sealed with AAD `b"PS-FM-V1\0" || chunk_sha256` (prevents cross-chunk blob substitution).
- Missing key, wrong key, plaintext/encrypted mode mismatch, or tampered ciphertext returns `VaultSearchError::KeyError` / `Integrity` loudly; `open_or_sync` **never** silently wipes or rebuilds on `KeyError`/`Integrity`.

**Resident `VaultSearchSession` (`< 2 ms` warm incremental updates):**
- Keeps the live `VaultSearchIndex` and append-only `wal_file` (plus optional `fm_file`) handles open across consecutive saves.
- `sync_changed_at(&head_id, &[(rel, Option<&[u8]>, mtime)], label)` accepts the exact `SnapshotId` returned by `VaultSession::snapshot_changed` / `Vault::create_snapshot`, avoiding a redundant `HEAD` re-read (on macOS APFS, reading `HEAD` immediately after `snapshot_changed` renames+fsyncs it triggers a `~1.8–3.5 ms` post-rename inode stall vs `~20 µs` steady-state), chunks via `prism_vault::cdc::fastcdc_ranges` (reusing `fsha` for single-chunk files; falls back cleanly to `sync()` on peelable extensions when peeling is enabled), advances `snap_active_cache` with a linear `O(N)` sorted-slice diff merge (no `BTreeSet`), and appends one coalesced CRC32C/PVAE-protected WAL frame (`1` `write_all`) to the resident `wal_file`.
- `sync_changed(&[(rel, Option<&[u8]>, mtime)], label)` stays backward-compatible by reading `vault.head()` and delegating to `sync_changed_at`.
- `flush()` issues a single `sync_all()` (`F_FULLFSYNC` on macOS) across the resident handles.
- *Trust boundary:* `sync_changed_at` / `sync_changed` trust caller-supplied committed `SnapshotId` / post-commit bytes (co-located `VaultSession` / `PrismDrive` model); callers needing independent `HEAD`/pack-to-index cross-verification call `sync()` or `sync_with_changed_bytes()`.

**Crash recovery & transactional consistency:**
- Primary source of truth is always the Vault's `commit.wal`-protected `HEAD`, packs, and manifests.
- On open, `PVSL` replays sequential CRC32C-verified records; any torn/corrupt trailing record is truncated cleanly to the last valid offset.
- Duplicate `snapshot_id` records are skipped idempotently; `open_strict` rejects a tampered `index.pvsi` loudly with `VaultSearchError::CorruptIndex`, while `open_or_sync` rebuilds cleanly from Vault `HEAD`.
- Durability modes: `Buffered` (derived OS page-cache WAL — sub-ms incremental updates, rebuilt safely on crash), `SyncData`, and `FullFsync` (explicit hardware barrier — on macOS bounded by Rust std `~4 ms` `F_FULLFSYNC`, matching [`VAULT.md`](./VAULT.md)).
- `compact()` writes a fresh `index.pvsi` atomically (temp sibling → sync → rename) and truncates `index.wal`.

### 2.3 Cross-CDC-Boundary Exactness Proof

Suppose a `Raw` file is cut by FastCDC between byte `L-1` (end of chunk `C_i`) and byte `L` (start of chunk `C_{i+1}`). Every exact byte match `P` of length `|P| >= 3` starting inside `C_i` (`s <= L-1`) and ending inside `C_{i+1}` (`e >= L+1`) must contain at least one of the two straddling 3-byte substrings:
- `(L-2, L-1, L)` if `s <= L-2`
- `(L-1, L, L+1)` if `s == L-1` (since `|P| >= 3 => e >= L+2`)

Storing just those **2 ASCII-folded straddling trigrams** per unique `(prev_chunk_id, next_chunk_id)` pair guarantees **100% recall** for cross-chunk matches of **any** length `>= 3`. For `|P| >= 4`, seams are further pruned when `prev_chunk` or `next_chunk` lacks trigrams strictly outside the straddle window. Queries lacking a 3-byte literal (e.g., `< 3` bytes or pure wildcard) and high-entropy chunks exceeding `32,768` unique trigrams automatically fall back to verified chunk scan (`used_full_chunk_fallback = true`), preserving **100% exact-match accuracy** across every input.

### 2.4 `PSFM\x01`, `PSGS\x01`, `PSDC\x01`, and `PSRI\x01`

- **`PSFM\x01` (`crates/prism-search/src/fm_index.rs`):** Unified BWT-based compressed storage + FM-index. Stores each block (default `4 MiB`) once as its Burrows-Wheeler Transform (`prism_lzx::v7::bwt_cm::bwt_forward`), split into independently CRC32C-verified, entropy-coded mini-blocks (default `16,384` symbols, `8` mini-blocks per cumulative `Occ` superblock) with compact local-alphabet frequency headers and a bit-packed sampled `SA_inv` table (inverted in memory on open).
  - *Accounting disclosure:* `FmIndex::count()` reconstructs **0 original document bytes** (`bytes_decompressed == 0` for single-block inputs), while still reading and decoding the specific 16 KiB BWT mini-blocks touched by `Occ` steps. Every benchmark therefore reports `bytes_read`, `bwt_chunks_decoded`, and `bwt_chunks_skipped` alongside `bytes_decompressed` and `crc_checks`.
- **`PSGS\x01` (`crates/prism-search/src/grammar_search.rs`):** Chunked CRC32C-verified Re-Pair grammar container (`32 KiB` chunks, `<= 180` rules, rule expansion `<= 64 B`) with a per-chunk 64-byte (512-bit) 3-gram/2-gram Bloom filter. Runs `O(|G|)` KMP dynamic programming over the rule DAG and scans compressed symbols in `O(|Z| + hits)` without expanding untouched rules or Bloom-skipped chunks.
- **`PSDC\x01` (`crates/prism-search/src/docs_format.rs`):** Format-aware, 100% byte-exact lossless container wrapping the original file verbatim inside a CRC32C-verified `PZS\x07` frame (`raw_len`, `raw_crc32c`, `orig_frame`).
  - Text-native formats (`CSV`/`TSV`, `JSON`/`JSONL`, `HTML`/`XML`, `SourceCode`, `mbox`/`EML`) store the original bytes **once** with compact structural citations pointing directly into original offsets.
  - Binary/container formats (`SQLite 3`, `ZIP`, `DOCX`, `XLSX`, `PPTX`, `TAR`, nested archives up to depth `4`, `PDF` w/ FlateDecode+ASCIIHexDecode) preserve the original container byte-for-byte plus a separate `PZS\x07`-compressed searchable text projection (`proj_len`, `proj_crc32c`, `proj_frame`).
  - Safety caps: archive recursion depth `4`, max member expansion `64 MiB`, max PDF stream expansion `32 MiB`, max SQLite pages `65,536`.
- **`PSRI\x01` (`crates/prism-search/src/retrieval.rs`):** Zero-external-service local retrieval index combining Okapi BM25 (`k1 = 1.2`, `b = 0.75`), exact/phrase/wildcard/regex modes, structural filters (`doc_id`, `revision`, `format`, `section_prefix`), and an optional **deterministic hashed char-3gram `i8` sketch cosine scorer** (not a neural embedding model; 100% of vector bytes accounted in `IndexByteBreakdown::semantic_bytes`).

---

## 3. Benchmarks & Competitor Audit

### 3.1 Tool Availability Audit (Never Faked)

Audited on macOS 27.2.1 (`arm64`, Apple M5 Max, 18 CPUs):
- **Installed:** `ripgrep (rg 16.0.0)`, `sqlite3 (3.54.0 CLI / 3.55.0 Python FTS5)`, `python3 (3.15.3)` with `pyarrow (26.0.1 / Parquet)`, `git (2.56.1)`, `zstd (1.6.0)`, `brotli`, `lz4`.
- **Not installed (never fabricated):** `duckdb`, `java` / Apache Lucene, `tantivy`, `whoosh`, `bm25s`, `rank_bm25`, `pandas`, `polars`.

### 3.2 Scorecards (Clean Uncontended Phase 12B.3 — Quiet M5 Max)

> Official uncontended machine-readable evidence archived under [`lab/realworld/search_bench/evidence/`](../lab/realworld/search_bench/evidence/):
> [`search_bench_uncontended_p12b.json`](../lab/realworld/search_bench/evidence/search_bench_uncontended_p12b.json),
> [`search_bench_uncontended_p12b.csv`](../lab/realworld/search_bench/evidence/search_bench_uncontended_p12b.csv),
> [`scorecard_uncontended_p12b.md`](../lab/realworld/search_bench/evidence/scorecard_uncontended_p12b.md)
> *(zero competing `rustc`/`cargo` builds; load `4.27 4.87 4.96 → 4.03 4.77 4.92`, `f107868` `#467`-gated tree, `prism-search` `17/17` tests green, `prism search` CLI wired and verified; prior runs preserved as `*_uncontended_p11b.*`, `*_p12_search_v3_directional.*`, `*_p11_search_v2_directional.*`, `*_uncontended_p10b.*`, and `*_p10_full_directional.*`).*

#### Workload A — Full-Text Search (`18,714,685 B`, 12 real reclassified files)

| Engine | Build ms | Storage Bytes | vs Raw % | Rare Exact ms | Phrase ms | Regex ms | Bytes Decomp (rare) | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zstd3_decompress_scan` | 128.05 | 4,119,793 | -77.99% | 25.25 | 26.35 | 23.25 | 18,714,685 | True |
| `ripgrep_raw` | 0.0 | 18,714,685 | 0.0% | 11.48 | 11.89 | 11.69 | 0 | True |
| `sqlite_fts5` (doc-level token match only) | 176.38 | 26,775,552 | +43.07% | 0.014 | 0.025 | n/a | 0 | n/a |
| **`prism_search` (`PSFM\x01` v2)** | **952.55** | **3,563,261** | **-80.96%** | **3.65** | **4.90** | **17.10** | **14** | **True (6/6)** |

- **`PSFM\x01` v2 is `-13.51%` smaller than `zstd:3` (`4,119,793 B`), `-12.41%` smaller than `v7:l3` (`4,068,337 B`), and `7.51×` smaller than `SQLite FTS5` (`26,775,552 B`)** with the complete FM-index, CRC32Cs, `NL_STRIDE` checkpoints, and `SA_inv` included.
- Pure FM-index overhead vs `bwt_payload` (`3,421,614 B`): **`141,647 B` = `4.14%` (`< 5.0%` target)** (`occ=55,867`, `crc=4,592`, `super_occ=15,085`, `dir=2,236`, `sa_inv=58,692`, `hdr=5,175`).
- `exact_rare` `count` (`"Queequeg"`, 253 hits): **`3.6472 ms`** (`min 3.5473`; `bytes_read=785,621`, `bytes_decompressed=14` doc bytes, `bwt_chunks_skipped=152`, `bwt_chunks_decoded=69`, `crc_checks=221`) — **`3.12×` faster than in-process `v7:l3` scan (`11.375 ms`)**, **`3.15×` faster than `rg` (`11.475 ms`)**, and **`6.92×` faster than `zstd:3`+scan (`25.252 ms`)**.
- `exact_med`: **`4.2387 ms`** | `exact_common`: **`4.8134 ms`** | `phrase`: **`4.8965 ms`**.
- `wildcard` (`"SELECT * FROM"`, 4 hits): **`19.3355 ms`** (`5.50×` faster vs Phase 10 `106.44 ms`; `bytes_read=2,541,918`, `bytes_decompressed=7,288`, `bwt_chunks_skipped=439`, `bwt_chunks_decoded=393`, `crc_checks=832`).
- `regex` (`HTTP/[12]\.[01]`, 45 hits): **`17.1026 ms`** (`5.50×` faster vs Phase 10 `94.08 ms`; `bytes_read=2,272,525`, `bytes_decompressed=26,341`, `bwt_chunks_skipped=345`, `bwt_chunks_decoded=313`, `crc_checks=658`).
- `PSFM\x01` `locate`+`extract_snippets` (253 hits): **`19.0357 ms`** (`8.31×` faster vs Phase 10 `158.10 ms`; `bytes_read=1,873,504`, `bytes_decompressed=1,276,329`, `bwt_chunks_skipped=206`, `bwt_chunks_decoded=140`, `crc_checks=424`).
- `PSGS\x01` direct grammar search (`pg2701_moby_dick.txt`, `1,276,315 B`): `699,981 B`, `build=23.61 ms`, **`query=0.327 ms`**, `142` rules, **`bytes_expanded=2,489 B` (`0.195%` of raw)**, `exact=True`, `recovery=True`.
- **100% byte-exact recovery verified** across all 12 files (`recovery_sha256_ok=True`).

#### Workload B — Tabular Computation (`seaborn_diamonds.csv`, `2,772,143 B`, 53,940 rows)

| Engine | Build ms | Storage Bytes | vs Raw % | All Queries Med ms | Join Rows | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `python_csv_raw` | 0.0 | 2,772,143 | 0.0% | 56.990 | n/a | True |
| `zstd3_decompress_python_csv` | 12.75 | 681,856 | -75.40% | 68.138 | n/a | True |
| `sqlite3_on_disk` | 86.52 | 3,788,800 | +36.67% | 20.746 | 53,940 | True |
| `pyarrow_parquet_zstd` | 23.17 | 422,964 | -84.74% | 4.092 | 53,940 | True |
| `prism_search_compute` (`hash_join` materialized) | 16.06 | 294,201 | -89.39% | 6.506 | 53,940 | True |
| **`prism_search_compute` (`hash_join_agg` streaming)** | **16.06** | **294,201** | **-89.39%** | **2.300** (join `0.303`) | **53,940** | **True** |

- **`TableV2` (`hash_join_agg`) beats `PyArrow/Parquet (zstd)` on ALL 3 axes: size (`-30.44%`, `12.88×` smaller than `SQLite3`), build time (`1.44×` vs `23.17 ms`), and query latency (`2.300 ms` med / `2.131 ms` min — `1.78×` faster than `PyArrow 4.092 ms`, `9.02×` faster than `SQLite3 20.746 ms`, `24.8×` vs raw CSV, `29.6×` vs `zstd:3`+CSV)**, with `join_agg` alone taking **`0.303 ms` (`min 0.292 ms`)**, decoding `7` columns and skipping `33` (`filter_bytes_read=42,670 B` = `1.54%` of raw CSV).
- *Join parity disclosure:* Both `hash_join` and `hash_join_agg` verify `join_rows=53,940` (`exact_match=True`). `hash_join` (`6.506 ms` med; `3.19×` vs SQLite3) materializes all 53,940 joined `Vec<Vec<Vec<u8>>>` rows; `hash_join_agg` streams directly over dictionary IDs into `GROUP BY t.tier, count(*)` with zero row materialization (matching SQLite3's aggregation while PyArrow retains columnar Arrow buffers).

#### Workload C — 15-Commit Multi-Revision Vault Search (`51,889,345 B` logical, `"VaultSession"` = 44 occurrences / 44 lines)

| Engine | Total Storage Bytes | Cold ms | Warm Med ms | Bytes Decomp | Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `git_grep_15_revs` | 1,335,806 | 289.26 | 238.54 | n/a | True (lines) |
| `git_log_S_pickaxe` | 1,335,806 | n/a | 24.08 | n/a | n/a (`2` commits) |
| `git_checkout_plus_rg_15_revs` | 1,335,806 | 1,826.26 | n/a | 51,889,345 | True |
| **`prism_vault_search` (`SidecarTrigram`)** | 2,351,404 (`1,600,201` vault + `751,203` search) | 37.92 | **28.25** | **560,164 (`1.08%`)** | **True (44/44)** |
| **`prism_vault_search` (`UnifiedFmIndex` `count_exact`)** | 5,483,903 (`1,600,201` vault + `3,883,702` search) | **12.24** | **4.19** | **144 (`0` chunks)** | **True (44/44)** |

- **`SidecarTrigram` (`PVSI\x01`):** `339` unique chunks (`1,740` reuses across 15 commits), `300` unique file versions, `54` seams; `search=751,203 B` (`1.45%` of `51.89 MB` logical, `+46.94%` of solid Vault); `symbol_history=27.04 ms` (`12` lifecycle events); `154/154` HEAD files verified. **`8.44×` faster than `git grep`, `64.6×` faster than `git checkout + rg`, `92.6×` less decompressed.**
- **`UnifiedFmIndex` (`PVSI\x01` + `PSFM\x01` store):** **`57.0×` faster than `git grep`, `436.1×` faster than `git checkout + rg`**, **`chunks_decompressed=0`**, only **`144 B`** extracted across candidate seam windows (`bytes_read=325,204 B`, `crc_checks_passed=148`). *Trade-off:* storing per-chunk `PSFM\x01` blobs adds `3,128,668 B` on top of solid Vault packs (`PV7P\x01`), so `SidecarTrigram` is the compact default.
- **`PVAE`-encrypted `VaultSearch`:** Verified in `crates/prism-search/tests/vault_search.rs` (`pvae_encrypted_vault_search_zero_leakage_and_tamper_rejection`) and `prism search vault --key-file` CLI smoke (`#420`: `index.pvsi` sealed as `PVAE\x01\0\0\0`, zero plaintext leak, wrong/missing key rejected with exit `1`).
- **Incremental 1-file update (uncontended M5 Max):**
  - `vault15`: `Buffered` `5.838 ms`, `Buffered + changed_bytes hint` `6.577 ms`, `FullFsync` `10.279 ms` (`1` new chunk, `173` reused).
  - `inc600` (600 files):
    - **`VaultSearchSession::sync_changed_at` (`Buffered`, resident WAL + passed `SnapshotId`):** **`0.050 ms` (`50 µs`) med** (`min 0.039 ms` — **`40×` under the `< 2.0 ms` target!**), batch **`flush() = 4.203 ms`** (`F_FULLFSYNC` barrier).
    - `VaultSearchSession::sync_changed` (`Buffered`, re-reads `HEAD` post-rename APFS): `2.004 ms` med (`min 0.089 ms` — honestly reflects macOS APFS post-rename `HEAD` inode stall vs `20 µs` steady-state).
    - `VaultSearchIndex::sync`: `Buffered` `10.421 ms` med (`min 9.189`), `Buffered + changed_bytes hint` `7.407 ms` med (`min 5.211`), `FullFsync` `22.868 ms` med (`min 16.290`).

#### Workload D — Multi-Format Documents (`PSDC\x01`, 9 docs: real PDF/SQLite/HTML + valid synthetic OOXML/mbox/nested ZIP)

- Total: `6,530,539 B` raw, `5,374,559 B` `zstd:3` (no projection), **`6,305,117 B` `PSDC\x01` (`-3.45%` vs raw)**; **`9/9` byte-exact roundtrip (`all_roundtrip_ok=True`)**, **`5/5` hidden markers found** (`sample.docx`, `sample.xlsx`, `sample.pptx`, `sample.mbox`, `nested_bundle.zip`).
- *Honest note:* Small compressed OOXML/ZIP inputs expand (`sample.xlsx`: `8,458 → 41,561 B`) because `PSDC\x01` stores a compressed searchable text projection alongside the verbatim compressed original container.

### 3.3 Prior Baseline Archive

- **`p12_search_v3_directional` (Phase 12A, load `8.86`):** `TableV2 (hash_join_agg)` `2.406 ms` (`join 0.338 ms`), `sync_changed_at` `0.028 ms` (`min 0.024 ms`), `sync_changed` `1.071 ms`, `UnifiedFmIndex` `3.958 ms`.
- **`uncontended_p11b` (Phase 11B.3, quiet load `3.81`):** `PSFM\x01` v2 `3,563,261 B` (`4.14%` ovh), `exact_rare=3.62 ms`, `wildcard=19.33 ms`, `regex=17.07 ms`, `locate+snippet=19.14 ms`; `TableV2 (hash_join)` `6.692 ms` (`join_rows=53,940`); `VaultSearchSession::sync_changed` `2.204 ms` med (`min 1.640 ms`); `UnifiedFmIndex` `4.18 ms`.
- **`uncontended_p10b` (Phase 10B.3, quiet load `4.65`):** `PSFM\x01` v1 `3,400,141 B` (`4.35%` ovh), `exact_rare=4.82 ms`, `wildcard=106.44 ms`, `regex=94.08 ms`, `locate+snippet=158.10 ms`; `TableV2` `1.869 ms` (`join_rows=0` caveat, fixed above); `UnifiedFmIndex` `7.75 ms`; `inc600` (no session API) `11.024 ms` buffered / `7.959 ms` hinted / `19.481 ms` `FullFsync`.
- **`p11_search_v2_directional` (Phase 11A, load `9.83` w/ parallel builds):** `PSFM\x01` v2 `3,412,599 B` (`4.33%` ovh), `locate+snippet=39.17 ms`, `TableV2` `8.168 ms` (`join_rows=53,940`), `VaultSearchSession::sync_changed=1.838 ms` med (`min 1.621 ms`, `flush()=3.643 ms`), `UnifiedFmIndex=7.17 ms`.

---

## 4. Known Limitations & Honest Trade-Offs

- **macOS `F_FULLFSYNC` floor:** Under `#![forbid(unsafe_code)]`, `SearchDurability::FullFsync` and `SyncData` both incur macOS's `~4 ms` hardware flush barrier. `Buffered` is safe specifically because `.prism/search/` is a strictly derived, rebuildable index protected by CRC32C and anchored to Vault `HEAD`.
- **Vault Search sidecar encryption:** Whenever the backing `Vault` carries a `VaultKey`, `.prism/search/{index.pvsi,index.wal,fm_chunks.psfs}` are **automatically AEAD-sealed with RFC 8439 ChaCha20-Poly1305 (`PVAE`)** using domain-separated AADs (zero plaintext tokens/paths/snippets in those three files; wrong/missing key on `index.pvsi` / `fm_chunks.psfs` / first WAL record fails loudly). In `replay_wal`, an auth failure after `>= 1` valid prior record is treated as a torn trailing record on this derived WAL anchored to Vault `HEAD`. Unencrypted Vaults write plaintext CRC32C+SHA-256 sidecars. File lengths and WAL record counts remain visible, and auxiliary Vault metadata (`stat_cache`, `chunks.idx`/`chunks.wal`, `commit.wal` `index_entries`, etc.) remains unencrypted (see [`SECURITY.md`](../SECURITY.md)).
- **`PSFM\x01` `count()` mini-block decoding:** `bytes_decompressed == 0` counts reconstructed *document* bytes; targeted 16 KiB BWT mini-blocks are still decoded during `Occ` steps and are always reported separately via `bwt_chunks_decoded`, `bwt_chunks_skipped`, and `bytes_read`.
- **`LocalRetriever` `Hybrid` mode:** Uses a deterministic hashed char-3gram `i8` cosine sketch (zero external models, zero downloads, not a neural embedding model), fully accounted in `IndexByteBreakdown::semantic_bytes`.
- **Vault-peeled containers (`FileRepr::Peeled`):** Raw canonical chunks do not match original byte offsets directly, so Vault Search transparently reconstructs and SHA-256-verifies peeled files in scope (honestly counting them in `peeled_files_scanned` and `bytes_decompressed`).
- **High-entropy chunks (`> 32,768` unique trigrams):** Marked `CHUNK_FLAG_UNINDEXED` to prevent index blowup on random/encrypted/compressed blobs and scanned directly on demand to retain 100% exact-match accuracy.
- **Line-oriented regex/wildcard:** `.` in wildcards and Thompson NFA regexes does not cross `\n`, matching `ripgrep` and Python `re` defaults.
- **No external JVM/Lucene or DuckDB comparison on this host** because neither is installed locally.

---

## 5. Reproduction Commands

```bash
# 1. Build deterministic fixtures (uses reclassified dev corpora + real repo commits + valid synthetic OOXML/mbox/zip;
#    explicitly refuses holdout-v4 / holdout-v5 / holdout-v6).
python3 lab/realworld/search_bench/build_fixtures.py

# 2. Run Prism Search unit & adversarial tests (zero external deps, #![forbid(unsafe_code)]).
PATH="$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin:$PATH" \
  CARGO_TARGET_DIR=target/w-search-bench \
  cargo test --release --offline -p prism-search

# 3. Build pure-Rust benchmark runner and execute full competitor suite.
lab/realworld/search_bench/build_runner.sh
python3 lab/realworld/search_bench/bench_search.py \
  --prism-bin target/w-search-bench/release/prism_search_bench \
  --tag uncontended
```
