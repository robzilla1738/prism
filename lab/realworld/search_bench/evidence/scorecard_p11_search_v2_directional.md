# Prism Search Scientific Benchmark Scorecard (`p11_search_v2_directional`)

- **Timestamp:** `2026-12-21T00:18:35Z`
- **Git HEAD:** `bd352e5`
- **Host:** `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`18` CPUs, load `[9.83, 8.41, 6.45]`)
- **Status:** `directional (Phase 11A parallel swarm active; re-run uncontended on quiet CPU for official Phase 11B numbers)`

## Competitor Availability Audit (Never Faked)

| Tool / Package | Status | Version / Path |
| --- | --- | --- |
| `rg` | INSTALLED | `/opt/homebrew/bin/rg | ripgrep 16.0.0` |
| `grep` | INSTALLED | `/usr/bin/grep | grep (BSD grep, GNU compatible) 2.6.0-FreeBSD` |
| `sqlite3_cli` | INSTALLED | `/usr/bin/sqlite3 | 3.54.0 2026-04-09 12:25:13 8fa8248e303219400c646a885e36dfc52eae33d83f4412e3f369b2be5373aapl (64-bit)` |
| `duckdb` | MISSING | `not installed` |
| `java_lucene` | MISSING | `not installed` |
| `git` | INSTALLED | `/opt/homebrew/bin/git | git version 2.56.1` |
| `zstd` | INSTALLED | `/opt/homebrew/bin/zstd | *** Zstandard CLI (64-bit) v1.6.0, by Yann Collet ***` |
| `brotli` | INSTALLED | `/opt/homebrew/bin/brotli | brotli 1.2.1` |
| `lz4` | INSTALLED | `/opt/homebrew/bin/lz4 | *** lz4 v1.11.1 64-bit multithread, by Yann Collet ***` |
| `python:pyarrow` | INSTALLED | `26.0.1` |
| `python:duckdb` | MISSING | `not installed` |
| `python:pandas` | MISSING | `not installed` |
| `python:polars` | MISSING | `not installed` |
| `python:tantivy` | MISSING | `not installed` |
| `python:whoosh` | MISSING | `not installed` |
| `python:bm25s` | MISSING | `not installed` |
| `python:rank_bm25` | MISSING | `not installed` |
| `python:zstandard` | MISSING | `not installed` |
| `sqlite3 FTS5` | INSTALLED | `sqlite 3.55.0` |

## Workload A — Full-Text Search (18.71 MB Text/Code/HTML/Logs)

| Engine | Build ms | Storage Bytes | vs Raw % | Rare Exact ms | Phrase ms | Regex ms | Bytes Decomp (rare) | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zstd3_decompress_scan` | 144.39 | 4,119,793 | -77.99% | 29.832 | 30.816 | 28.194 | 18714685 | True |
| `ripgrep_raw` | 0.0 | 18,714,685 | 0.0% | 10.976 | 12.389 | 12.608 | 0 | True |
| `sqlite_fts5` | 220.91 | 26,775,552 | 43.07% | 0.02 | 0.037 | — | 0 | None |
| `prism_search` | 1558.8 | 3,412,599 | -81.77% | 6.3664 | 8.8397 | 33.9927 | 14 | True |

## Workload B — Tabular Computation (`seaborn_diamonds.csv`, 2.6 MB)

| Engine | Build ms | Storage Bytes | All Queries Med ms | Join Rows | Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `python_csv_raw` | 0.0 | 2,772,143 | 69.942 | — | True |
| `zstd3_decompress_python_csv` | 14.46 | 681,856 | 78.458 | — | True |
| `sqlite3_on_disk` | 103.25 | 3,788,800 | 25.907 | 53940 | True |
| `pyarrow_parquet_zstd` | 20.06 | 422,964 | 4.087 | 53940 | True |
| `prism_search_compute` | 15.96 | 294,201 | 8.168 | 53940 | True |

*(Join parity disclosure: `TableV2::hash_join` materializes all 53,940 joined `Vec<Vec<Vec<u8>>>` rows, PyArrow keeps columnar Arrow buffers, and SQLite3 aggregates `GROUP BY t.tier, count(*)`.)*

## Workload C — 15-Commit Multi-Revision Vault Search (51.89 MB Logical)

| Engine | Total Storage Bytes | Cold ms | Warm Med ms | Bytes Decomp | Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `git_grep_15_revs` | 1,335,806 | 265.85 | 252.09 | — | True |
| `git_log_S_pickaxe` | 1,335,806 | — | 26.16 | — | n/a |
| `git_checkout_plus_rg_15_revs` | 1,335,806 | 2828.03 | — | 51889345 | True |
| `prism_vault_search` | 2,351,492 | 38.739 | 30.105 | 560164 | True |

### Prism Search Breakdown (`PSFM\x01` + `PSGS\x01` + in-process `v7:l3` scan)

- `PSFM\x01` total: `3,412,599 B` (`bwt_payload=3,270,955 B`, `index_overhead=141,644 B` = **`4.33%`** vs BWT payload; `occ=55,867`, `crc=4,592`, `super_occ=15,085`, `dir=2,233`, `sa_inv=58,692`, `hdr=5,175`).
- `PSFM\x01` byte-exact recovery: `True`; `exact_rare` `count` = `6.3664 ms` (`bytes_read=764,689`, `bytes_decompressed=14` doc bytes, `bwt_chunks_skipped=152`, `bwt_chunks_decoded=69`, `crc_checks=221`), vs in-process `v7:l3` decompress+scan `14.976 ms` (**`2.4×` selective speedup**, `v7_l3=4,068,337 B`).
  *(Honesty note: `count()` reconstructs 0 original document bytes while still decoding the targeted 16 KiB BWT mini-blocks required by FM-index `Occ` queries — both `bwt_chunks_decoded` and `bytes_read` are reported above.)*
- `PSFM\x01` `locate`+`snippet` (`exact_rare`): `39.1713 ms`, `bytes_read=1,821,872`, `bytes_decompressed=1,276,329`, `bwt_chunks_skipped=206`, `bwt_chunks_decoded=140`, `crc_checks=424`.
- `PSGS\x01` Grammar Search (`pg2701_moby_dick.txt`): `699,981 B` vs `1,276,315 B` raw, `build=28.66 ms`, `query=0.468 ms`, `rules=142`, `bytes_expanded=2,489`, `exact=True`, `recovery=True`.

### Prism Vault Search Detail (`PVSI\x01` + `UnifiedFmIndex`)

- `SidecarTrigram`: vault=`1,600,289 B`, search=`751,203 B` (`+46.94%` of vault, `1.45%` of logical), `unique_chunks=339`, `unique_file_versions=300`, `seams=54`, `bytes_decompressed=560,164 / 51,889,345 B`, `symbol_history=31.422 ms` (`12` events), `inc_1file`: buffered `14.448 ms` / hinted `13.022 ms` / fullfsync `15.585 ms`.
- `UnifiedFmIndex`: pvsi=`755,036 B`, fm_store=`2,996,419 B`, `count_exact`=`44` (exact=`True`), `warm_count_ms_med=7.171 ms`, **`bytes_decompressed=144`** (`chunks_decompressed=0`).

## Workload D — Multi-Format Documents (`PSDC\x01`)

- Total: `6,530,539 B` raw, `5,374,559 B` `zstd:3`, **`6,305,117 B`** `PSDC\x01` (`all_roundtrip_ok=True`)

| Document | Format | Raw Bytes | PSDC Bytes | Pack ms | Spans | Marker Found | Roundtrip |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `chinook_sqlite.sqlite` | `sqlite` | 1,007,616 | 1,034,587 | 8.35 | 15618 | None | True |
| `nested_bundle.zip` | `zip` | 3,195 | 16,813 | 0.38 | 209 | True | True |
| `nist_fips_197.pdf` | `pdf` | 1,184,436 | 1,099,163 | 17.81 | 47 | None | True |
| `sample.docx` | `docx` | 2,998 | 11,570 | 0.27 | 205 | True | True |
| `sample.mbox` | `mbox` | 85,937 | 75,711 | 0.31 | 1750 | True | True |
| `sample.pptx` | `pptx` | 1,715 | 1,744 | 0.07 | 4 | True | True |
| `sample.xlsx` | `xlsx` | 8,458 | 41,561 | 0.66 | 1505 | True | True |
| `sqlite_fts5.html` | `html` | 215,586 | 83,923 | 0.86 | 1851 | None | True |
| `us_hdoc_110_50.pdf` | `pdf` | 4,020,598 | 3,940,045 | 19.0 | 85 | None | True |

## 600-File Incremental 1-File Search Sync

- `VaultSearchSession::sync_changed` (`Buffered`, resident WAL): **`1.838 ms` med** (`min 1.621 ms`, batch `flush()=3.643 ms`)
- `VaultSearchIndex::sync` (`Buffered`, derived WAL + manifest reload): `6.659 ms` med (`min 5.726 ms`)
- `VaultSearchIndex::sync` (`Buffered + changed_bytes hint`): `4.461 ms` med (`min 4.075 ms`)
- `VaultSearchIndex::sync` (`FullFsync`, macOS `F_FULLFSYNC` barrier): `12.851 ms` med (`min 11.351 ms`)
