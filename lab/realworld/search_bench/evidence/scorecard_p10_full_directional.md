# Prism Search Scientific Benchmark Scorecard (`p10_full_directional`)

- **Timestamp:** `2026-12-20T23:31:15Z`
- **Git HEAD:** `eff4651`
- **Host:** `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`18` CPUs, load `[10.32, 16.18, 12.5]`)
- **Status:** `directional (parallel swarm active; re-run uncontended on quiet CPU for official numbers)`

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
| `zstd3_decompress_scan` | 127.57 | 4,119,793 | -77.99% | 25.178 | 25.838 | 23.443 | 18714685 | True |
| `ripgrep_raw` | 0.0 | 18,714,685 | 0.0% | 11.045 | 12.007 | 13.254 | 0 | True |
| `sqlite_fts5` | 171.9 | 26,775,552 | 43.07% | 0.014 | 0.026 | — | 0 | None |
| `prism_search` | 1089.01 | 3,400,141 | -81.83% | 5.0593 | 6.7952 | 94.9638 | 14 | True |

## Workload B — Tabular Computation (`seaborn_diamonds.csv`, 2.6 MB)

| Engine | Build ms | Storage Bytes | All Queries Med ms | Exact |
| --- | ---: | ---: | ---: | --- |
| `python_csv_raw` | 0.0 | 2,772,143 | 56.69 | True |
| `zstd3_decompress_python_csv` | 13.62 | 681,856 | 68.652 | True |
| `sqlite3_on_disk` | 92.63 | 3,788,800 | 22.577 | True |
| `pyarrow_parquet_zstd` | 20.41 | 422,964 | 2.185 | True |
| `prism_search_compute` | 14.48 | 294,201 | 2.034 | True |

## Workload C — 15-Commit Multi-Revision Vault Search (51.89 MB Logical)

| Engine | Total Storage Bytes | Cold ms | Warm Med ms | Bytes Decomp | Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `git_grep_15_revs` | 1,335,806 | 272.47 | 248.09 | — | True |
| `git_log_S_pickaxe` | 1,335,806 | — | 24.16 | — | n/a |
| `git_checkout_plus_rg_15_revs` | 1,335,806 | 1962.65 | — | 51889345 | True |
| `prism_vault_search` | 2,351,492 | 39.982 | 29.139 | 560164 | True |

### Prism Search Breakdown (`PSFM\x01` + `PSGS\x01` + in-process `v7:l3` scan)

- `PSFM\x01` total: `3,400,141 B` (`bwt_payload=3,258,510 B`, `index_overhead=141,631 B` = **`4.35%`** vs BWT payload; `occ=55,867`, `crc=4,592`, `super_occ=15,085`, `dir=2,221`, `sa_inv=58,692`, `hdr=5,174`).
- `PSFM\x01` byte-exact recovery: `True`; `exact_rare` `count` = `5.0593 ms` (`bytes_read=764,133`, `bytes_decompressed=14` doc bytes, `bwt_chunks_skipped=1213`, `bwt_chunks_decoded=69`, `crc_checks=221`), vs in-process `v7:l3` decompress+scan `11.940 ms` (**`2.4×` selective speedup**, `v7_l3=4,068,337 B`).
  *(Honesty note: `count()` reconstructs 0 original document bytes while still decoding the targeted 16 KiB BWT mini-blocks required by FM-index `Occ` queries — both `bwt_chunks_decoded` and `bytes_read` are reported above.)*
- `PSFM\x01` `locate`+`snippet` (`exact_rare`): `159.4503 ms`, `bytes_read=1,820,911`, `bytes_decompressed=1,276,329`, `bwt_chunks_skipped=261215`, `bwt_chunks_decoded=140`, `crc_checks=424`.
- `PSGS\x01` Grammar Search (`pg2701_moby_dick.txt`): `699,981 B` vs `1,276,315 B` raw, `build=23.65 ms`, `query=0.339 ms`, `rules=142`, `bytes_expanded=2,489`, `exact=True`, `recovery=True`.

### Prism Vault Search Detail (`PVSI\x01` + `UnifiedFmIndex`)

- `SidecarTrigram`: vault=`1,600,289 B`, search=`751,203 B` (`+46.94%` of vault, `1.45%` of logical), `unique_chunks=339`, `unique_file_versions=300`, `seams=54`, `bytes_decompressed=560,164 / 51,889,345 B`, `symbol_history=29.333 ms` (`12` events), `inc_1file`: buffered `5.410 ms` / hinted `6.568 ms` / fullfsync `8.956 ms`.
- `UnifiedFmIndex`: pvsi=`755,013 B`, fm_store=`2,995,285 B`, `count_exact`=`44` (exact=`True`), `warm_count_ms_med=8.228 ms`, **`bytes_decompressed=144`** (`chunks_decompressed=0`).

## Workload D — Multi-Format Documents (`PSDC\x01`)

- Total: `6,530,539 B` raw, `5,374,559 B` `zstd:3`, **`6,315,592 B`** `PSDC\x01` (`all_roundtrip_ok=True`)

| Document | Format | Raw Bytes | PSDC Bytes | Pack ms | Spans | Marker Found | Roundtrip |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `chinook_sqlite.sqlite` | `sqlite` | 1,007,616 | 1,034,587 | 8.65 | 15618 | None | True |
| `nested_bundle.zip` | `zip` | 3,195 | 16,813 | 0.38 | 209 | True | True |
| `nist_fips_197.pdf` | `pdf` | 1,184,436 | 1,109,638 | 17.83 | 47 | None | True |
| `sample.docx` | `docx` | 2,998 | 11,570 | 0.28 | 205 | True | True |
| `sample.mbox` | `mbox` | 85,937 | 75,711 | 0.3 | 1750 | True | True |
| `sample.pptx` | `pptx` | 1,715 | 1,744 | 0.07 | 4 | True | True |
| `sample.xlsx` | `xlsx` | 8,458 | 41,561 | 0.68 | 1505 | True | True |
| `sqlite_fts5.html` | `html` | 215,586 | 83,923 | 0.9 | 1851 | None | True |
| `us_hdoc_110_50.pdf` | `pdf` | 4,020,598 | 3,940,045 | 18.11 | 85 | None | True |

## 600-File Incremental 1-File Search Sync

- `Buffered` (derived WAL): **`12.555 ms` med** (`min 9.593 ms`)
- `Buffered + changed_bytes hint`: **`7.663 ms` med** (`min 6.585 ms`)
- `FullFsync` (macOS `F_FULLFSYNC` barrier): `21.145 ms` med (`min 17.183 ms`)
