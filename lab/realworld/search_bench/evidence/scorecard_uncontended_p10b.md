# Prism Search Scientific Benchmark Scorecard (`uncontended_p10b`)

- **Timestamp:** `2026-12-20T23:53:40Z`
- **Git HEAD:** `eff4651`
- **Host:** `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`18` CPUs, load `[4.65, 5.1, 6.54]`)
- **Status:** `uncontended Phase 10B.3 on quiet M5 Max (exact #365 audited prism-search binary)`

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
| `zstd3_decompress_scan` | 121.81 | 4,119,793 | -77.99% | 25.045 | 25.961 | 22.989 | 18714685 | True |
| `ripgrep_raw` | 0.0 | 18,714,685 | 0.0% | 10.089 | 12.078 | 11.761 | 0 | True |
| `sqlite_fts5` | 160.74 | 26,775,552 | 43.07% | 0.016 | 0.025 | — | 0 | None |
| `prism_search` | 1105.77 | 3,400,141 | -81.83% | 4.8195 | 6.4543 | 94.0811 | 14 | True |

## Workload B — Tabular Computation (`seaborn_diamonds.csv`, 2.6 MB)

| Engine | Build ms | Storage Bytes | All Queries Med ms | Exact |
| --- | ---: | ---: | ---: | --- |
| `python_csv_raw` | 0.0 | 2,772,143 | 56.654 | True |
| `zstd3_decompress_python_csv` | 13.92 | 681,856 | 68.495 | True |
| `sqlite3_on_disk` | 85.89 | 3,788,800 | 21.153 | True |
| `pyarrow_parquet_zstd` | 21.32 | 422,964 | 2.09 | True |
| `prism_search_compute` | 13.84 | 294,201 | 1.869 | True |

## Workload C — 15-Commit Multi-Revision Vault Search (51.89 MB Logical)

| Engine | Total Storage Bytes | Cold ms | Warm Med ms | Bytes Decomp | Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `git_grep_15_revs` | 1,335,806 | 249.54 | 239.86 | — | True |
| `git_log_S_pickaxe` | 1,335,806 | — | 23.78 | — | n/a |
| `git_checkout_plus_rg_15_revs` | 1,335,806 | 1855.91 | — | 51889345 | True |
| `prism_vault_search` | 2,351,492 | 42.342 | 27.605 | 560164 | True |

### Prism Search Breakdown (`PSFM\x01` + `PSGS\x01` + in-process `v7:l3` scan)

- `PSFM\x01` total: `3,400,141 B` (`bwt_payload=3,258,510 B`, `index_overhead=141,631 B` = **`4.35%`** vs BWT payload; `occ=55,867`, `crc=4,592`, `super_occ=15,085`, `dir=2,221`, `sa_inv=58,692`, `hdr=5,174`).
- `PSFM\x01` byte-exact recovery: `True`; `exact_rare` `count` = `4.8195 ms` (`bytes_read=764,133`, `bytes_decompressed=14` doc bytes, `bwt_chunks_skipped=1213`, `bwt_chunks_decoded=69`, `crc_checks=221`), vs in-process `v7:l3` decompress+scan `11.980 ms` (**`2.5×` selective speedup**, `v7_l3=4,068,337 B`).
  *(Honesty note: `count()` reconstructs 0 original document bytes while still decoding the targeted 16 KiB BWT mini-blocks required by FM-index `Occ` queries — both `bwt_chunks_decoded` and `bytes_read` are reported above.)*
- `PSFM\x01` `locate`+`snippet` (`exact_rare`): `158.1036 ms`, `bytes_read=1,820,911`, `bytes_decompressed=1,276,329`, `bwt_chunks_skipped=261215`, `bwt_chunks_decoded=140`, `crc_checks=424`.
- `PSGS\x01` Grammar Search (`pg2701_moby_dick.txt`): `699,981 B` vs `1,276,315 B` raw, `build=22.89 ms`, `query=0.319 ms`, `rules=142`, `bytes_expanded=2,489`, `exact=True`, `recovery=True`.

### Prism Vault Search Detail (`PVSI\x01` + `UnifiedFmIndex`)

- `SidecarTrigram`: vault=`1,600,289 B`, search=`751,203 B` (`+46.94%` of vault, `1.45%` of logical), `unique_chunks=339`, `unique_file_versions=300`, `seams=54`, `bytes_decompressed=560,164 / 51,889,345 B`, `symbol_history=28.580 ms` (`12` events), `inc_1file`: buffered `5.983 ms` / hinted `7.146 ms` / fullfsync `8.852 ms`.
- `UnifiedFmIndex`: pvsi=`755,013 B`, fm_store=`2,995,285 B`, `count_exact`=`44` (exact=`True`), `warm_count_ms_med=7.747 ms`, **`bytes_decompressed=144`** (`chunks_decompressed=0`).

## Workload D — Multi-Format Documents (`PSDC\x01`)

- Total: `6,530,539 B` raw, `5,374,559 B` `zstd:3`, **`6,315,592 B`** `PSDC\x01` (`all_roundtrip_ok=True`)

| Document | Format | Raw Bytes | PSDC Bytes | Pack ms | Spans | Marker Found | Roundtrip |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `chinook_sqlite.sqlite` | `sqlite` | 1,007,616 | 1,034,587 | 8.57 | 15618 | None | True |
| `nested_bundle.zip` | `zip` | 3,195 | 16,813 | 0.36 | 209 | True | True |
| `nist_fips_197.pdf` | `pdf` | 1,184,436 | 1,109,638 | 16.77 | 47 | None | True |
| `sample.docx` | `docx` | 2,998 | 11,570 | 0.26 | 205 | True | True |
| `sample.mbox` | `mbox` | 85,937 | 75,711 | 0.31 | 1750 | True | True |
| `sample.pptx` | `pptx` | 1,715 | 1,744 | 0.09 | 4 | True | True |
| `sample.xlsx` | `xlsx` | 8,458 | 41,561 | 0.61 | 1505 | True | True |
| `sqlite_fts5.html` | `html` | 215,586 | 83,923 | 0.82 | 1851 | None | True |
| `us_hdoc_110_50.pdf` | `pdf` | 4,020,598 | 3,940,045 | 17.18 | 85 | None | True |

## 600-File Incremental 1-File Search Sync

- `Buffered` (derived WAL): **`11.024 ms` med** (`min 8.684 ms`)
- `Buffered + changed_bytes hint`: **`7.959 ms` med** (`min 4.245 ms`)
- `FullFsync` (macOS `F_FULLFSYNC` barrier): `19.481 ms` med (`min 17.431 ms`)
