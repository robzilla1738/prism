# Prism Search Scientific Benchmark Scorecard (`competitors_directional`)

- **Timestamp:** `2026-12-20T23:12:18Z`
- **Git HEAD:** `eff4651`
- **Host:** `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`18` CPUs, load `[11.51, 10.82, 10.35]`)
- **Status:** `directional_competitors_only (parallel swarm active; Rust runner waiting on prism-lzx compile)`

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
| `zstd3_decompress_scan` | 143.56 | 4,119,793 | -77.99% | 26.949 | 26.635 | 24.739 | 18714685 | True |
| `ripgrep_raw` | 0.0 | 18,714,685 | 0.0% | 12.402 | 12.746 | 12.019 | 0 | True |
| `sqlite_fts5` | 227.22 | 26,775,552 | 43.07% | 0.014 | 0.029 | — | 0 | None |

## Workload B — Tabular Computation (`seaborn_diamonds.csv`, 2.6 MB)

| Engine | Build ms | Storage Bytes | All Queries Med ms | Exact |
| --- | ---: | ---: | ---: | --- |
| `python_csv_raw` | 0.0 | 2,772,143 | 61.757 | True |
| `zstd3_decompress_python_csv` | 17.9 | 681,856 | 73.319 | True |
| `sqlite3_on_disk` | 95.75 | 3,788,800 | 22.044 | True |
| `pyarrow_parquet_zstd` | 21.56 | 422,964 | 2.331 | True |

## Workload C — 15-Commit Multi-Revision Vault Search (51.89 MB Logical)

| Engine | Total Storage Bytes | Cold ms | Warm Med ms | Bytes Decomp | Exact |
| --- | ---: | ---: | ---: | ---: | --- |
| `git_grep_15_revs` | 1,335,806 | 277.98 | 280.1 | — | True |
| `git_log_S_pickaxe` | 1,335,806 | — | 27.26 | — | n/a |
| `git_checkout_plus_rg_15_revs` | 1,335,806 | 2120.52 | — | 51889345 | True |
