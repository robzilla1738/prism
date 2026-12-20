# Phase 8B.2 — Clean Uncontended Prism Vault & Drive Scorecard

- **Binary:** `target/w-verifier/release/prism` (`prism 1.1.0 (PZM v1)`, final verified Phase 8A build)
- **Workload:** 15 consecutive first-parent commits (`b0dcbaf .. 42b1bf8`), `66,403,104 B` (`63.33 MiB`) total logical, `6,838,693 B` latest tree, `8,174,132 B` incremental bytes changed
- **Platform:** `macOS-27.2.1-arm64-arm-64bit-Mach-O` (`arm64`), load averages `5.04 5.48 6.64` → `5.42 5.50 6.35`, zero competing `cargo`/`rustc` jobs
- **Raw JSON:** [`vault_bench_p8b.json`](./vault_bench_p8b.json)
- **Optional external dedup tools checked:** `restic`: not installed, `borg`: not installed, `kopia`: not installed (not faked)

## 15-Commit + 1-File / 0-File Microbench

| Mode | Total Physical (ALL meta) | Packs Only | Dedup Ratio | StAmp (vs latest) | WrAmp (inc) | Init ms | Med Inc ms | 1-File Edit ms | Noop ms | Restore ms | Sel Restore ms | Peak RSS | Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prism vault` (legacy PZM, no-cache) | 2,166,548 B | 1,683,609 B | 30.65× | 0.32× | 0.17× | 614.8 | 228.7 | 143.2 | 148.6 | 288.9 | 33.6 | 40.7 MiB | 15/15 |
| `prism vault --v7` (`PVM3+WAL`) | 2,087,079 B | 1,839,352 B | 31.82× | 0.31× | 0.14× | **433.6** | **129.0** | **32.7** | **31.1** | **275.5** | 36.7 | **18.6 MiB** | 15/15 |
| **`prism vault --ultra` (`PVM3+WAL`)** | **1,764,133 B** | **1,516,392 B** | **37.64×** | **0.26×** | **0.12×** | 1,708.6 | 190.7 | 34.8 | 31.4 | 276.2 | 35.4 | 123.6 MiB | 15/15 |
| `git gc` (total `.git/`) | 1,985,869 B | 1,877,432 B | 33.44× | 0.29× | 0.23× | 537.5 | 232.2 | 64.1 | n/a | 164.1 | n/a | 10.7 MiB | 15/15 |
| `tar+zstd -3` | 17,207,700 B | 17,207,700 B | 3.86× | 2.52× | 2.01× | 573.6 | 663.3 | n/a | n/a | 2,611.2 | n/a | 15.8 MiB | 15/15 |
| `tar+zstd -19` | 13,556,522 B | 13,556,522 B | 4.90× | 1.98× | 1.58× | 1,045.7 | 1,275.4 | n/a | n/a | 2,460.5 | n/a | 94.5 MiB | 15/15 |

### Exact Metadata Breakdown (Zero Excluded Bytes)

- `prism vault` (legacy PZM, no-cache): `packs=1,683,609 B`, `manifests=398,443 B`, `index_dir=84,431 B`, `wal=0 B`, `1-file pack=298 B / man=42,092 B`
- `prism vault --v7` (`PVM3+WAL`): `packs=1,839,352 B`, `manifests=65,066 B`, `index_dir=182,596 B`, `wal=0 B`, `1-file pack=277 B / man=424 B`
- `prism vault --ultra` (`PVM3+WAL`): `packs=1,516,392 B`, `manifests=65,123 B`, `index_dir=182,553 B`, `wal=0 B`, `1-file pack=277 B / man=424 B`

### Key Takeaways & Honest Gaps

- **`prism vault --ultra` beats `git gc` total `.git/` by `-221,736 B` (`-11.2%`)** with *every* manifest, index, `sim.idx`, `stat_cache.bin`, and `HEAD` charged (and packfiles alone are **`-19.2%`** vs `git gc`), **`9.75×` smaller than `tar+zstd -3`**, **`7.68×` smaller than `tar+zstd -19`**.
- **1-file incremental edit (cold CLI, real `F_FULLFSYNC`):** `32.7 ms` (`--v7`) / `34.8 ms` (`--ultra`) — **`4.4×` faster** than legacy `143.2 ms` and **`2.0×` faster** than `git add + git commit` (`64.1 ms`); manifest shrunk **`99.3×`** (`42,092 B → 424 B`).
- **Restore throughput:** `--v7` `275.5 ms` (**`9.5×` faster** than `tar+zstd -3` `2,611.2 ms`); selective 1-file restore `35.4–36.7 ms` full CLI (`7,928 B` / `0.12%` of latest logical bytes).
- **Gap vs `<15 ms` / `<2 ms` North Star:** cold CLI 1-file edit sits at `32.7 ms`, dominated by the ~630-file macOS APFS `lstat` walk (~12–19 ms) plus 1× `F_FULLFSYNC` (~4–6 ms) and process launch/load overhead. Reaching `<15 ms` / `<2 ms` requires a resident watcher/index (eliminating full-tree `lstat`) and optionally POSIX `fsync` (matching `git`'s macOS default).

## Prism Drive Hot-File Overhead (`vault_drive::hot_file_read_overhead_measurement`)

- Uncontended warmed 256 KiB read (`200` iterations, `buffered` hot tier): **`raw=31.1 us`**, **`drive=27.5 us`**, **`overhead=-11.8%`** (within run-to-run jitter; comfortably below `<5%` target).
