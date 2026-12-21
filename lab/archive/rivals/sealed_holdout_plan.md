# Prism Archive — Sealed Multi-Source Holdout Acquisition Plan

**Status:** PLAN ONLY — **do NOT download yet** (`HF_HUB_OFFLINE=1`, zero downloads in Phase 1).  
**Owner (Execution & Seal):** `@arch-verifier` (held sealed away from inventors/authors until final release reveal).  
**Hard Constraints:** Public, permissively licensed or public-domain non-model sources only; ZERO AI model weights (`.safetensors`, `.gguf`, `.pt`, `.onnx`, `.ckpt`); ZERO personal directories (`~`); maintain `>= 40 GiB` free disk.

---

## 1. Purpose

`starter_v1` and `dev_corpus_v1` (drawn from `holdout-v1..v7-data/`) are freely inspected during research and engineering. Because repeated tuning against any visible corpus leaks decisions, final release claims require a **genuinely unseen, multi-source sealed holdout (`holdout_sealed_v2`)** built from upstream projects, corpora, and generators **completely disjoint** from `holdout-v1..v7-data` and `pzm-archive`.

---

## 2. Target Scoreboards & Disjoint Public Sources (~400–600 MB Total)

| Scoreboard | Target Size | Planned Unseen Sources (Verify License & Pin SHA-256 at Fetch Time) | Explicitly Excluded (Already Used in Dev / v1..v7) |
|---|---|---|---|
| **SB1 — Single Files (Masked `blob.bin`)** | ~60 MB (16–20 files) | 1. Linux kernel/musl/LLVM small compiled ELF (`arm64` & `riscv64`)<br>2. Unseen scientific NetCDF/HDF5 climate or EEG/EDFs (e.g., NOAA/PhysioNet CC0)<br>3. Unseen raw 16-bit medical/astronomy image (DICOM/FITS from NASA/TCIA public samples)<br>4. Unseen SQLite/DuckDB database (e.g., Mozilla/StackExchange small public dump)<br>5. Unseen WASM module (e.g., Tree-sitter grammar or FFmpeg-lite WASM)<br>6. Unseen multi-language prose/Unicode text (CJK/Arabic/Cyrillic Wikipedia CC-BY-SA extracts)<br>7. Unseen raw PCM audio (LibriSpeech dev-clean sample or FreeSound CC0)<br>8. Unseen structured log/NDJSON telemetry (public OpenTelemetry / ClickHouse sample)<br>9. Explicit unseen CSPRNG control (`4 MiB`) | `skimg_astronaut_*`, `fmnist_*`, `rg`, `jq`, `bat`, `chinook`, `sakila`, `sqljs`, `usgs_eq_*`, `seaborn_*`, `vega_*`, `nist_fips_*`, `loghub_*`, `pg11/84/2000/2701/17489/22367` |
| **SB2 — Ordinary Unrelated Folders** | ~180 MB (10–12 folders) | Fresh small open-source project snapshots pinned by release tarball SHA-256 across distinct ecosystems: e.g., Zig/Elixir/Haskell/OCaml/Swift/Kotlin/Ruby/C# repos, static docs site (Sphinx/MkDocs HTML+CSS+SVG+OFL WOFF2/TTF), open civic CSV/GeoJSON tables (different cities/agencies), scientific sensor bundle, game-asset bundle (CC0 Kenney PNG/OGG/WAV/TMX), SQLite/JSONL app-data folder. Strictly audit `0` exact dupes and `< 1%` 64-byte Jaccard overlap within each folder. | Any repo appearing in `holdout-v1..v7` (`flask`, `pytest`, `requests`, `serde_json`, `ripgrep`, `tokio`, `polars`, `alacritty`, `just`, `starship`, `echarts`, `d3`, `zod`, `vite`, `vue`, `caddy`, `prometheus`, `cobra`, `gin`, `curl`, `lua`, `fastapi`, `sqlite`, `postgres`, `numpy`, `python`, `k8s`, `adyen`, `plotly`, `f538`, `owid`, `world_cities`, `godot`) |
| **SB3 — Natural Collections** | ~100 MB (2–3 folders) | Unseen real-world project workspace with organic duplication intact: e.g., an Apache/OSS documentation release bundle (HTML + images + PDF + vendored fonts/CSS), plus a multi-workbook public civic budget/open-data folder (real XLSX/DOCX/CSV/PDF from a **different** government/NGO agency, sharing real office styles/templates). | `closedxml_*`, `exceljs_*`, `docx_*`, `pdfjs_*`, `pdflib_*`, `pdfminer_*`, `pdfbox_*`, `census_p60_282`, `us_hdoc_110_50`, `librosa_*`, `prmsl_*` |
| **SB4 — Already-Compressed, Nested & Encrypted** | ~120 MB (4–5 subtrees) | 1. Unseen LibreOffice/ODF (`.odt`, `.ods`, `.odp`), Apple iWork/Keynote? (avoid proprietary), Microsoft OOXML from **Apache POI / openpyxl / python-docx** public test suites<br>2. Unseen PDF corpus (arXiv CC0/CC-BY papers, W3C/IETF specs, scanned-JPEG PDFs, Flate-predictor PDFs)<br>3. Unseen real photo JPEGs (CC0 Kodak/CLIC/DIV2K/Wikimedia Commons raw camera JPEGs w/ EXIF & progressive scans) + real PNGs (screenshots, icons, UI)<br>4. Unseen `.whl`/`.jar`/`.epub`/`.apk`/`.xpi`/`.tar.gz`/`.tar.bz2`/`.tar.zst`/`.tar.xz` archives<br>5. Real AES-256 encrypted `.7z`/`.zip`/`.age` containers + fresh CSPRNG controls | All `closedxml_*`, `exceljs_*`, `docx_*`, `nist_fips_*`, `pdflib_*`, `pdfminer_*`, `dive`, `gum`, `gitleaks`, `cloudflared`, `rclone`, `deno`, `go_1_23_4`, `node_v22` |
| **SB5 — Historical Versions & Snapshots** | ~100 MB (3 sequences) | 1. Unseen OSS repo 10-commit/10-release history (e.g., `sqlite`, `zlib`, `zstd`, or `ripgrep`? Exclude `ripgrep` — use e.g. `redis`/`jq`? Exclude `jq` — use e.g. `cJSON` / `xxHash` / `bzip2` / `toml` tagged releases!)<br>2. Unseen sequential civic dataset releases (e.g., 6 monthly GTFS or municipal 311 CSV drops from a new city)<br>3. Unseen binary build sequence (3 sequential releases of a small permissive CLI like `xxhsum` or `hyperfine` across releases + arm64/x86_64) | `pzm-archive` git history, `empdb_*`, `usgs_eq_*`, `adyen_*`, `stern_*`, `dprint_*`, `cosign_*`, `opa_*` |

---

## 3. Automated Disjointness & Seal Protocol (Run Before Scoring)

Before `@arch-verifier` seals `holdout_sealed_v2`:
1. **Exact top-level SHA-256** against ALL files in `starter_v1`, `dev_corpus_v1`, AND all of `holdout-v1..v7-data` (`0` hits allowed).
2. **Recursive nested-member SHA-256** inside `.zip`, `.docx`, `.xlsx`, `.odt`, `.ods`, `.epub`, `.jar`, `.whl`, `.tar*`, `.gz` (`0` hits >= `256 B` allowed).
3. **MinHash / 64-byte shingle Jaccard** (both raw and decompressed nested members) vs `starter_v1` + `dev_corpus_v1` (`< 1%` overlap threshold; manually review and exclude anything >= `1%`).
4. **Metadata provenance ledger (`sealed_manifest.json`)**: record exact source URL, upstream commit/tag, SPDX license, download UTC timestamp, byte count, allocated bytes, and SHA-256.
5. **Single-reveal governance:**
   - Freeze and hash `sealed_manifest.json`.
   - Inventors and engineers MUST NOT inspect individual files in `holdout_sealed_v2` during development.
   - Run `bench_harness.py` under `@arch-verifier` `BENCHMARK LOCK` (quiet host, `loadavg1 <= 4.0` if achievable) with 100% fresh-process byte-exact restore verification.
   - Publish all 5 scoreboards separately — zero cherry-picking, zero blended averages!
   - If any rival is unavailable or times out, mark `OPEN_UNAVAILABLE` / `TIMEOUT` honestly; never count as a Prism win.
