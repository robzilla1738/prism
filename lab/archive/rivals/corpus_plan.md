# Prism Archive — Corpus Architecture & 5-Scoreboard Plan

**Status:** Phase 1 frozen design (`2026-12-21`)  
**Safety Policy:** 100% offline (`HF_HUB_OFFLINE=1`), ZERO AI model-weight downloads, NEVER crawl `~` or personal directories, maintain `>= 40 GiB` free disk floor.

---

## 1. Five Independent Scoreboards (§6)

No single blended average is allowed to hide regressions. Every candidate and release reports all 5 scoreboards separately, with exact bytes, restore verification status, wall times, peak RSS, scratch disk, and host load:

| # | Scoreboard | Primary Question | Representative Datasets | Strongest Primary Rivals |
|---|---|---|---|---|
| **1** | **Portable Real Folders (No-Cheating Mixed Trees)** | Smaller trustworthy copy of a realistic directory tree with exact dupes & near-copies removed/controlled? | `starter_v1/ordinary_folder` (25 MB), future multi-domain dev/holdout project trees (code + docs + CSV/JSON + SQLite + logs + BMP/WAV/SVG/font) | `7zz -mx=9 -md=256m -ms=on` (default, ext-sort, size-sort, mime-sort), `tar+xz -9e`, `tar+zstd --ultra -22 --long=31`, `tar+brotli -q 11`, `zpaq -m5`, `lrzip -z`, `dwarfs -l 9`, `paq8px -8` / `cmix` (on stratified/small) |
| **2** | **Single Unrelated Hard File (Extension Stripped)** | Better compression with zero neighbors, zero filename/extension hint, zero external dict, zero exact repeats? | `starter_v1/hard_single_file/blob.bin` (2.49 MB float64 scientific array), future stripped ELF/Mach-O, raw medical/scientific tensors, SQLite DBs, uncompressed imagery, mixed binary dumps | `cmix v21`, `paq8px -8`, `zpaq -m5`, `7zz -mx=9 -ms=on`, `xz -9e`, `zstd --ultra -22 --long=31`, `brotli -q 11`, `lrzip -z` |
| **3** | **Nested & Already-Compressed Collections** | Can we shrink ZIP/OOXML/EPUB/JAR/PNG/JPEG/PDF/`.gz` byte-identically without touching incompressible controls? | `starter_v1/already_compressed` (26.8 MB incl. explicit 2 MiB `control_csprng.bin`), future OOXML corpora, PDF corpora, photo sets, `.tar.gz`/`.whl`/`.jar` collections | `preflate-rs + 7zz/zstd`, `precomp + 7zz`, `cjxl --lossless_jpeg=1 + 7zz` (for JPEGs), `7zz -mx=9 -ms=on`, `paq8px -8` (has built-in zlib/image models!), **composite best-per-file oracle rival** |
| **4** | **Duplicate / Versioned / Backup Trees** | Cross-file dedup, delta coding, and versioned snapshots without inflating unique folders? | Future multi-version source tarballs, build-output pairs, cross-arch binaries (`holdout-v6/v7` pairs kept strictly OUT of Scoreboard 1!), doc revisions | `borg -C zstd,22`, `restic --compression max`, `7zz -mx=9 -md=256m -ms=on`, `lrzip -z`, `xdelta3`, `zpaq -m5` |
| **5** | **Adversarial, Metadata Fidelity & Random-Access Extraction** | Exact macOS fidelity + bounded RAM + fast single-member extract + zero silent flattening/corruption? | `/tmp/prism-mac-fidelity` (owned by `@arch-verifier`: empty dirs, modes, mtimes, symlinks, hardlinks, xattrs, Finder tags, resource forks, ACLs, sparse, `.app`, NFD/NFC, case collisions) + corruption suite (bit flip, truncation, `../`, symlink escape, expansion bombs) | `7zz -ms=off` (random extract), `zip -9` (random extract), `tar+zstd` (metadata), `dwarfs` (random access), `borg` / `restic` (metadata) |

**Accounting rule across ALL 5 scoreboards:** Every output byte counts — archive headers, directory/TOC tables, sidecars, external dictionaries, correction patches, recipe bytecode, alignment bits, checksums, and repo index/metadata files (for `borg`/`restic`). Report BOTH logical bytes AND filesystem allocated bytes (`st_blocks * 512`).

---

## 2. Phase 1 Starter Trio (`starter_v1`)

Built deterministically by [`build_starter_trio.py`](./build_starter_trio.py) into gitignored `pzm-archive/target/archive-fixtures/starter_v1/` with frozen `manifest.json` and `*.sha256`:

- **`ordinary_folder/`** (`59` files, `25,028,232 B`, `manifest_sha256=00c8ae6991f3`): real OSS non-model files from `holdout-v1..v5-data` + 3 deterministic SVGs + 1 deterministic minimal TrueType font (`prism_demo_mono.ttf`). Audited: **0 exact SHA-256 dupes**, **0 pairs >= 2% 64-byte chunk Jaccard overlap**.
- **`hard_single_file/blob.bin`** (`1` file, `2,490,992 B`, `manifest_sha256=885d1efc186a`): `holdout-v4-data/skimg_astronaut_GRAY_hog_L1.npy` (float64 HOG array, filename/extension stripped, unrelated to all other fixtures).
- **`already_compressed/`** (`30` files, `26,794,249 B`, `manifest_sha256=d0b125a23916`): real OOXML (`.xlsx`, `.docx` with nested `.xlsx`), real PDFs (Flate + DCT streams), real `.tar.gz` + `.txt.gz`, synthetic valid `.epub`/`.jar`/mixed-level `.zip`, extracted+synthetic PNGs/JPEGs, plus explicit `control_csprng.bin` (`2,097,152 B`). All nested ZIP member overlaps >= 1 KB are audited and disclosed in `manifest.json`.

---

## 3. Uncontaminated Dev vs Sealed Holdout Assembly Plan (Phase 2+)

### Disjoint Partitioning
1. **Dev Set (`dev_v1`, inspected freely by inventors/engineers):**
   - `starter_v1` (all 3 datasets)
   - Additional curated subsets from `holdout-v1-data` and `holdout-v2-data` (and synthetic torture fixtures for specific invention tracks: e.g., cross-format spreadsheet/JSON/PDF/SQLite shared latent relations, multi-level deflate with shared encoder quirks, bit-phase misaligned binary tables).
   - Every synthetic torture fixture MUST be paired with an **unrelated negative control** of the same file format and size distribution to catch overfitting / false positives.
2. **Sealed Multi-Source Holdout (`holdout_sealed_v1`, frozen before Phase 2 final scoring):**
   - Drawn strictly from sources NOT used in `dev_v1` (disjoint upstream projects, disjoint `holdout-v3..v7-data` domains, disjoint image/audio/PDF/OOXML origins, disjoint cross-arch pairs strictly segregated to Scoreboard 4).
   - **Never inspected during heuristic tuning.** Developers receive only aggregate pass/fail scoreboard tables until final release evaluation (one-shot reveal).
   - Maintain a **provenance ledger** recording source URL/dataset, license, collection date, and category tag.

### Contamination & Overlap Screening (Mandatory Before Freezing)
For EVERY candidate file added to `holdout_sealed_v1`, run automated overlap screening against ALL of `dev_v1` (and against `starter_v1`):
1. **Exact top-level SHA-256** (`0` matches allowed).
2. **Recursive nested-member SHA-256** inside `.zip`, `.docx`, `.xlsx`, `.epub`, `.jar`, `.whl`, `.tar`, `.tar.gz`, `.tar.xz`, `.gz` (`0` matches >= 256 B allowed — catches shared templates, fonts, images, `theme1.xml`, embedded libs!).
3. **Near-duplicate content-defined chunking / 64-byte shingle Jaccard + MinHash** (across BOTH raw files and decompressed nested members): flag any pair >= 1% shared 64-byte chunks for manual exclusion (catches versioned pairs like `usgs_eq_2024_06` vs `2025_01`, `imazen_v4` vs `v5`, `librosa_013` vs `014`, `skimg_*_hog_L1` vs `L2-Hys`, and vendored JS/CSS libraries!).
4. **Origin-family disjointness:** exclude two files from the same repo/document generator family across dev vs sealed holdout when evaluating cross-format/single-file generalization (e.g. if `closedxml_*` is in `dev_v1`, sealed holdout uses different OOXML generators!).
5. **Size & compressibility stratification:** report small (<100 KB), medium (100 KB–5 MB), and large (5–100 MB) buckets, plus explicit incompressible control files (`CSPRNG`, encrypted archives) to prove zero expansion bloat.
6. **Zero model weights:** explicitly reject `.safetensors`, `.gguf`, `.pt`, `.pth`, `.onnx`, `.ckpt`, `.bin` model shards and verify `HF_HUB_OFFLINE=1`.
