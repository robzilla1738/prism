# `holdout-v1` Pre-Registered Unseen Evaluation Plan

Status: **PLAN ONLY — ZERO HOLDOUT BYTES DOWNLOADED, INSPECTED, OR BENCHMARKED.**

This plan locks the acquisition rules, exclusion list, category matrix, manifest schema, and post-freeze run protocol for Prism's independent unseen evaluation (`holdout-v1`) **before** Phase 5 code freezes. No file listed or targeted by this plan may be fetched, inspected, hashed, or benchmarked until Phase 5 (`PZS\x07`) is frozen at a tagged commit.

## 1. Anti-Leakage Rules

1. **Pre-freeze quarantine:** Zero holdout bytes enter the workspace or any benchmark/test before the Phase 5 freeze commit tag exists.
2. **One-shot evaluation:** Run the frozen binary once per holdout file. Publish every file result alongside per-category and overall summaries, including losses, slowdowns, bail-outs, and outliers.
3. **Relabeling on tune:** If any `holdout-v1` result informs a heuristic, threshold, magic table, parameter, transform, or bug fix, that file **and its entire `source_group`** immediately become `dev` data forever. Subsequent claims require a newly acquired `holdout-v2` with fresh unseen sources.
4. **No cross-file or corpus tuning:** Every file is compressed independently with zero file-name hints, zero shared dictionaries, zero pre-trained external tables, and zero information about other files.
5. **Licensing:** Permissive or public-domain licenses only: `CC0-1.0`, `PD` / `US-Gov-PD`, `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `OGL-v3`, `CC-BY-4.0` (with attribution). Reject GPL-only corpora where redistribution is ambiguous, proprietary binaries, or unlicensed scrapes.
6. **Provider independence:** Within any category, prefer **distinct upstream providers, repositories, schemas, and time periods** (`>= 3` distinct `source_group` values per category). Never let one large file silently dominate a category aggregate without also reporting ex-largest and median/per-file results.

## 2. Explicit Dev / Regression Exclusions (DO NOT REUSE)

`fetch_holdout_v1.py --validate-manifest` checks every candidate against both built-in exclusion patterns and existing dev manifests. All of the following are permanently `dev` / regression data:

| Dev set | Excluded providers, repositories, schemas, stations, and time periods |
|---|---|
| `tables_prod` (`lab/realworld/production/manifest.tsv`) | `transport.data.gouv.fr` / `cellar-c2.services.clever-cloud.com` GTFS `stop_times.txt` (`80431` Nancy, `83881` Ycéo); UCI ML `275` Bike Sharing (`hour.csv`); UCI ML `381` Beijing PM2.5; NOAA NCEI USCRN `CRNH0203` (2023 Aleknagik); NOAA CO-OPS `api.tidesandcurrents.noaa.gov` (`8518750`, `8771450`, `9414290`, Jan 2024 `predictions` & `water_level`); UK Environment Agency Hydrology rainfall `environment.data.gov.uk/hydrology` (`589359`, `435510`, `603111`, `376412`, `031555`, 2024); ECCC MSC GeoMet `api.weather.gc.ca/collections/climate-hourly` (`6158731` Toronto, `7025251` Montréal, 2024). |
| `tables_ctrl` (`lab/realworld/speed/manifest.tsv`) | All NOAA CO-OPS `predictions` and `water_level` responses (excl. stations `9447130`, `8443970`, `8724580`, Jul 2025, and the entire CO-OPS API schema). |
| `web_dev` (`lab/realworld/web_assets_sources.txt`) | `twbs/bootstrap`, `mrdoob/three.js`, `simdjson/simdjson` (`citm_catalog.json`, `twitter.json`), `whatwg/html`. |
| `web_hold` (`lab/realworld/text/holdout.txt`) | `jquery@3.7.1`, `lodash@4.17.21`, `vue@3.5.13`, `bulma@1.0.2`, `world-countries@5.1.0`, `rfc-editor.org/rfc/rfc9110.html` (all previously inspected). |
| `nontable` (`lab/realworld/nontable/manifest.tsv`) | `team-charls/charls` (`tulips-gray-8bit-512-512.pgm`), `opencv/opencv_extra` (`ordinary.bmp`, `group_1_640x480_VGA.pgm`, `QCIF_00.bmp`), `libjpeg-turbo` (`testorig.ppm`), Project Gutenberg `#1342` (`pg1342.txt`), `sqlite.org` (`sqlite-tools-win-x64-3450300.zip` / `sqlite3.exe`), `r0k.us/graphics/kodak` (entire Kodak PhotoCD set). |
| `silesia` | Complete Silesia corpus (`dickens`, `mozilla`, `mr`, `nci`, `ooffice`, `osdb`, `reymont`, `samba`, `sao`, `webster`, `xml`, `x-ray`) and `silesia.raw`. |
| `dev_extra` (`lab/realworld/v7_bench/gen_dev_extra.py`) | Any output from `gen_dev_extra.py` (seeds `20261221`–`20261230`), Prism's own source tree or compiled binaries (`robzilla1738/prism`). |

Note: Excluding **entire providers/schemas** where feasible (e.g. zero NOAA, zero UK EA Hydrology, zero ECCC `climate-hourly`, zero GTFS `stop_times.txt`, zero `opencv_extra`, zero Kodak, zero Silesia) ensures `holdout-v1` tests true out-of-distribution generalization rather than station/version transfer.

## 3. Category Matrix (15 Categories, Target 58–66 Files)

All files must be acquired **after** Phase 5 freeze, complete and unmodified (no hand-trimming), spanning small (`< 64 KiB`), medium (`64 KiB–4 MiB`), and large (`4–32 MiB`) sizes.

| Category | Min files | Target size span | Allowed source profile (strictly disjoint from Section 2) |
|---|---:|---|---|
| `prose` | 4 | 80 KiB–5 MiB | Public-domain / CC0 long-form English prose from distinct non-#1342 works (e.g. court opinions, treaties, technical manuals, non-Austen archives, Wikibooks/Internet Archive PD scans) |
| `web_html` | 4 | 50 KiB–4 MiB | Unminified HTML pages/specs from distinct OSS docs or government sites (excl. WHATWG, RFC 9110) |
| `web_css_js_min` | 5 | 40 KiB–1.5 MiB | Minified CSS & JS from distinct MIT/BSD/Apache OSS packages (excl. Bootstrap, jQuery, Lodash, Vue, Bulma, Three.js) |
| `web_json` | 5 | 50 KiB–8 MiB | Diverse real JSON schemas: GeoJSON, OpenAPI/Swagger, package registry metadata, civic API dumps (excl. simdjson benchmarks, world-countries) |
| `multilingual_utf8` | 4 | 80 KiB–4 MiB | Non-ASCII UTF-8 corpora across >= 3 scripts (e.g. CJK, Cyrillic, Arabic, Greek, Devanagari) under PD/CC0/CC-BY-4.0/MIT |
| `source_code` | 5 | 100 KiB–4 MiB | Real source files across C, Python, Go, TypeScript, SQL/Java from distinct MIT/Apache/BSD repos (excl. Prism & Section 2 repos) |
| `logs_jsonl` | 4 | 250 KiB–12 MiB | Real public NDJSON/JSONL event streams and server/build/syslog text logs (no synthetic generators) |
| `tables_csv_tsv` | 6 | 150 KiB–15 MiB | Real CSV/TSV tables from **non-NOAA, non-EA, non-ECCC, non-GTFS, non-UCI-275/381** providers (e.g. USGS earthquakes, UK ONS/data.gov.uk non-hydrology, NYC Open Data, NASA Exoplanet Archive TSV, BLS/Census, Eurostat, World Bank) |
| `bin_arm64` | 3 | 300 KiB–10 MiB | Release ARM64 Mach-O or ELF executables from distinct MIT/Apache/BSD OSS projects (excl. Prism) |
| `bin_x86_64` | 3 | 300 KiB–10 MiB | Release x86-64 ELF/PE executables from distinct MIT/Apache/BSD OSS projects (excl. SQLite 3.45.3) |
| `bin_wasm` | 3 | 50 KiB–4 MiB | Real compiled `.wasm` modules from distinct MIT/Apache/BSD OSS packages |
| `raster_raw` | 5 | 64 KiB–12 MiB | Raw uncompressed PGM (include >= 1 16-bit), PPM, and BMP images from distinct suites (excl. CharLS, opencv_extra, libjpeg-turbo, Kodak) |
| `audio_pcm` | 4 | 500 KiB–16 MiB | Uncompressed CC0/PD PCM `.wav` recordings (include 16-bit & 24-bit, mono & stereo, speech & music/field recording) |
| `numeric_arrays` | 4 | 250 KiB–16 MiB | Real scientific binary `f32`/`f64`/`i16`/`i32` arrays (e.g. seismic, EEG, bathymetry, ML weight/sensor dumps; PD/CC0/MIT/BSD) |
| `docs_and_incomp` | 4 | 250 KiB–8 MiB | 2 already-compressed/container real documents (e.g. PDF, JPEG/PNG/EPUB/ZIP) + 2 incompressible controls (CSPRNG or authenticated ciphertext generated once with a documented post-freeze seed != `20261221`..`20261230`) |

Total target: **63+ files** across **15 categories** (note: optionally split `docs_compressed` and `incompressible` into separate categories in the manifest — both are supported by `fetch_holdout_v1.py`).

## 4. Manifest TSV Schema (`manifest.tsv`)

Tab-separated UTF-8 file with exact header:

```text
file	category	bytes	sha256	url	member	license	source_group	provider	collected_utc	split
```

| Column | Rules |
|---|---|
| `file` | Flat basename only (no `/`, `\`, `..`), unique across manifest |
| `category` | One of the 15 Section 3 categories (or `docs_compressed` / `incompressible`) |
| `bytes` | Exact decimal byte length of the extracted file (`> 0`) |
| `sha256` | Lowercase 64-hex SHA-256 of the **extracted file bytes** |
| `url` | Pinned immutable `https://` URL (commit SHA, versioned release, or bounded API date query) |
| `member` | `-` for direct URL bytes, or exact archive member path inside `.zip`/`.tar.gz`/`.tgz`/`.gz` (`.gz` uses `gz:<name>` or `-`) |
| `license` | Permissive/PD SPDX or tag: `CC0-1.0`, `PD`, `US-Gov-PD`, `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `OGL-v3`, `CC-BY-4.0` |
| `source_group` | Short ID grouping files from the same dataset/release/archive (used to check concentration & enforce relabel-on-tune) |
| `provider` | Upstream domain/organization name (used for independence audit) |
| `collected_utc` | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) when pinned |
| `split` | Must be `holdout_v1` |

## 5. Post-Freeze Execution Protocol

```bash
# 1. Confirm Phase 5 is frozen and tagged (e.g. phase5-checkpoint).
git describe --tags --exact-match

# 2. Validate manifest offline (anti-leakage, schema, licenses, duplicates, zero network).
python3 lab/realworld/v7_bench/fetch_holdout_v1.py \
  --manifest lab/realworld/v7_bench/holdout_v1_manifest.tsv \
  --validate-manifest \
  --dev-manifests lab/realworld/production/manifest.tsv lab/realworld/speed/manifest.tsv lab/realworld/nontable/manifest.tsv

# 3. Acquire and SHA-256-verify all holdout files ONCE into target/holdout-v1/.
python3 lab/realworld/v7_bench/fetch_holdout_v1.py \
  --manifest lab/realworld/v7_bench/holdout_v1_manifest.tsv \
  --out-dir target/holdout-v1 \
  --dev-manifests lab/realworld/production/manifest.tsv lab/realworld/speed/manifest.tsv lab/realworld/nontable/manifest.tsv

# 4. Build standalone in-memory harness against frozen Phase 5 tag.
bash lab/realworld/v7_bench/build_inmem.sh --v7 target/w-inmem-p5

# 5. Run uncontended single-thread benchmark (no other builds/agents active).
./target/w-inmem-p5/inmem_bench \
  --manifest lab/realworld/v7_bench/holdout_v1_manifest.tsv \
  --data-dir target/holdout-v1 \
  --rounds 5 --warmup 1 --seed 20261299 \
  --codecs v7:auto,v7:ultra,zstd:3,zstd:19,zstd:22,br:5,br:11,lz4:1,xz:6 \
  --csv lab/realworld/v7_bench/evidence/holdout_v1/results.csv \
  --summary lab/realworld/v7_bench/evidence/holdout_v1/summary.md

# 6. Optional multi-thread sweep on files >= 1 MiB (same harness, explicit -T N).
./target/w-inmem-p5/inmem_bench --threads 8 \
  --manifest lab/realworld/v7_bench/holdout_v1_manifest.tsv \
  --data-dir target/holdout-v1 \
  --rounds 3 --warmup 1 --seed 20261299 \
  --codecs v7:auto,v7:ultra,zstd:3,zstd:19,zstd:22 \
  --csv lab/realworld/v7_bench/evidence/holdout_v1/results_t8.csv \
  --summary lab/realworld/v7_bench/evidence/holdout_v1/summary_t8.md
```

Additional mandatory checks alongside Step 5:
- Verify CLI file-mode and `stdin -> stdout` streaming SHA-256 parity on `holdout-v1`.
- Record machine specs, OS, `rustc` version, competitor library versions (`zstd`, `brotli`, `lz4`, `xz`), git commit SHA/tag, and any concurrent load caveat.
- Never tune on any `holdout-v1` file without relabeling it and its `source_group` to `dev` in the next revision.
