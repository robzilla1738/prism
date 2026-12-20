# Sealed `holdout-v3` Multi-GB Evaluation Corpus

> **QUARANTINE — STRICTLY SEALED:** Do **NOT** inspect, tune against, or run Prism or automated research tools (`lab/prism_research/*`) on `target/holdout-v3-data/` until Phase 8 is frozen and tagged! This corpus has only been downloaded, header-checked, and SHA-256-verified against [`manifest.tsv`](manifest.tsv).

## Summary

- **Files:** `207` real-world files (`2,735,102,925 B` = **`2.547 GiB`**)
- **Taxonomy:** **`21` categories**, **`198` `source_group`s**, **`83` providers**
- **Licenses:** Permissive / public-domain / CC-BY-4.0 / Unicode-3.0 only (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `ISC`, `CC0-1.0`, `CC-BY-4.0`, `PD`, `US-Gov-PD`, `PSF-2.0`, `PostgreSQL`, `Unicode-3.0`).
- **Rejected during license audit (excluded):** `coinmetrics/data` (CC-BY-NC-4.0), `py-pdf/sample-files` (CC-BY-SA-4.0), `UniversalDependencies/*` (CC-BY-SA / BY-NC-SA), `adambom/dictionary` (Gutenberg-derived), `johan/world.geo.json` (unclear legal status), `gnu_awk.html` (GFDL), `git-scm.com` docs (GPLv2).
- **Programmatic zero-leakage verification:** Verified via `lab/realworld/v7_bench/fetch_holdout_v3.py --validate-manifest` against ALL 5 prior manifests (`production`, `speed`, `nontable`, `holdout-v1`, `holdout-v2`) and ALL 8 local cached corpus directories (`228` SHA-256 hashes, `186` URLs, `134` repo/npm keys, `69` provider IDs) — **0 collisions**.
  - Cross-repo duplicate detector caught and removed 2 byte-identical BMPs (`imgrs_Core_4_Bit.bmp`, `imgrs_Core_8_Bit.bmp`) that matched `imazen_core_{4,8}bit.bmp` in `holdout-v2`.
  - Near-duplicate audit replaced 9 Natural Earth country-POV GeoJSON variants with 12 distinct vector layers, removed redundant `chinook_autoinc.sqlite` and 2 older Ft Belvoir `.gpkg` revisions (adding `nga_rivers.gpkg`), and dropped 6 bit-depth-rescaled `jxl_flower_small.g.depth*.pgm` clones.

## Category Breakdown

| Category | Files | Raw Bytes | Notes |
|---|---:|---:|---|
| `ml_tensors` | 10 | 1,221,837,916 | Pinned Hugging Face `model.safetensors` (MiniLM, BGE, ALBERT, SmolLM2-135M, Pythia-70M, DistilBERT, Whisper-tiny, ResNet18, MobileNetV3, ViT-tiny) |
| `numeric_arrays` | 4 | 420,829,568 | QuickDraw CC-BY-4.0 `.npy` bitmaps (`cat`, `airplane`, `bicycle`, `house`) |
| `bin_x86_64` | 7 | 249,224,120 | `ruff`, `uv`, `duckdb`, `typst`, `gh`, `fzf`, `zoxide` |
| `incompressible` | 5 | 208,695,399 | Release `.tar.gz`/`.tar.xz` archives (`nushell`, `duckdb`, `uv`, `typst`, `gh`) |
| `bin_arm64` | 6 | 172,382,112 | `ruff`, `uv`, `duckdb`, `typst`, `fzf`, `zoxide` |
| `geojson_gis` | 13 | 168,174,457 | 13 distinct Natural Earth 10m layers (countries, states, counties, airports, coastline, glaciated, lakes, places, ports, railroads, rivers, time zones, urban areas) |
| `archives_tar` | 4 | 86,282,240 | Uncompressed source `.tar` (`tokio`, `caddy`, `prometheus`, `fastapi`) |
| `bin_wasm` | 8 | 60,439,493 | `esbuild`, `source-map`, `tiktoken`, `brotli-wasm`, `duckdb-mvp`, `zstd-wasm`, `blake3`, `zxing` |
| `logs_jsonl` | 13 | 31,452,243 | `elastic/examples` Apache/auth/Kafka/GC/server logs |
| `databases` | 6 | 51,919,872 | `Chinook`, `Northwind`, 4 distinct NGA GeoPackages (`.gpkg` SQLite3) |
| `raster_raw` | 9 | 15,567,265 | `libjxl` PGM/PNM/PFM + `image-rs` BMP/TGA |
| `web_json` | 8 | 13,153,067 | OpenAPI JSON/YAML (`openai`, `slack`, `adyen`, `digitalocean`) |
| `tables_csv_tsv` | 15 | 8,900,971 | `plotly/datasets` diverse non-finance CSVs |
| `prose` | 7 | 5,695,833 | Non-Gutenberg PD/MIT (`kjv.txt`, MIT Shakespeare HTMLs, FastAPI EN docs) |
| `docs_compressed` | 11 | 5,552,507 | `apache/parquet-testing` + US-Gov-PD `CDOC-110hdoc50.pdf` + `pdfobject_sample.pdf` |
| `web_css_js_min` | 22 | 5,546,552 | 22 fresh jsDelivr npm JS/CSS bundles (React 19, Preact, Prism, DOMPurify, Luxon, PapaParse, Fuse, Pako, fflate, js-yaml, markdown-it, Ramda, Immutable, Socket.IO, Tailwind, Materialize, Primer, Tachyons, Pure, Animate, Lucide) |
| `web_html` | 7 | 5,340,760 | Python 3.12, Rust 1.83, NumPy 2.1, Zig 0.13, LLVM LangRef, PostgreSQL 17, US Constitution |
| `audio_pcm` | 14 | 3,224,486 | `scipy` 32/64-bit float & int WAVs + `GoogleChromeLabs/web-audio-samples` + `mdn/webaudio-examples` |
| `multilingual_utf8` | 23 | 496,512 | Unicode CLDR JSON (`Unicode-3.0`) + FastAPI MIT docs across Latin & non-Latin scripts (`ar`, `de`, `el`, `es`, `fi`, `fr`, `he`, `hi`, `ja`, `ko`, `pt`, `ru`, `th`, `tr`, `uk`, `vi`, `zh`) |
| `source_code` | 11 | 261,958 | `tokio`, `react`, `neovim`, `caddy`, `prometheus`, `arrow`, `polars` |
| `financial_ts` | 4 | 125,594 | `plotly/datasets` Apple/Tesla/GDP financial time-series CSVs |

*(Caveat: 4 tiny-file omissions and HTTP 404s during initial discovery are logged in `target/w-inmem/h3_build_report.json`; raw bytes stay out of git in `target/holdout-v3-data/`. US Treasury API timed out from this host; no financial tick API substituted. Note: `imgrs_bottom_left.tga` and `imgrs_bottom_right.tga` are distinct SHA-256 orientations of the same small TGA test graphic.)*

## Exact Reproduction & Validation

```bash
python3 lab/realworld/v7_bench/fetch_holdout_v3.py \
  --manifest lab/realworld/holdout-v3/manifest.tsv \
  --out-dir target/holdout-v3-data \
  --exclude-manifests \
    lab/realworld/production/manifest.tsv \
    lab/realworld/speed/manifest.tsv \
    lab/realworld/nontable/manifest.tsv \
    lab/realworld/holdout-v1/manifest.tsv \
    lab/realworld/holdout-v2/manifest.tsv \
  --exclude-dirs \
    target/field-fresh target/more-stations target/nontable \
    target/text.uZhazno8 target/evidence/silesia.raw target/w-inmem/dev-extra \
    target/holdout-v1-data target/holdout-v2-data
```
