# Sealed `holdout-v4` Multi-GB Evaluation Corpus

> **QUARANTINE — STRICTLY SEALED:** Do **NOT** inspect, tune against, or run Prism or automated research tools (`lab/prism_research/*`) on `target/holdout-v4-data/` until `phase9-checkpoint` is frozen and tagged! This corpus has only been downloaded, header-checked, and SHA-256-verified against [`manifest.tsv`](manifest.tsv).

## Summary

- **Files:** `227` real-world files (`4,496,165,914 B` = **`4.187 GiB`**)
- **Taxonomy:** **`22` categories**, **`208` `source_group`s**, **`81` providers**
- **Licenses:** Permissive / public-domain / CC0 / MIT / MIT-CMU / BSD / Apache-2.0 / ISC / Unlicense / US-Gov-PD only.
- **Rejected during license audit (excluded):** `rois-codh/kmnist` (CC-BY-SA-4.0), `vitejs/docs-cn` (CC-BY-NC-SA-4.0), `PublicaMundi/MappingAPI` (no LICENSE), `python/python-docs-zh-cn` (no top-level LICENSE).
- **Programmatic zero-leakage verification:** Verified via `lab/realworld/v7_bench/fetch_holdout_v4.py --validate-manifest` against ALL 6 prior manifests (`production`, `speed`, `nontable`, `holdout-v1`, `holdout-v2`, `holdout-v3`) and ALL 9 local cached directories (`435` SHA-256 hashes, `390` URLs, `179` repo/npm keys incl. `codeload.github.com` & `huggingface.co`, `152` provider IDs) — **0 collisions**. **227/227** cached files SHA-256-verified on disk in `target/holdout-v4-data/`.

## Category Breakdown

| Category | Files | Raw Bytes | Notes |
|---|---:|---:|---|
| `archives_tar` | 5 | 399,452,160 | Uncompressed source `.tar` (`starship`, `just`, `difftastic`, `alacritty`, `biome`) |
| `audio_pcm` | 17 | 3,083,678 | `pytorch/audio` BSD-2-Clause WAVs (non-VCTK) |
| `bin_arm64` | 6 | 219,658,338 | `starship`, `just`, `yazi`, `zellij`, `difft`, `lazygit` |
| `bin_wasm` | 7 | 32,474,822 | `canvaskit`, `@swc/wasm-web`, `@jsquash/{webp,png,jpeg}`, `rapier2d`, `mediainfo` |
| `bin_x86_64` | 8 | 452,279,496 | `starship`, `eza`, `just`, `yazi`, `zellij`, `difft`, `biome`, `bun` |
| `databases` | 2 | 6,012,928 | `datasette` `spatialite.db`, `sakila_master.db` (SQLite3) |
| `docs_compressed` | 11 | 32,443,956 | `dask/fastparquet` `.parquet` + US Fed Stability Report PDF + Census `p60-282.pdf` |
| `financial_ts` | 4 | 984,154 | `QuantConnect/Lean` USA daily equity OHLCV CSVs (`aaa`, `aapl`, `aig`, `bac`) |
| `geojson_gis` | 16 | 9,631,378 | `deutschlandGeoJSON`, `unitedstates/districts`, `Turfjs/turf` |
| `incompressible` | 4 | 141,582,708 | Release archives (`bun`, `zellij`, `yazi`, `difft`) |
| `logs_jsonl` | 10 | 57,221 | `fluent/fluent-bit`, `opentelemetry-collector-contrib` |
| `ml_tensors` | 10 | 3,087,907,296 | Pinned Hugging Face `model.safetensors` (`Qwen2.5-0.5B`, `bert-base-uncased`, `roberta-base`, `flan-t5-small`, `vit-base-p16`, `e5-small-v2`, `swin-tiny`, `resnet-50`, `snowflake-arctic-embed-xs`, `gte-small`) |
| `multilingual_utf8` | 20 | 8,859,888 | `godotengine/godot` MIT `.po` translations (Latin & non-Latin scripts) |
| `numeric_arrays` | 4 | 5,193,972 | `scikit-image` BSD-3-Clause `.npy` arrays |
| `prose` | 6 | 226,714 | Standard Ebooks CC0/PD chapters + Apache Spark docs |
| `raster_raw` | 21 | 390,350 | `OpenImageIO/oiio-images` + `Pillow` BMP/PPM/PGM/TGA/TIFF |
| `scientific_med_ind` | 10 | 2,120,006 | `pydicom/pydicom-data` medical DICOM `.dcm` (incl. 3 raw JPEG-LS `pegls v1.2` `.dcm` files) |
| `source_code` | 17 | 128,336 | `starship`, `just`, `difftastic`, `alacritty`, `etcd`, `traefik`, `django` |
| `tables_csv_tsv` | 13 | 83,057,914 | `rfordatascience/tidytuesday` CC0-1.0 2024 CSVs |
| `web_css_js_min` | 22 | 3,627,155 | 22 fresh jsDelivr npm JS/CSS bundles (Svelte 5, Redux, Immer, MobX, Decimal, BigNumber, MathJS, Pixi, Cytoscape, Konva, Paper, Matter, Howler, Sortable, MiniSearch, Protobuf, UIkit, Spectre, Chota, Water, MVP, Semantic UI) |
| `web_html` | 7 | 1,634,999 | Django 5.1, scikit-learn 1.5, pandas 2.2, CMake 3.31, Julia 1.11, Elixir 1.17, Sphinx |
| `web_json` | 7 | 5,358,445 | OpenAPI/JSON specs (`twilio`, `square`, `box`, `netlify`) |

*(Skipped tiny/dup candidates logged honestly in `target/w-inmem/h4_build_report.json`.)*

## Exact Reproduction & Validation

```bash
python3 lab/realworld/v7_bench/fetch_holdout_v4.py \
  --manifest lab/realworld/holdout-v4/manifest.tsv \
  --out-dir target/holdout-v4-data \
  --exclude-manifests \
    lab/realworld/production/manifest.tsv \
    lab/realworld/speed/manifest.tsv \
    lab/realworld/nontable/manifest.tsv \
    lab/realworld/holdout-v1/manifest.tsv \
    lab/realworld/holdout-v2/manifest.tsv \
    lab/realworld/holdout-v3/manifest.tsv \
  --exclude-dirs \
    target/field-fresh target/more-stations target/nontable \
    target/text.uZhazno8 target/evidence/silesia.raw target/w-inmem/dev-extra \
    target/holdout-v1-data target/holdout-v2-data target/holdout-v3-data
```
