# Sealed `holdout-v5` Corpus (Phase 10 One-Shot Unseen Evaluation)

> **STRICT QUARANTINE RULE:** `holdout-v5` is **100% SEALED** until `phase10-checkpoint` is committed, tagged, and pushed. **ZERO** Prism compression/decompression, profiling, `prism-search`, or automated-research runs may read `target/holdout-v5-data/` prior to the frozen one-shot Phase 10 evaluation.

## Corpus Summary

- **Files:** **`230`** real files (`extra_files=0`, **`230/230` SHA-256 + byte size verified on disk** in `target/holdout-v5-data/`).
- **Total raw size:** **`5,758,324,690 B` (`5.363 GiB`)**.
- **`excl. ml_tensors` raw size:** **`2,359,169,966 B` (`2.197 GiB`)** across 21 non-ML categories (rich multi-GB breadth across executables, source tarballs, archives, OpenAPI/JSON, NetCDF scientific data, GeoJSON, CSV/TSV, WASM, logs, docs, audio, raster, web, source code, prose, multilingual UTF-8).
- **Splits:** `<= 4 MiB`: `144` files; `> 4 MiB`: `86` files; `<= 8 MiB`: `166` files.
- **Categories:** `22` (`archives_tar` 6, `audio_pcm` 12, `bin_arm64` 11, `bin_wasm` 5, `bin_x86_64` 12, `databases` 3, `docs_compressed` 12, `financial_ts` 4, `geojson_gis` 15, `incompressible` 5, `logs_jsonl` 11, `ml_tensors` 8, `multilingual_utf8` 21, `numeric_arrays` 2, `prose` 6, `raster_raw` 12, `scientific_med_ind` 10, `source_code` 17, `tables_csv_tsv` 16, `web_css_js_min` 24, `web_html` 9, `web_json` 9).
- **Independence:** `201` `source_group`s, `95` fresh providers, **0 collisions** against ALL **9 prior manifests** (`production`, `production/linux`, `production/linux-initial`, `nontable`, `speed`, `holdout-v1`, `holdout-v2`, `holdout-v3`, `holdout-v4`) and **7 local data dirs** (`holdout-v1..v4-data`, `text`, `ten`, `m5`) — checked against `655` SHAs / `614` URLs / `263` normalized repos / `233` providers.
- **Licenses (permissive / PD / CC-BY only):** `MIT` (100), `Apache-2.0` (60), `BSD-3-Clause` (25), `CC-BY-4.0` (22), `Zlib` (11), `Unlicense` (8), `BSD-2-Clause` (1), `CC0-1.0` (1), `ISC` (1), `PSF-2.0` (1).

## Rejected Candidates (Audited & Excluded)

- **Non-permissive / unclear licenses:** `bigscience/bloom-560m` (`bigscience-bloom-rail-1.0`), `stabilityai/stable-code-3b` (`other`), `apple/aimv2-large-patch14-224` (`apple-amlr`), `dr5hn/countries-states-cities-database` & `mledoze/countries` (`ODbL-1.0`), `redis/redis` (tri-license), `aubio/aubio` & `spotify/pedalboard` (`GPL`), `libsndfile/libsndfile` & `libvips/libvips` (`LGPL-2.1`), `grafana/loki` (`AGPL-3.0`), `jwasham/coding-interview-university` (`CC-BY-SA-4.0`), `@resvg/resvg-wasm` / `lightningcss-wasm` / `vectordotdev/vector` / `helix-editor/helix` (`MPL-2.0`), `jszip` (`MIT OR GPL-3.0-or-later`), `meilisearch/meilisearch` & `surrealdb/surrealdb` (`NOASSERTION`).
- **Excluded pattern / provider collisions:** `@sqlite.org/sqlite-wasm` (matched `/sqlite\.org/`), `godotengine/godot-demo-projects` (excluded provider `godotengine`), `distilbert/distilgpt2` (excluded repo).

## Reproduce / Validate

```bash
python3 lab/realworld/v7_bench/fetch_holdout_v5.py \
  --manifest lab/realworld/holdout-v5/manifest.tsv \
  --validate-manifest \
  --exclude-manifests \
    lab/realworld/production/manifest.tsv \
    lab/realworld/production/linux/manifest.tsv \
    lab/realworld/production/linux-initial/manifest.tsv \
    lab/realworld/nontable/manifest.tsv \
    lab/realworld/speed/manifest.tsv \
    lab/realworld/holdout-v1/manifest.tsv \
    lab/realworld/holdout-v2/manifest.tsv \
    lab/realworld/holdout-v3/manifest.tsv \
    lab/realworld/holdout-v4/manifest.tsv \
  --exclude-dirs \
    target/holdout-v1-data target/holdout-v2-data target/holdout-v3-data target/holdout-v4-data \
    lab/realworld/text lab/realworld/ten lab/realworld/m5

# Download & verify all 230 SHA-256 digests (only when authorized to materialize):
python3 lab/realworld/v7_bench/fetch_holdout_v5.py \
  --manifest lab/realworld/holdout-v5/manifest.tsv \
  --out-dir target/holdout-v5-data
```
