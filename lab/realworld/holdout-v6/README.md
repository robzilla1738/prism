# Sealed `holdout-v6` Corpus (Phase 11 One-Shot Unseen Evaluation)

> **STRICT QUARANTINE RULE:** `holdout-v6` is **100% SEALED** until `phase11-checkpoint` is committed, tagged, and pushed. **ZERO** Prism compression/decompression, profiling, `prism-search`, or automated-research runs may read `target/holdout-v6-data/` prior to the frozen one-shot Phase 11 evaluation.

## Corpus Summary

- **Files:** **`234`** real files (`extra_files=0`, **`dup_urls=0`**, **`234/234` SHA-256 + byte size verified on disk** in `target/holdout-v6-data/`).
- **Total raw size:** **`5,638,452,953 B` (`5.251 GiB`)**.
- **Balanced 50/50 ML vs non-ML split:** `ml_tensors` = `2,825,192,653 B` (`2.631 GiB`, `50.1%`); **`excl. ml_tensors` = `2,813,260,300 B` (`2.620 GiB`, `49.9%` across 21 non-ML categories)**.
- **Splits:** `<= 4 MiB`: `171` files; `> 4 MiB`: `63` files; `<= 8 MiB`: `182` files.
- **Categories (`22`):** `archives_tar` 6, `audio_pcm` 11, `bin_arm64` 15, `bin_wasm` 4, `bin_x86_64` 15, `databases` 6, `docs_compressed` 17, `financial_ts` 5, `geojson_gis` 10, `incompressible` 5, `logs_jsonl` 9, `ml_tensors` 6, `multilingual_utf8` 17, `numeric_arrays` 4, `prose` 6, `raster_raw` 15, `scientific_med_ind` 14, `source_code` 15, `tables_csv_tsv` 13, `web_css_js_min` 25, `web_html` 6, `web_json` 10.
- **Independence:** `203` `source_group`s, `103` fresh providers, **`dup_urls=0`** (even `incompressible` archives come from 5 completely distinct repos unrelated to `bin_x86_64`/`bin_arm64`!), and **`0` collisions** against ALL **10 prior manifests** (`production`, `production/linux`, `production/linux-initial`, `nontable`, `speed`, `holdout-v1..v5`) and **8 local data dirs** (`holdout-v1..v5-data`, `text`, `ten`, `m5`) — checked against `885` SHAs / `840` URLs / `360` normalized repos / `328` providers.
- **Licenses (permissive / PD / CC-BY only):** `MIT` (96), `Apache-2.0` (57), `BSD-3-Clause` (37), `BSD-2-Clause` (28), `BSL-1.0` (5), `Zlib` (4), `CC0-1.0` (3), `CC-BY-4.0` (2), `ISC` (1), `Unlicense` (1).

## Rejected Candidates (Audited & Excluded)

- **Non-permissive / unclear / excluded:** `ProsusAI/finbert` (`cc-by-nc-sa-4.0`), `nvidia/segformer-b0-finetuned-ade-512-512` (`other`), `libheif-js` (`LGPL-3.0`), `goldbergyoni/nodebestpractices` (`CC-BY-SA-4.0`), `libarchive/libarchive` / `maplibre/maplibre-gl-js` / `matplotlib/mplfinance` / `DanielDekhtyar/CodeFinder` (`NOASSERTION`), `gregoiredavid/france-geojson` / `wxWidgets/wxWidgets` / `CSSEGISandData/COVID-19` / `vuejs/docs-next` (no SPDX), `google/brotli/tests/testdata` (skipped proactively to prevent any Canterbury/Silesia overlap), `microsoft/Web-Dev-For-Beginners` (excluded provider `microsoft`), `openai`/`google`/`BAAI`/`HuggingFaceTB`/`EleutherAI`/`charmbracelet`/`sharkdp`/`Peltoche/lsd` (excluded providers/repos).

## Reproduce / Validate

```bash
python3 lab/realworld/v7_bench/fetch_holdout_v6.py \
  --manifest lab/realworld/holdout-v6/manifest.tsv \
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
    lab/realworld/holdout-v5/manifest.tsv \
  --exclude-dirs \
    target/holdout-v1-data target/holdout-v2-data target/holdout-v3-data \
    target/holdout-v4-data target/holdout-v5-data \
    lab/realworld/text lab/realworld/ten lab/realworld/m5

# Download & verify all 234 SHA-256 digests (only when authorized):
python3 lab/realworld/v7_bench/fetch_holdout_v6.py \
  --manifest lab/realworld/holdout-v6/manifest.tsv \
  --out-dir target/holdout-v6-data
```
