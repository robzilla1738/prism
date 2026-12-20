# `holdout-v2` Sealed Multi-GB Independent Evaluation Corpus

Status: **SEALED — ZERO PRISM V7 BENCHMARKS RUN OR POSTED.**

This corpus must remain strictly untouched by Phase 7 (and future) codec authors until the target checkpoint commit is frozen and tagged in git.

## Summary

- **Manifest:** [`manifest.tsv`](manifest.tsv) (raw multi-GB bytes stored locally in `target/holdout-v2-data/`, never committed to git).
- **Scale:** **124 real files**, **`1,378,384,720` bytes (`1.284 GiB` / `1.378 GB`)**, **17 categories**, permissive / public-domain licenses only.
- **Disjointness:** Validated via `fetch_holdout_v2.py --validate-manifest` with **0 SHA-256 or URL collisions** against all prior dev manifests (`production`, `speed`, `nontable`, `web_dev`, `web_hold`, `dev_extra`, `silesia.raw`) **and** `holdout-v1`.
- **Anti-leakage rule:** Never tune heuristics, thresholds, tables, or transforms on any `holdout-v2` file. If a result informs a code change, that file and its `source_group` immediately become `dev` data forever.

## Categories (17, covering all 5 `holdout-v1` gaps)

| Category | Files | Notes |
|---|---:|---|
| `prose` | 8 | Public-domain long-form English books (distinct Gutenberg IDs, excl. `#1342` and `holdout-v1`) |
| `multilingual_utf8` | 8 | Non-Latin UTF-8 PD texts: Chinese (`25328`, `24225`), Japanese (`1982`, `34013`), Russian (`30774`, `14741`), Greek (`39536`), Arabic (`43007`) |
| `web_html` | 5 | Unminified PD/Apache HTML docs (distinct from `holdout-v1`) |
| `web_css_js_min` | 12 | Distinct MIT/Apache/BSD CSS/JS libraries (minified and unminified bundles) |
| `web_json` | 7 | Large OpenAPI/REST specs (`k8s_v131_swagger.json`, `stripe_openapi3.json`, `github_rest_api.json`), schemas, TopoJSON |
| `source_code` | 12 | C, C++, Rust, Python, Go, JavaScript, Ruby across distinct MIT/Apache/BSD repos |
| `logs_jsonl` | 7 | Real system logs from `logpai/loghub` (`BGL`, `HealthApp`, `HPC`, `Mac`, `OpenSSH`, `Spark`, `Zookeeper`) |
| `tables_csv_tsv` | 9 | Strictly non-NOAA/EA/ECCC/GTFS/UCI/USGS: OWID Energy & CO2 (`9–15 MB`), FiveThirtyEight, OKFN `datasets/*` |
| `bin_arm64` | 5 | ARM64 Mach-O release binaries (`deno`, `node`, `fd`, `hyperfine`, `jq-macos-arm64`) |
| `bin_x86_64` | 5 | x86-64 ELF release binaries (`deno`, `node`, `fd`, `bat`, `hyperfine`) |
| `bin_wasm` | 3 | Real compiled `.wasm` modules (`onig.wasm`, `yoga.wasm`, `harfbuzz_hb.wasm`) |
| `raster_raw` | 9 | Raw BMP/PPM images from `imazen/codec-corpus` (`CC0-1.0`, excl. dev `testorig.ppm`) |
| `audio_pcm` | 8 | Uncompressed PCM `.wav` speech & ambient recordings from `microsoft/MS-SNSD` (`MIT`) |
| `numeric_arrays` | 14 | Fashion-MNIST (`idx3`, MIT), CIFAR-10 (`batch_1..5` + `test_batch`, MIT), `librosa` float64 `.mat` arrays (ISC) |
| `docs_compressed` | 7 | CC0 FLAC audio, NIST FIPS/SP PDFs (`US-Gov-PD`), `deno-arm64.zip` (`as_is`) |
| `large_mixed` | 1 | Uncompressed Go `1.23.4` source tarball (`go_1_23_4_src.tar`, `132.7 MB`, `BSD-3-Clause`) |
| `incompressible` | 4 | High-entropy pre-compressed archives (`as_is`: `deno.zip`, `node.tar.xz`, `go-src.tar.gz`, `cifar10.tar.gz`, ~`278 MB`) |

## Honest Notes & Failed Candidates

- **Failed acquisition candidates logged (not substituted):** `swagger_ui_index.html` (`734 B`, skipped `< 1 KiB`), `vega_airports.json` (`HTTP 404`), `trpc_router.ts` (`HTTP 404`), `usgs_eq_2022_01_06.csv` (`HTTP 400`, >20K events), `usgs_eq_2023_01_04.csv` (`HTTP 400`, >20K events).
- **`incompressible` caveat:** The 4 remote entries in `incompressible` are real pre-compressed archives (`~7.99 bits/byte`), distinct from cryptographic CSPRNG bytes. At post-freeze evaluation, optionally pair with a freshly generated local CSPRNG control (e.g. BLAKE2b counter, `seed=20261298`, distinct from `gen_dev_extra.py` seeds `20261221`–`20261230`).
- **Large archive duplication note:** `deno_arm64_archive.zip`, `deno_x86_64_archive.zip`, `node_v22_archive.tar.xz`, `go_1_23_4_src_archive.tar.gz`, and `cifar10_binary_archive.tar.gz` intentionally test bail-out behavior on the exact compressed container bytes alongside their extracted raw payloads (different SHA-256s, different `source_group`s).
- **Non-Latin coverage note:** `multilingual_utf8` covers Chinese, Japanese, Russian Cyrillic, Greek, and Arabic; Devanagari/Korean/Hebrew remain optional additions for `holdout-v3`.

## Post-Freeze Acquisition & Run Protocol

```bash
# 1. Confirm target release tag is frozen.
git describe --tags --exact-match

# 2. Validate and download SHA-256-verified corpus (streaming-safe).
python3 lab/realworld/v7_bench/fetch_holdout_v2.py \
  --manifest lab/realworld/holdout-v2/manifest.tsv \
  --out-dir target/holdout-v2-data \
  --exclude-manifests \
    lab/realworld/production/manifest.tsv \
    lab/realworld/speed/manifest.tsv \
    lab/realworld/nontable/manifest.tsv \
    lab/realworld/holdout-v1/manifest.tsv

# 3. Build frozen evaluator and run one-shot uncontended sweep.
bash lab/realworld/v7_bench/build_inmem.sh --mt target/w-inmem-h2
./target/w-inmem-h2/inmem_bench \
  --manifest lab/realworld/holdout-v2/manifest.tsv \
  --data-dir target/holdout-v2-data \
  --rounds 1 --warmup 0 --seed 20261298 \
  --codecs v7:auto,v7:l6,v7:l8,v7:ultra,v7:l10,zstd:3,zstd:19,br:5,br:11,lz4:1 \
  --csv lab/realworld/v7_bench/evidence/holdout_v2/results.csv \
  --summary lab/realworld/v7_bench/evidence/holdout_v2/summary.md
```
