# Sealed Multi-Source Holdout Specification (`holdout_sealed_v2`)

- **Owner:** `arch-verifier` (sole seal holder & `BENCHMARK LOCK` owner)
- **Date (UTC):** `2026-12-21`
- **Status:** **SPEC ONLY — ZERO DOWNLOADS** (`HF_HUB_OFFLINE=1` until explicit code freeze & fetch authorization)
- **Reviewed input:** [sealed_holdout_plan.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/rivals/sealed_holdout_plan.md) (read-only)
- **Isolation:** Private to `arch-verifier` until single-reveal evaluation after Phase 2 code freeze. Source URLs/filenames inside `holdout_sealed_v2` MUST NOT be shared with `arch-inventor` or `arch-teardown` before freeze.

---

## 1. Overlap, Leakage & Safety Exclusion Protocol

Every candidate file fetched at freeze time MUST pass **all 6 gates** against `starter_v1/`, `dev_corpus_v1/`, `pzm-review/target/holdout-v1..v7-data/`, and `pzm-archive/` itself (tracked files + `samples/`):

1. **Exact top-level SHA-256:** `0` matches allowed across all reference sets.
2. **Recursive nested-member SHA-256:** Extract & hash members inside `.zip`, `.docx`, `.xlsx`, `.pptx`, `.odt`, `.ods`, `.odp`, `.epub`, `.jar`, `.whl`, `.apk`, `.xpi`, `.tar*`, `.gz`, `.bz2`, `.xz`, `.zst`, **AND** inflated PDF `/FlateDecode` / raw `/DCTDecode` streams (`>= 256 B`). `0` matches allowed.
3. **Near-duplicate 64-byte shingle Jaccard:** Computed over raw files AND decompressed nested members (`>= 256 B`). Reject any file with `Jaccard >= 0.01` (`1%`) against any reference file; for text/code/CSV also reject if `>= 5%` of distinct lines (`len >= 40 B`) match any reference file.
4. **Provider / repository / family exclusion list:**
   - All `holdout-v1..v7-data` sources: `flask`, `pytest`, `requests`, `serde_json`, `ripgrep`, `tokio`, `polars`, `alacritty`, `just`, `starship`, `echarts`, `d3`, `zod`, `vite`, `vue`, `caddy`, `prometheus`, `cobra`, `gin`, `curl`, `lua`, `fastapi`, `sqlite` (`chinook`/`sakila`/`sqljs`), `postgres`, `numpy`, `python`, `k8s`, `adyen`, `plotly`, `f538`, `owid`, `world_cities`, `godot`, `seaborn_*`, `vega_*`, `usgs_eq_*`, `walmart`, `seattle_weather`, `skimg_astronaut_*`, `fmnist_*`, `rg`, `jq`, `bat`, `nist_fips_*`, `loghub_*`, `pg{11,84,2000,2701,17489,22367}`, `closedxml_*`, `exceljs_*`, `docx_*`, `pdfjs_*`, `pdflib_*`, `pdfminer_*`, `pdfbox_*`, `census_p60_282`, `us_hdoc_110_50`, `librosa_*`, `prmsl_*` *(exclude all NOAA PRMSL series!)*, `dive`, `gum`, `gitleaks`, `cloudflared`, `rclone`, `deno`, `go_1_23_4`, `node_v22`, `pzm-archive`, `empdb_*`, `stern_*`, `dprint_*`, `cosign_*`, `opa_*`, `dicom_693_*`, `astropy_*`, `sharp_bonne_*`, `imazen_*`, `oiio_*`, `assimp_*`, `pq_alltypes_*`, `mssnsd_*`, `gcl_4OP-FM_*`.
   - **Tightening vs draft plan:** Confirm `NOAA` climate samples are disjoint from `prmsl_*`; confirm `bzip2`/`zlib`/`cJSON`/`xxHash` repos do not embed test vectors copied from reference sets; forbid reusing generated-fixture PRNG seeds from `build_starter_trio.py` or `build_dev_corpus.py`.
5. **Zero AI model weights (hard block):** Reject any file (top-level or nested) matching `.safetensors`, `.gguf`, `.pt`, `.pth`, `.onnx`, `.ckpt`, `.pb`, `.tflite`, `.bin` with Safetensors/PyTorch/GGUF magic headers.
6. **Fresh provenance & seal hash:** Record `source_id` (independent upstream project/agency — used as bootstrap cluster unit!), `url`, `commit_or_tag`, `spdx_license`, `fetch_utc`, `logical_bytes`, `allocated_bytes`, and `sha256` in `sealed_manifest.json`. Freeze `sealed_manifest.json.sha256` on the board **without** leaking filenames before running the single reveal.

---

## 2. Scoreboard Layout & Bounds

Total sealed corpus stored outside git (`target/archive-fixtures/holdout_sealed_v2/`, readable only by `arch-verifier` pre-reveal):

- **Size cap:** **`400–600 MB`** total logical bytes (`SB1` ~`60 MB` [16–20 masked files + `4 MiB` CSPRNG], `SB2` ~`180 MB` [10–12 duplicate-controlled folders, `0` exact dupes / `< 1%` Jaccard inside each folder], `SB3` ~`100 MB` [2–3 organic folders], `SB4` ~`120 MB` [ODF/OOXML/PDF/JPEG/PNG/nested archives/AES-encrypted `.7z`/`.zip` + CSPRNG], `SB5` ~`100 MB` [3 versioned sequences]).
- **Disk floor:** Refuse fetch or benchmark if `/System/Volumes/Data` free space `< 40 GiB` (current `~177–955 GiB` transient; re-check via `df -k` before fetch!).
- **Scratch & runtime caps:** Temp scratch `<= 8 GiB` per run; per-dataset rival timeout `1,800 s` (overnight) / `120 s` (practical); total single-reveal suite budget `<= 2 h` (practical + overnight; extreme tier `paq8px`/`cmix` strictly on pre-registered `<= 4 MB` stratified slice with frozen slice SHA-256).
- **Mac safety side-check (separate pass, never mixed into portable-tree byte totals):** Include 1 disposable synthetic APFS fidelity fixture (xattrs, resource fork, Finder tags, ACLs, hardlinks, sparse, `.app`, NFD/NFC, case collision) verified with `verify_restore.py`.

---

## 3. Pre-Registered Statistical & Release Gate Formulas

All comparisons are **per scoreboard, tier-matched** (practical vs practical, overnight vs overnight, extreme vs extreme; `OPEN_UNAVAILABLE`/`TIMEOUT` **never** counted as Prism wins; **zero** blended cross-tier averages). Every archive MUST pass fresh-process restore via `verify_restore.py` against frozen manifests (`structure_exact_pass == True`, source inaccessible during unpack).

Let `i ∈ D` index datasets in a scoreboard, `g(i)` its independent `source_id`, `c(i) ∈ C` its category, `P_i` exact total Prism bytes (all headers/tables/residuals/metadata/CRCs), and `R_i` exact total rival bytes (tuned solid `7zz-256m-fb273`, best single rival, or best composite rival — evaluated separately against **each** reference!):

1. **Aggregate weighted savings (`%`):**
   `S_total = 100 * (1 - (Σ_{i ∈ D} P_i) / (Σ_{i ∈ D} R_i))`
2. **Equal-category mean (`%`):**
   `S_cat_mean = (1 / |C|) * Σ_{c ∈ C} 100 * (1 - (Σ_{i: c(i)=c} P_i) / (Σ_{i: c(i)=c} R_i))`
3. **Median folder/file savings (`%`):**
   `S_med = median_{i ∈ D} [ 100 * (1 - P_i / R_i) ]`
4. **Independent-source cluster bootstrap 95% CI:**
   `B = 10,000` resamples (`seed = 20261221`) with replacement over **unique `source_id` clusters** (all items sharing `source_id` sampled together to prevent pseudo-replication!). Compute `S_total^(b)` per resample; report `[q_0.025, q_0.975]`. **Gate:** `q_0.025 > 0.0%` for any superiority claim!
5. **Leave-largest-source-out (`L1SO`):**
   Drop `g* = argmax_g Σ_{i: g(i)=g} R_i`; recompute `S_total_L1SO`. **Gate:** `S_total_L1SO > 0.0%` (no single giant source may carry the claim!).
6. **Leave-most-favorable-category-out (`L1CO`):**
   Drop `c* = argmax_c S_c`; recompute `S_total_L1CO`. **Gate:** `S_total_L1CO > 0.0%` (no single niche format may carry the claim!).
7. **Target-workload ablation bar (`>= 5.0%`):**
   For each declared surviving mechanism `M` (e.g. `C03` pooled `θ*` + persistent RC on unseen multi-stream DEFLATE, `C09` narrow delta on unseen phase-shifted/columnar streams, `C09-VL` on unseen CSVs):
   `Abl_M = 100 * (1 - P_with_M / P_without_M) >= 5.0%` on its pre-declared unseen target workload, **and** `P_with_M < R_retuned_control` (where `R_retuned_control` is the strongest prior-art control for `M`: `precomp+7zz-fb273` / `preflate-rs` for `C03`, `RadixZip`/`PBWT` for `C09`/`C09-VL`).
8. **Host contention rule:** Run under `BENCHMARK LOCK ON`; log `uptime`/`loadavg` before and after every tool invocation. Flag any run with `loadavg1 > 4.0` transparently as `CONTENDED` (byte counts deterministic; timings not claimed as quiet-host speedups!).
9. **Single-reveal rule:** Run the sealed suite once at code freeze. Any post-reveal bug fix or retune invalidates the sealed status of `holdout_sealed_v2` and requires a newly minted `holdout_sealed_v3` before claiming unseen superiority.
