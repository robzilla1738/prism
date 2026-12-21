# Prism Archive — Competition Harness, Rivals & Corpus (`lab/archive/rivals/`)

All external rival source trees and compiled binaries live strictly in `/Users/rcourson/Documents/Vibe/Prism/.archive-rivals/` — **outside `pzm-archive/crates/`**. Zero rival code is copied into Prism crates. Zero AI model weights are downloaded (`HF_HUB_OFFLINE=1` everywhere).

## Files in this Directory

| File | Purpose |
|---|---|
| [`tools_manifest.json`](./tools_manifest.json) | Version-pinned inventory of all installed/built rival tools (upstream URL, commit SHA, license, binary path, SHA-256, smoke test result, local patch notes) plus honest `OPEN_UNAVAILABLE` entries. |
| [`resource_budgets.json`](./resource_budgets.json) | Pre-registered `practical`, `overnight`, and `extreme_research` ceilings (preserved unchanged). |
| [`resource_budgets_all4.json`](./resource_budgets_all4.json) | All-four extension (`7zz`, `ZPAQ`, `PAQ8PX`, `cmix`, `Prism`) + `<= 0.80× T7` fast-restore target envelope. |
| [`all_four_scorer.py`](./all_four_scorer.py) | Strict hard-rejecting scorer enforcing 5 integrity gates (`MISSING_TOOL_ROW`, `UNVERIFIED_RESTORATION`, `INPUT_MANIFEST_MISMATCH`/`tar_stream_sha256`, `ARTIFACT_SHA_MISMATCH`, `TIER_MISMATCH`). |
| [`test_all_four_scorer.py`](./test_all_four_scorer.py) | Automated unit tests proving all 5/5 rejection gates fire (`PASS`). |
| [`all_four_runtime_curve.md`](./all_four_runtime_curve.md) | Measured M5 Max `PAQ8PX -8` (`16 KiB`–`1 MiB`) and `cmix -c` (`16 KiB`–`64 KiB`) wall time & RSS curve. |
| [`build_all4_calib.py`](./build_all4_calib.py) | Builds tiny 3-case dev calibration trio (`target/archive-fixtures/all4_calib_v1/`, `16–24 KiB`). |
| [`build_dev_all4_10fam.py`](./build_dev_all4_10fam.py) | Builds 10-family dev All-Four panel (`target/archive-fixtures/dev_all4_10fam/`, `dev_all4_10fam_manifest.json`, `dev_all4_10fam_probe.json`). |
| [`build_companion_dev_panels.py`](./build_companion_dev_panels.py) | Builds companion dev panels (`dev_medium_3rival`: 10 intact `256 KiB–1 MiB` files across 10 families; `dev_desktop_perf`: `>=64 MiB` single file + `>=64 MiB` mixed folder + 30 frozen random-member queries) plus manifests (`dev_medium_3rival_manifest.json`, `dev_desktop_perf_manifest.json`, fast probe `dev_medium_3rival_probe.json`). |
| [`repro_all4.py`](./repro_all4.py) | Single-command public reproducibility CLI (§7): runs all 4 rivals + Prism on a file/folder or `public_fixture/`, verifies byte-exact restores, fails loudly on missing binaries unless `--allow-missing`, scores via `all_four_scorer.py`, and cross-checks `independent_recompute.py`. |
| [`repro_worst_loss.py`](./repro_worst_loss.py) | Deterministic reproducer for Prism's worst honest losses vs `PAQ8PX -8` (`public_fixture/worst_loss_code.js` + local `all4_calib_v1`). |
| [`build_public_fixture.py`](./build_public_fixture.py) | Deterministic `CC0-1.0` generator for committed [`public_fixture/`](./public_fixture/) (`92.9 KB <= 150 KB`). |
| [`REPRODUCE.md`](./REPRODUCE.md) | Fresh-checkout setup, live-verified executable SHA-256 table, single-command reproducer, worst-loss command, and frozen audit commands. |
| [`run_scoreboards.py`](./run_scoreboards.py) | Runs SB1–SB5 (incl. Vault history vs `git gc --aggressive`/`borg`/`restic`/`zpaq`/`7zz`) and `--mode all-four --track codec|desktop`. |
| [`corpus_plan.md`](./corpus_plan.md) | 5 independent scoreboards (§6) and uncontaminated dev vs sealed multi-source holdout plan (exact + recursive nested member + 64-byte shingle overlap checks). |
| [`build_starter_trio.py`](./build_starter_trio.py) | Deterministic offline builder for `starter_v1` (`ordinary_folder`, `hard_single_file/blob.bin`, `already_compressed`) in gitignored `pzm-archive/target/archive-fixtures/starter_v1/`. |
| [`bench_harness.py`](./bench_harness.py) | End-to-end competition harness (`encode_wall_s`/`decode_wall_s` include TAR/staging/writes; diagnostic `codec_enc_s`/`codec_dec_s`; separate `verify_wall_s`; `track`, `input_manifest_sha256`, `tar_stream_sha256`, `artifact_sha256`; `7zz-fast-ms-off`). |

## Important Usage Notes

- **Headline timings** MUST be executed by `@arch-verifier` under `BENCHMARK LOCK`. Smoke runs pass `--smoke` and emit `"is_smoke": true`.
- **Strong rival configurations only:**
  - `7zz`: `-mx=9 -md=64m` / `-md=256m -ms=on`, both `-mqs=off` (name order) and `-mqs=on` (native extension solid sort), plus `tar+7zz-256m-{name,extsort,sizesort,mimesort}` for exact deterministic order control.
  - `xz`: `-9e -T0` (and `-6 -T0`).
  - `zstd`: `--ultra -22 --long=31 -T0` (and `-19 -T0`).
  - `brotli`: `-q 11`.
  - `zpaq`: `-m5 -threads 4` (and `1t`).
  - `lrzip`: `-z`.
  - `dwarfs`: `-l 9`.
  - `borg`: `-C zstd,22` (total repo bytes charged).
  - `restic`: `--compression max` (total repo bytes charged).
  - `precomp+7zz-256m`: `precomp -cn` (uncompressed `.pcf`) → `7zz -mx=9 -md=256m -mqs=on -ms=on` (all patches + manifest charged).
  - `preflate-rs-raw+7zz-256m-fb273`: **primary maximally fair `preflate-rs 0.8.0` rival** — `preflate-wrap v0.2.0` (`encode-raw`/`decode-raw`) strips `preflate-container` v3 internal zstd framing so `7zz -mx=9 -md=256m -mfb=273 -mqs=on -ms=on` gets full solid cross-file matching across uncompressed deflate streams + corrections + lossless WebP PNG + `lepton_jpeg` JPEG (`already_compressed`: **`19,774,137 B` / `0.7380`**, `verify=True`, down from `25,013,169 B`!).
  - `preflate-rs-zstd22`: `[context]` `preflate-wrap` w/ `zstd=22` stored in `7zz -mx=0`.
  - `run_scoreboards.py`: multi-scoreboard runner for `dev_corpus_v1/` (**SB1**–**SB4** via `bench_harness.py` + **SB5** Vault history comparing `prism vault --ultra`, `git gc --aggressive`, `borg -C zstd,22`, `restic --compression max`, `zpaq -m5`, `7zz-solid-256m-extsort-fb273`). Also supports `prism:max` and `prism:max+ablate:<flag1>+<flag2>`.
  - `cjxl+7zz-256m`: `cjxl --lossless_jpeg=1 -e 7` on JPEGs + `7zz -mx=9 -md=256m -mqs=on -ms=on` (byte-exact `djxl` verified).
  - `flac+7zz-256m`: `flac -8 --keep-foreign-metadata-if-present` on WAVs + `7zz -mx=9 -md=256m -mqs=on -ms=on` (byte-exact WAV verified).
  - `paq8px-l5` / `paq8px-l8`: canonical ext-sorted tar, external dict disabled.
  - `cmix-v21`: canonical ext-sorted tar, external dict disabled (~28–32 GiB RAM peak; note upstream README warns `-Ofast` can affect cross-machine FP reproducibility, `-O3` recommended for portable archives).
- **Unavailable rivals** (`rar`, `freearc`, `lepton_standalone`, `nncp_ts_zip`, `xtool`) are marked `OPEN_UNAVAILABLE` and are never scored as Prism wins.
