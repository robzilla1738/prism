# Reproducibility Guide

> **Scope:** Reproduction commands for the **`PZS\x07` single-stream codec** and offline workspace verification (separate from suspended Living Weights branches — see [`docs/RESEARCH-INDEX.md`](RESEARCH-INDEX.md)). `verify.yml` runs 100% offline with zero AI model-weight downloads; `bench_v7.yml` downloads only native apt codec libraries and public non-model datasets (`dev`, `holdout-v1`).

Every public Prism claim must link to a frozen Git commit, raw committed CSVs, SHA-256-pinned manifests, and exact reproduction commands.

## Quick One-Command Cross-Arch Reproduction

No repository secrets are required. Builds use portable release settings (`--locked`, no `-C target-cpu=native`):

```bash
bash lab/realworld/v7_bench/reproduce_anywhere.sh target/repro-local --suite all --threads 4
```

- Runs `dev` (`tables_ctrl`, `nontable`), `holdout-v1` ST (`-T1`), MT (`-T4` + `decompress_mt`), Ultra, and fresh-process CLI SHA-256 verification.
- Logs CPU vendor/model, core counts, RAM, OS/kernel, `rustc`, and native library versions to `environment.txt`.
- On hosts whose `libzstd` lacks `ZSTD_c_nbWorkers` (e.g., Ubuntu 22.04 `libzstd 1.4.8`), `inmem_bench` skips `zstd:*` in MT runs with an explicit `status=skipped_no_mt` note rather than silently substituting single-threaded measurements.
- GitHub Actions workflow: [`.github/workflows/bench_v7.yml`](../.github/workflows/bench_v7.yml) (`workflow_dispatch`, matrix: `ubuntu-22.04`, `ubuntu-24.04`, `ubuntu-24.04-arm`). **Important:** GitHub Actions runs are **project-run CI**, distinct from independent third-party human replication.

## Building & Running Tests Locally

```bash
# Full workspace release tests (offline, locked, zero external crates)
cargo test --workspace --release --locked --offline

# Targeted PZS v7 adversarial / corruption / bomb / differential / 50k fuzz suite
cargo test --release --locked --offline -p prism-lzx --test v7_adversarial

# JS reference decoder & conformance showcase
node web/test_decoder.mjs
python3 samples/generate_showcase.py --verify-payloads
```

*(Note on macOS `rustup` `1.100.0`: `rust-objcopy` may emit harmless `@rpath/libLLVM.dylib` strip warnings while compiler warnings remain `0`.)*

## Dataset Provenance & Holdout Hygiene

| Set | Manifest | Status | Rule |
| --- | --- | --- | --- |
| `production`, `speed`, `nontable`, `web_assets`, `text/holdout`, `silesia.raw`, `dev_extra` | `lab/realworld/{production,speed,nontable}/manifest.tsv` etc. | **Dev / regression** | Inspected; never cite as unseen |
| `holdout-v1` (40 files, 29.2 MB) | [`lab/realworld/holdout-v1/manifest.tsv`](../lab/realworld/holdout-v1/manifest.tsv) | **Sealed in Phase 5 (`92ee1ec`); now reclassified dev/validation** | Historical Phase 5 & cross-arch CI (`f188785`) archived |
| `holdout-v2` (124 files, `1.284 GiB`, 17 categories) | [`lab/realworld/holdout-v2/manifest.tsv`](../lab/realworld/holdout-v2/manifest.tsv) | **Sealed in Phase 7 (`bcc4d33`); now reclassified dev/validation** | Informed Phase 8 priorities; `owid_co2_data.csv` failure preserved honestly |
| `holdout-v3` (207 files, `2.547 GiB`, 21 categories) | [`lab/realworld/holdout-v3/manifest.tsv`](../lab/realworld/holdout-v3/manifest.tsv) | **Sealed in Phase 8 (`b1837e7`); now reclassified dev/validation** | One-shot post-freeze evidence archived at [`evidence/phase8/holdout_v3/scorecard.md`](../lab/realworld/v7_bench/evidence/phase8/holdout_v3/scorecard.md) |
| `holdout-v4` (227 files, `4.187 GiB`, 22 categories) | [`lab/realworld/holdout-v4/manifest.tsv`](../lab/realworld/holdout-v4/manifest.tsv) | **Sealed in Phase 9 (`8928447`); now reclassified dev/validation** | One-shot post-freeze evidence archived at [`evidence/phase9/holdout_v4/scorecard.md`](../lab/realworld/v7_bench/evidence/phase9/holdout_v4/scorecard.md) |
| `holdout-v5` (230 files, `5.363 GiB`, 22 categories) | [`lab/realworld/holdout-v5/manifest.tsv`](../lab/realworld/holdout-v5/manifest.tsv) | **Sealed in Phase 10 (`cf63f4a`); now reclassified dev/validation** | One-shot post-freeze evidence archived at [`evidence/phase10/holdout_v5/scorecard.md`](../lab/realworld/v7_bench/evidence/phase10/holdout_v5/scorecard.md) |
| `holdout-v6` (234 files, `5.251 GiB`, 50/50 ML/non-ML, 22 cats, `103` providers) | [`lab/realworld/holdout-v6/manifest.tsv`](../lab/realworld/holdout-v6/manifest.tsv) | **Sealed in Phase 11 (`ede8292`); now reclassified dev/validation** | One-shot post-freeze evidence archived at [`evidence/phase11/holdout_v6/scorecard.md`](../lab/realworld/v7_bench/evidence/phase11/holdout_v6/scorecard.md) |
| `holdout-v7` (233 files, `5.258 GiB`, 51/49 ML/non-ML, 22 cats, `113` providers) | [`lab/realworld/holdout-v7/manifest.tsv`](../lab/realworld/holdout-v7/manifest.tsv) | **Sealed in Phase 12 (`497a83d`); now reclassified dev/validation** | One-shot post-freeze evidence archived at [`evidence/phase12/holdout_v7/scorecard.md`](../lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md) |
| `holdout-v8` (Phase 13) | *not yet created* | **Future strictly sealed** | Must have zero overlap with dev/`holdout-v1..v7` before evaluating Phase 13 |

Raw downloaded holdout payloads are kept out of Git (`target/holdout-v*-data/`) and fetched deterministically by SHA-256 verification scripts (`fetch.py`, `fetch_holdout_v1.py`, `fetch_holdout_v2.py`).

## Verified Frozen Checkpoints

- `phase4-checkpoint`: `cc4c37df220eeb34a20580d1019f44deb3b99eee` (`Verify` `50660377934` PASS)
- `phase5-checkpoint`: `92ee1ece792773fb4bf190d9db40bcf612d28966` (`Verify` `50665962171` PASS)
- `phase6-checkpoint`: `e155950b5cb04fe48df6d98c40fa2174760df07f` (`Verify` `50670108978` PASS)
- `phase7-checkpoint`: `bcc4d333689d449174c665d2c75ecf624c4c30b2` (`Verify` `50673286605` PASS)
- Phase 7.1 hotfix: `effd22504ea24395fd0f2a46c6545df6563ce480` (`Verify` `50675052543` PASS)
- Phase 7.2 hotfix + cross-arch CI: `f1887858704b064530bf2b8b42859fccca46eb40` (`Verify` `50676184098` PASS, `bench_v7.yml` `50676185142` PASS)
- Cross-arch archive: `42b1bf8e99be7b849398242bee5f1d9c53244415`
- **`phase8-checkpoint`**: `b1837e74b49de7d3ecd305486c67eddc71665297` (tag object `00ae3d2fbd04e1708d039bea56ba83f44a84c9b0`; `Verify` [`50684732604`](https://github.com/robzilla1738/prism/actions/runs/50684732604) PASS, `bench_v7.yml` [`50684747489`](https://github.com/robzilla1738/prism/actions/runs/50684747489) PASS, sealed `holdout-v3` `0` failures)
- **`phase9-checkpoint`**: `892844768f38d2ac1ea0ce59e9da480772d8c278` (tag object `1c2bd7b907f5bb9cc767c9619441ea516a7c9cfd`; `Verify` [`50691461845`](https://github.com/robzilla1738/prism/actions/runs/50691461845) PASS, `bench_v7.yml` [`50691468399`](https://github.com/robzilla1738/prism/actions/runs/50691468399) PASS, sealed `holdout-v4` `2,267/2,267` `0` failures)
- **`phase10-checkpoint`**: `cf63f4a2230190a03e6f65ac9cc511fd78bee1a9` (tag object `142df1224ba688c05f50be9936f4d35d6921b8ea`; `Verify` [`50697467966`](https://github.com/robzilla1738/prism/actions/runs/50697467966) PASS, `bench_v7.yml` [`50697467895`](https://github.com/robzilla1738/prism/actions/runs/50697467895) PASS, sealed `holdout-v5` `2,067/2,067` `0` failures)
- **`phase11-checkpoint`**: `ede8292afe00640a0d5d41f3f89a7da794f53b1f` (tag object `2bbf7f489c7b5d670dbc290322313aecae50840b`; `Verify` [`50704244084`](https://github.com/robzilla1738/prism/actions/runs/50704244084) PASS, `bench_v7.yml` [`50704244020`](https://github.com/robzilla1738/prism/actions/runs/50704244020) PASS, sealed 50/50 `holdout-v6` `2,206/2,206` `0` failures)
- **`phase12-checkpoint`**: `497a83dc0274843a4b0628bcd50a4070b47cb009` (tag object `dfb78230686d572c5828a51e610e58dd3ba21b2e`; `Verify` [`50710971901`](https://github.com/robzilla1738/prism/actions/runs/50710971901) PASS, `bench_v7.yml` [`50712410950`](https://github.com/robzilla1738/prism/actions/runs/50712410950) PASS, sealed 51/49 `holdout-v7` `2,155/2,155` `0` failures)
