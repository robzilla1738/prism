# Reproducibility Guide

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
| `holdout-v3` (Phase 8, 2–5 GiB target) | `lab/realworld/holdout-v3/manifest.tsv` *(in prep by `baseline-bench`)* | **Strictly sealed** | ZERO Prism access until Phase 8 is frozen & tagged |

Raw downloaded holdout payloads are kept out of Git (`target/holdout-v*-data/`) and fetched deterministically by SHA-256 verification scripts (`fetch.py`, `fetch_holdout_v1.py`, `fetch_holdout_v2.py`).

## Verified Frozen Checkpoints

- `phase4-checkpoint`: `cc4c37df220eeb34a20580d1019f44deb3b99eee` (`Verify` `50660377934` PASS)
- `phase5-checkpoint`: `92ee1ece792773fb4bf190d9db40bcf612d28966` (`Verify` `50665962171` PASS)
- `phase6-checkpoint`: `e155950b5cb04fe48df6d98c40fa2174760df07f` (`Verify` `50670108978` PASS)
- `phase7-checkpoint`: `bcc4d333689d449174c665d2c75ecf624c4c30b2` (`Verify` `50673286605` PASS)
- Phase 7.1 hotfix: `effd22504ea24395fd0f2a46c6545df6563ce480` (`Verify` `50675052543` PASS)
- Phase 7.2 hotfix + cross-arch CI: `f1887858704b064530bf2b8b42859fccca46eb40` (`Verify` `50676184098` PASS, `bench_v7.yml` `50676185142` PASS)
- Cross-arch archive: `42b1bf8e99be7b849398242bee5f1d9c53244415`
