# Reproducing Prism Archive Benchmarks & Honest Worst-Loss Cases

All commands are **100% offline** (`HF_HUB_OFFLINE=1`), require **zero AI model-weight downloads**, keep `>= 40 GiB` free disk, and keep every rival source tree and binary isolated in `/Users/rcourson/Documents/Vibe/Prism/.archive-rivals/` (outside `pzm-archive/crates/`).

## 1. Environment & Dependency Setup

Host reference platform: **macOS arm64** (Apple M5 Max, 18 cores, 128 GiB RAM).

### Homebrew tools
```bash
brew install sevenzip zpaq lrzip jpeg-xl flac xdelta borgbackup dwarfs precomp xz zstd brotli lz4 restic
```
System utilities used: `/usr/bin/zip`, `/usr/bin/unzip`, `/usr/bin/tar` (bsdtar 3.5.3), `/usr/bin/bzip2`.

### Source-built rivals (strictly inside `.archive-rivals/`, outside `crates/`)
| Tool | Upstream URL | Version / Commit SHA | Build flags & local patch | License |
|---|---|---|---|---|
| `paq8px` | https://github.com/hxim/paq8px | `v218` / `397df34707fc33a6522038c611ed306484616ea4` | `clang++ -std=c++17 -O3 -funroll-loops -fno-fast-math -ffp-contract=off -fno-rtti -DNDEBUG` + bundled zlib. 2-line arm64 patch: `min(...)` → `std::min<size_t>(...)` in `src/model/SimilarityModel.cpp:27` and `SimilarityModelPair.cpp:42`. | GPL-3.0 |
| `cmix` | https://github.com/byronknoll/cmix | `v21` / `e290217bbf893359f1a779aeca6b5548d109f0ed` | Unmodified upstream Makefile: `make CXX=clang++ cmix` (`-std=c++17 -Ofast -march=native -DNDEBUG -DP1_MODE=2 -DP3_BATCH -DP2_FASTMATH -DLSTM_QUANT=8`). Note: upstream README warns `-Ofast` can affect cross-machine FP reproducibility; `-O3` recommended for portable archives. | GPL-3.0 |
| `preflate-rs` (`preflate-wrap` v0.2.0) | https://github.com/microsoft/preflate-rs | `0.8.0` / `4c1c8332eac4dd2b19fbd083907cab080cb017de` | Unmodified upstream `preflate-rs`; standalone CLI wrapper in `.archive-rivals/preflate-wrap/src/main.rs` adds `encode-raw`/`decode-raw` (strips `preflate-container` v3 internal zstd framing so `7zz-256m-fb273` gets solid cross-file matching). | Apache-2.0 |

### Prism release binary
```bash
cd pzm-archive
HF_HUB_OFFLINE=1 cargo build --release --bin prism
```
(Rust toolchain pinned during development: `1.100.0-aarch64-apple-darwin`.)

## 2. Pinned Executable SHA-256 Table

Verified live against `tools_manifest.json` (`0` mismatches as of 2026-12-21):

| Executable | Version | Path | SHA-256 |
|---|---|---|---|
| `7zz` | `26.06_1` | `/opt/homebrew/bin/7zz` | `668981aaf4830543bffa59ad4d3bcfb2605ba6d010b1db55dbef495c433d14a5` |
| `zpaq` | `7.15_1` | `/opt/homebrew/bin/zpaq` | `9a5c86a496a7b428523454874446df4e615378b07b7cf81da96ef7bdeca485f0` |
| `paq8px` | `v218` | `.archive-rivals/paq8px/_build/paq8px` | `6cd37c694a91583bd8068aa9318ae7d883569d954c7660c4a960f64a9cdf5236` |
| `cmix` | `v21` | `.archive-rivals/cmix/cmix` | `6e3bd369310dc35ddc3f10f22634ccb2b9f7a148fd79783b23351d3c4b84b272` |
| `preflate-wrap` | `0.8.0` / `v0.2.0` | `.archive-rivals/preflate-rs/target/release/preflate-wrap` | `1219e59fbb643e8d5ce1cdb965c82f96c28057b27fd5586a7b605141d896d1b5` |
| `precomp` | `0.4.7` | `/opt/homebrew/bin/precomp` | `16ddb42a62ff23fd1586df97d0d7a572d6a6439ef562aad41b96455d1eb34aaa` |
| `cjxl` | `0.13.0` | `/opt/homebrew/bin/cjxl` | `f3e4b5d2b4261038f5b2c6f76323a1adb83752628fcaad9a7ebbc08fd0ffff97` |
| `flac` | `1.5.0` | `/opt/homebrew/bin/flac` | `54ca01a5875fa64b760089d0b9e7dbb8d829bf000e37bc2b96e2fdffae5219c7` |
| `xz` | `5.8.5` | `/opt/homebrew/bin/xz` | `1e3a7600b098a0d28c9da91d1cba8e4da88e2ad0df5e7eb8910d30b06503f3be` |
| `zstd` | `1.6.0` | `/opt/homebrew/bin/zstd` | `31e63ddd0d4babea175954bed632bb18c5a9153f102f1e704b2fc5a1db9486f8` |
| `brotli` | `1.2.1` | `/opt/homebrew/bin/brotli` | `ff1c3ef8df5ce0fab17d906a8f34fe2746acf352c4edfbf6661367bfd800e650` |
| `borg` | `1.4.5_1` | `/opt/homebrew/bin/borg` | `fd215dba08cc9aaf7810c1603c8a182980e0d090a01a50ef95e495dff85ae48a` |
| `restic` | `0.20.0` | `/opt/homebrew/bin/restic` | `4a787dda31c29c9ce7380d67b8f99b5f5df98b12437529acbe83961a4ff252d6` |
| `mkdwarfs` | `0.15.10` | `/opt/homebrew/bin/mkdwarfs` | `06524945fa5fd90237cc6cb5d62b1e05c9ac26f710fc4c323809d53eeddce867` |
| `lrzip` | `0.7.4` | `/opt/homebrew/bin/lrzip` | `28d8fb421eb495b2020d606134ac1de6f863d6b8dcad7f282a1e52e862446c6b` |
| `xdelta3` | `3.3.0` | `/opt/homebrew/bin/xdelta3` | `46d995fe9bb0200aad295b71679c8e647cd06fe7d8971bcdc89d77baa6d360db` |
| `prism` | HEAD (`64f68d3` + WIP 3D) | `pzm-archive/target/release/prism` | Rebuilt per commit; record live SHA-256 in every locked run JSON |

Full 28-entry inventory (including `5` honest `OPEN_UNAVAILABLE` entries: `rar`, `freearc`, `lepton_standalone`, `nncp_ts_zip`, `xtool`) lives in [`tools_manifest.json`](./tools_manifest.json).

## 3. Single-Command Fresh-Checkout Verification

The committed, 100% synthetic `CC0-1.0` fixture [`public_fixture/`](./public_fixture/) (`92,908 B` / `90.7 KiB`, generated deterministically by [`build_public_fixture.py`](./build_public_fixture.py)) contains:
- `mixed_project/` (`35,520 B`: `app.py`, `table.csv`, `data.json`, `diagram.svg`)
- `structured_f64.bin` (`16,384 B`: 4-channel float64 LE sensor array)
- `structured_pcm.wav` (`16,428 B`: 16-bit mono PCM WAV)
- `control_csprng.bin` (`8,192 B`: SHA-256 CTR incompressible control)
- `worst_loss_code.js` (`16,384 B`: unstructured JS module where `PAQ8PX -8` & `cmix` beat Prism)

```bash
# Full All-Four + Prism fresh-checkout run (runs 7zz-fb273, 7zz-fast, zpaq-m5, paq8px-l8, cmix-v21, prism:max;
# fails non-zero if ANY rival binary is missing; scores via all_four_scorer.py and cross-checks independent_recompute.py).
# Note: cmix -c takes ~2-5 min per 16 KiB workload on arm64 (~15-20 min for all 5 workloads, ~16 GiB RAM peak).
HF_HUB_OFFLINE=1 python3 pzm-archive/lab/archive/rivals/repro_all4.py \
  --fixture pzm-archive/lab/archive/rivals/public_fixture \
  --output /tmp/repro_all4_bundle.json

# Fast CI smoke (skips cmix; bundle explicitly marked is_smoke=true and rejected by all_four_scorer.py):
HF_HUB_OFFLINE=1 python3 pzm-archive/lab/archive/rivals/repro_all4.py \
  --fixture pzm-archive/lab/archive/rivals/public_fixture \
  --skip-cmix --allow-missing
```

Re-generate and verify `public_fixture/` byte-for-byte:
```bash
HF_HUB_OFFLINE=1 python3 pzm-archive/lab/archive/rivals/build_public_fixture.py
```

## 4. Honest Worst-Loss Reproducer

Reproduces Prism's worst honest losses vs `PAQ8PX -8` (`public_fixture/worst_loss_code.js`, plus local `all4_calib_v1/02_code_file.js` and `03_mixed_folder/` if present):
```bash
HF_HUB_OFFLINE=1 python3 pzm-archive/lab/archive/rivals/repro_worst_loss.py
# Public-fixture-only mode (fresh checkout without gitignored target/archive-fixtures/):
HF_HUB_OFFLINE=1 python3 pzm-archive/lab/archive/rivals/repro_worst_loss.py --no-local
```

## 5. Full Frozen Evaluation & Independent Audit Commands

Official headline timings MUST run on a quiet host (`loadavg 1m <= 4.0`) under `@arch-verifier`'s `BENCHMARK LOCK`:
```bash
# Multi-scoreboard runner (SB1-SB5) & All-Four panel mode (codec or desktop track):
HF_HUB_OFFLINE=1 python3 pzm-archive/lab/archive/rivals/run_scoreboards.py --mode all-four --track codec --help

# Strict 5-gate scorer + unit self-test:
python3 pzm-archive/lab/archive/rivals/test_all_four_scorer.py
python3 pzm-archive/lab/archive/rivals/all_four_scorer.py --input <bundle.json>

# Verifier independent recomputation & live fresh-process check:
python3 pzm-archive/lab/archive/verifier/independent_recompute.py selftest
python3 pzm-archive/lab/archive/verifier/independent_recompute.py recompute \
  --runs <records.json> --compare-scorer <scorer.json> --no-disk-check
```
Note on `cmix` / `PAQ8PX` zero-external-dict provenance: both run with external dictionaries disabled (verified byte-identical in empty `/tmp` cwd vs repo root for `paq8px -8`; header `byte4=0x73`, dict bit `0x80` clear for `cmix -c`).
