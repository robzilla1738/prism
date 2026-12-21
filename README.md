# Prism

**Prism Archive (`.pzm`)** is an open-source (Apache-2.0) lossless archiver that compresses folders and restores every file byte-for-byte with SHA-256 verification. For supported containers — PDF, ZIP/Office documents, gzip, tar, PNG, and JPEG — it peels the container structure, deduplicates and compresses the inner data, and records what it needs to rebuild the original container bytes exactly. Other files are stored and compressed without interpreting their format.

> **Source preview — keep originals and backups.** There is no tagged official release, no prebuilt signed binary, and no independent security audit yet. Try Prism on copies of your data. Do not make Prism your only copy of important files.
>
> Prism uses its own `.pzm` format; export `.tar` or `.zip` when sending files to someone without Prism. For `prism vault`, optional `PVAE\x01` encryption (`--key-file`, requiring `--v7` or `--ultra`) seals packs, manifests, and `.prism/search/` indexes — **not** auxiliary metadata files (`stat_cache`, `chunks.idx`/`chunks.wal`, `sim.idx`, `commit.wal` `index_entries` paths, `pins.manifest`), `PrismDrive` hot files, or `vault export` `.pzm` output. See [`SECURITY.md`](SECURITY.md) for the exact scope.

The CLI reports `prism 1.1.0 (PZM v1)`. That is the software version and container family; [`.pzm` format 1.2](SPEC.md) adds `DctAdaptive`, `Spliced`, and Argon2id inside `PZM\x01`. Single-file `.pzs` streams, Vault formats, and crate versions (`prism-lzx` / `prism-search` `0.1.0`) are versioned separately.

## Quick start: Prism Archive (`.pzm`)

From the repository root with Rust and Cargo installed (zero external crates; builds offline):

```bash
cargo build --release --locked --offline -p prism-cli
prism="$PWD/target/release/prism"
demo="$(mktemp -d)"
mkdir "$demo/input"
printf 'Keep this file byte for byte.\n' > "$demo/input/hello.txt"

# 1. Pack a folder
"$prism" pack "$demo/input" "$demo/demo.pzm" --profile balanced --verify

# 2. Verify the archive
"$prism" verify "$demo/demo.pzm"

# 3. Recover one file
"$prism" cat "$demo/demo.pzm" hello.txt -o "$demo/hello.txt"
cmp "$demo/input/hello.txt" "$demo/hello.txt"

# 4. Unpack the full folder
"$prism" unpack "$demo/demo.pzm" "$demo/recovered"
cmp "$demo/input/hello.txt" "$demo/recovered/hello.txt"

# 5. Export for someone without Prism (.tar or .zip)
"$prism" export "$demo/demo.pzm" "$demo/demo.tar"
"$prism" export "$demo/demo.pzm" "$demo/demo.zip"

rm -rf "$demo"
```

Pass `--password-env VAR` (or `PRISM_PASSPHRASE`) to `pack`, `verify`, `cat`, `unpack`, `inspect`, `serve`, and `export` for encrypted `.pzm` archives (Argon2id + ChaCha20-Poly1305; avoid `--password` on shared hosts because arguments appear in process listings).

## Metadata and export limits

- **`.pzm` metadata fidelity:** Preserves UTF-8 relative paths, Unix file-type/permission bits (`mode & 0o7777`, directories `0o040000`, symlinks `0o120000` with header flag `0x04`), and whole-second Unix `mtime`. It does **not** preserve macOS extended attributes (`xattrs`), resource forks, ACLs, `uid`/`gid` ownership, sub-second timestamps (`atime`/`birthtime`/nanoseconds), BSD flags, hardlinks, or special files (FIFOs/sockets/devices). Case-insensitive and Unicode normalization collisions are warned about on `unpack`.
- **`.tar` export:** POSIX `ustar` with PAX extended headers for long paths/link targets/post-2242 `mtime`/large files; sets `uid`/`gid` to `0`. Prefer `--format tar` for full POSIX symlink and permission fidelity.
- **`.zip` export:** Stored (method `0`, no additional compression) with IEEE CRC-32 and UTF-8 flags; Zip32 limits apply (`<= 65,535` entries, `<= 4 GiB` entry/archive/central directory); timestamps clamp to 1980–2107 (2-second resolution).

## What works today vs proposed / research / suspended

| Area | Status on `main` | Notes |
| --- | --- | --- |
| **Prism Archive (`.pzm`)** | **Working source preview** | `pack`, `verify`, `cat`, `inspect`, `unpack`, `export` (`.tar`/`.zip`), `compare`, `serve`; formats 1.0–1.2 (`SPEC.md`). No signed release binaries yet. |
| **Prism Web / C / WASM readers** | **Working subsets** | Pure-JS SDK/extractor reads `.pzm` 1.0–1.2 incl. Argon2id ([`web/README.md`](web/README.md)); C ABI covers `.pzm` + `PZS\x07` ([`crates/prism-ffi/README.md`](crates/prism-ffi/README.md)); WASM reader supports unencrypted `.pzm` tags `0..=7` up to 256 MiB (no `Spliced`). |
| **Prism Vault (`prism vault`)** | **Working source preview** | Local snapshot store (`PVM3+WAL`, `PV7P\x01`/`PV7P\x02`, `PV7I\x01`, `PVSC\x02`, warm `VaultSession`, `flush`, optional `PVAE\x01` via `--key-file` with `--v7`/`--ultra`; see partial-encryption scope in [`SECURITY.md`](SECURITY.md) and [`docs/VAULT.md`](docs/VAULT.md)). |
| **Single-file streams (`.pzs`)** | **Preview / active research** | `PZS\x01` default (CRC32, streaming); `PZS\x07` (`--v7`/`--ultra`, CRC32C, auto-routed, no wire 1.0 freeze yet); legacy `PZS\x03–v6` (experimental, no checksum). Separate from `.pzm`. See [`docs/STREAMS.md`](docs/STREAMS.md). |
| **Prism Search (`prism search`)** | **Working source preview** | `PSFM\x01`, `PSGS\x01`, `TableV2` `compute`, `PSDC\x01`, and `PVSI\x01`/`PVSL\x01`/`PVSE\x01` Vault search ([`docs/PRISM-SEARCH.md`](docs/PRISM-SEARCH.md)). Separate from `.pzm`. |
| **Prism Drive (`prism vault drive`)** | **Prototype (userspace only)** | Temp-fixture dual-tier VFS engine ([`docs/PRISM-DRIVE.md`](docs/PRISM-DRIVE.md)). No OS kernel mount (FileProvider / FUSE3 / ProjFS). |
| **Archive v2 (`PZM\x02`), `TokenTapeDeflate`, Vault passphrase prompt** | **Proposed / not implemented** | Drafts only ([`docs/V2-SPEC.md`](docs/V2-SPEC.md), [`docs/TOKEN-TAPE.md`](docs/TOKEN-TAPE.md)); current readers reject `PZM\x02`. |
| **Prism Archive research (`archive/research`)** | **Separate research branch (not on `main`)** | `RC2` (`b338510`) + verified evidence (`32d3074f`) in [`docs/RESEARCH-INDEX.md`](docs/RESEARCH-INDEX.md); kept off `main` pending counsel review (`US 8,010,510 B1`), small-file repo unpack speed, and quiet-host timing. |
| **Living Weights (MLX / Metal)** | **Suspended on separate branches** | Not in `main` or the `prism` CLI. Pinned archive links in [`docs/RESEARCH-INDEX.md`](docs/RESEARCH-INDEX.md). |

## Repository branches & research index

- **`main`**: Prism Archive (`.pzm` formats 1.0–1.2), Phase 12 `PZS\x07` stream codec, `prism-vault`, `prism-search`, `prism-ffi`, `prism-wasm`, `web/`, and reproducible benchmark evidence.
- **`archive/research`**: Experimental Prism Archive `RC2` (`b338510`) and verified sealed evaluation evidence (`32d3074f`) — separate from `main`; see [`docs/RESEARCH-INDEX.md`](docs/RESEARCH-INDEX.md) for gate verdicts, worst losses, and patent-counsel caveats.
- **`living-weights` / `living-weights-adaptive` / `claude/festive-hamilton-22sdc6`**: Suspended Living Weights MLX/Metal research branches.

See **[`docs/RESEARCH-INDEX.md`](docs/RESEARCH-INDEX.md)** for immutable commit-pinned GitHub links to all historic stream checkpoints (`phase4-checkpoint`–`phase12-checkpoint`), suspended Living Weights branches, superseded directives, and preserved failed experiments.

## More CLI examples

Separate examples using the built binary (`prism="$PWD/target/release/prism"`). Substitute your own input paths and use fresh destinations.

```bash
# Archive profiles (fast | balanced | dense | seekable) or explicit --level 1..9
"$prism" pack ./my_folder ./my_folder.pzm --profile balanced
"$prism" inspect ./my_folder.pzm
"$prism" compare ./my_folder --json --redact-paths

# Encrypted .pzm archive (Argon2id + ChaCha20-Poly1305)
PRISM_PASSPHRASE="change-me" "$prism" pack ./my_folder ./secret.pzm --verify
PRISM_PASSPHRASE="change-me" "$prism" verify ./secret.pzm

# Strict partial range read on a seekable archive (direct-chunk entries)
"$prism" pack ./my_folder ./seekable.pzm --profile seekable
"$prism" cat ./seekable.pzm hello.txt --range 0:16 --strict -o ./head.bin

# Serve an archive locally over HTTP / WebDAV (runs until stopped)
"$prism" serve ./my_folder.pzm --addr 127.0.0.1:7960 --strict-range

# Local Vault snapshots (use --v7 or --ultra with optional --key-file <32B-or-64hex>)
"$prism" vault init ./my_vault
"$prism" vault snapshot ./my_vault ./my_folder --v7 --label v1
"$prism" vault stats ./my_vault
"$prism" vault verify ./my_vault HEAD
"$prism" vault export ./my_vault HEAD ./snapshot_v1.pzm  # exports an unencrypted .pzm

# Single-file .pzs stream (PZS v1 default, PZS v7 via --v7 / --ultra)
"$prism" compress ./input.csv ./input.pzs -6 -T 4
"$prism" decompress ./input.pzs ./input.csv.out
tar cf - ./my_folder | "$prism" compress - - -3 > ./my_folder.tar.pzs

# PZS v7 auto-routed stream, column query, and native search (separate from .pzm)
"$prism" compress --v7 ./input.csv ./input.v7.pzs
"$prism" decompress ./input.v7.pzs ./input.v7.out
"$prism" search index ./notes.txt ./notes.psfm
"$prism" search count ./notes.psfm "Prism"
```

Legacy single-file presets (`--lzx`, `--text`, `--table`, `--raster`) emit experimental PZS v3–v6 whole-file frames with **no content checksum** (1 GiB raw cap); keep originals and verify decoded bytes. Run `"$prism" --help` or see [`docs/STREAMS.md`](docs/STREAMS.md), [`docs/VAULT.md`](docs/VAULT.md), and [`docs/PRISM-SEARCH.md`](docs/PRISM-SEARCH.md).

## Research & stream benchmarks (not `.pzm` archive claims)

The results below measure the **`PZS\x07` single-stream codec**, multi-commit **`prism-vault`**, and **`prism search`** — **not** `.pzm` folder-archive compression ratios. Full raw CSVs and caveats live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`bindings/dashboard/index.html`](bindings/dashboard/index.html). Prism is rated **Breakthrough Level 1 — Competitive** on `PZS\x07` ([`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md)); it does **not** claim general-purpose superiority over Zstandard or Brotli.

| Workload (separate from `.pzm`) | Measured result at `497a83d` (`phase12-checkpoint`) | Evidence |
| --- | --- | --- |
| **`PZS\x07` single-stream codec** — sealed 51/49 `holdout-v7` (233 unseen files, `5.258 GiB`, `2,155/2,155` `0` fail) | `v7:auto` vs `zstd:3`: **`-10.40%`** byte-weighted (`p50=-1.30%`, eq `+47.72%*` / `-6.93%` ex-`raster_raw`), `+26.2%` enc, `+54.9%` dec (`25/233` joint); ex-`ml_tensors` (`2.575 GiB`): `-6.74%`, `-17.2%` enc, `-1.4%` dec (`18/226` joint). Dense `176` `<= 8 MiB`: `v7:l8` vs `br:11` `-4.73%` (`-0.13%` ex-audio), `3.46×` enc, `+22.9%` dec. *Caught `BUG-009` (`piston_utc*.tga` `+6,064%`), `BUG-010` (`pydub_test-192khz-24bit.wav` `+33.91%`), `ghost_world-states.json` (`+52.76%` ultra).* | [`scorecard.md`](lab/realworld/v7_bench/evidence/phase12/holdout_v7/scorecard.md) |
| **`PZS\x07` cross-arch CI** (`bench_v7.yml` `50712410950`, project-run CI) | **`310/310`** strict `out_bytes` bit-exact across AMD EPYC 9V74 ×2 and ARM Neoverse-N2 (7 cumulative CPU gens); `276/276` CLI SHA-256 passes. Not third-party replication. | [`cross_arch/README.md`](lab/realworld/v7_bench/evidence/phase12/cross_arch/README.md) |
| **`prism-vault` multi-commit dedup** (15 real commits, `159.42 MiB` logical, dev) | `--ultra` (`PV7P\x02` lazy): `-19.3%` vs `.git/` (`-52.6%` vs `restic 0.20.0`, `sel_restore 48.7 ms`); `--v7 PVAE`: `-2.22%` vs `.git/` (`+0.025%` enc overhead). Multi-snapshot deduplication — **not** single-archive `.pzm`. | [`vault/scorecard.md`](lab/realworld/v7_bench/evidence/phase12/vault/scorecard.md) |
| **`prism search` v3** (uncontended dev) | `PSFM\x01` v2 (`18.71 MB`): `-13.51%` vs `zstd:3`, `exact_rare 3.65 ms` (`3.15×` `rg`); `TableV2` `hash_join_agg` (`53,940` rows): `-30.44%` vs `Parquet zstd`, `2.300 ms` (`1.78×` `PyArrow`); 15-commit `UnifiedFmIndex`: `4.19 ms` (`57.0×` `git grep`). | [`docs/PRISM-SEARCH.md`](docs/PRISM-SEARCH.md) |

## Documentation & implementation map

- **Start here:** [Archive spec (`SPEC.md`)](SPEC.md), [Security & `unsafe` audit (`SECURITY.md`)](SECURITY.md), [Roadmap (`ROADMAP.md`)](ROADMAP.md), [Contributing & CI (`CONTRIBUTING.md`)](CONTRIBUTING.md), [Research index (`docs/RESEARCH-INDEX.md`)](docs/RESEARCH-INDEX.md)
- **Formats & components:** [`docs/FORMAT-SPEC.md`](docs/FORMAT-SPEC.md), [`docs/STREAMS.md`](docs/STREAMS.md), [`docs/VAULT.md`](docs/VAULT.md), [`docs/PRISM-SEARCH.md`](docs/PRISM-SEARCH.md), [`docs/PRISM-DRIVE.md`](docs/PRISM-DRIVE.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/conformance-vectors.json`](docs/conformance-vectors.json)
- **Evidence & history:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/COMPETITORS.md`](docs/COMPETITORS.md), [`docs/BREAKTHROUGHS.md`](docs/BREAKTHROUGHS.md), [`docs/KNOWN-LIMITATIONS.md`](docs/KNOWN-LIMITATIONS.md), [`docs/FAILED-EXPERIMENTS.md`](docs/FAILED-EXPERIMENTS.md), [`docs/RESEARCH-WHITEPAPER.md`](docs/RESEARCH-WHITEPAPER.md), [`docs/RESEARCH-JOURNAL.md`](docs/RESEARCH-JOURNAL.md), [`docs/RELEASING.md`](docs/RELEASING.md)
- **Superseded directives & drafts:** [`docs/MOONSHOT.md`](docs/MOONSHOT.md), [`docs/RESEARCH-PROMPT.md`](docs/RESEARCH-PROMPT.md), [`docs/V2-SPEC.md`](docs/V2-SPEC.md), [`docs/SPEC-APPENDIX.md`](docs/SPEC-APPENDIX.md), [`docs/TOKEN-TAPE.md`](docs/TOKEN-TAPE.md)
- **Interfaces:** [`crates/prism-vault/README.md`](crates/prism-vault/README.md), [`crates/prism-ffi/README.md`](crates/prism-ffi/README.md), [`web/README.md`](web/README.md), [`bindings/README.md`](bindings/README.md), [`samples/README.md`](samples/README.md)
- **Original preview README (archived):** [`33335548e5ba56474d783919e542db241191e12b`](https://github.com/robzilla1738/prism/blob/33335548e5ba56474d783919e542db241191e12b/README.md)

The Rust workspace has zero external crates. Prism is licensed under [Apache License 2.0](LICENSE).
