# Prism Research & Branch Index

Central map separating **shipped source-preview work on `main`** from **historic `PZS\x07` stream research**, **suspended Living Weights MLX/Metal research**, **superseded directives**, and **preserved failures**. Every external GitHub URL below is pinned to an immutable 40-character commit SHA verified against `origin` — never a moving branch name.

## Track Separation at a Glance

| Track | Branch / Commit | Relationship to `prism` CLI | Status |
| --- | --- | --- | --- |
| **Prism Archive (`.pzm` v1.0–1.2)** | `main` (`7449e62814cbc996643c446136405082ecd00993`) | Primary focus: `pack`, `verify`, `cat`, `inspect`, `unpack`, `export`, `compare`, `serve` | **Source preview (current)** |
| **`PZS\x07` single-stream codec** | `main` (`7449e62814cbc996643c446136405082ecd00993`) / `phase12-checkpoint` (`497a83dc0274843a4b0628bcd50a4070b47cb009`) | Separate `--v7` / `--ultra` stream mode inside `prism compress`; **not** `.pzm` archive scores | **Active development / frozen Phase 12 baseline** |
| **Prism Vault & Prism Search** | `main` (`7449e62814cbc996643c446136405082ecd00993`) | `prism vault` (incl. `PrismDrive` prototype) and `prism search`; **not** single-archive `.pzm` scores | **Source preview** |
| **Living Weights (MLX / Metal)** | Separate branches (`270b6d7f...`, `461ad6f6...`, `d34cc532...`) | **Zero code in `main` or `prism` CLI** | **Suspended & checkpointed** |
| **Archive v2 (`PZM\x02`), Token Tape, OS VFS mount** | Draft docs on `main` | Not implemented; `PZM\x02` rejected by current readers | **Proposed** |

---

## 1. Current `main` Snapshot & Archived Original README

- **`main` (pre-coherence baseline):** [`7449e62814cbc996643c446136405082ecd00993`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993) — `.pzm` archiver (formats 1.0–1.2), Phase 12 `PZS\x07` stream codec, `prism-vault`, `prism-search`, `prism-ffi`, `prism-wasm`, `web/`, and archived Phase 4–12 evidence.
- **Original preview README (archived):** [`33335548e5ba56474d783919e542db241191e12b/README.md`](https://github.com/robzilla1738/prism/blob/33335548e5ba56474d783919e542db241191e12b/README.md) — early wild-corpus figures lacked a reproducible input set and are excluded from current comparisons.

---

## 2. Historic `PZS\x07` Stream Checkpoints (`phase4-checkpoint` – `phase12-checkpoint`)

These checkpoints evaluate the standalone **`PZS\x07` single-stream codec** (plus associated Vault/Search dev benchmarks). **Never present these figures as `.pzm` folder-archive compression ratios.**

| Tag / Checkpoint | Commit (immutable GitHub link) | Key Scope & Evidence |
| --- | --- | --- |
| **`phase4-checkpoint`** | [`cc4c37df220eeb34a20580d1019f44deb3b99eee`](https://github.com/robzilla1738/prism/tree/cc4c37df220eeb34a20580d1019f44deb3b99eee) | Dev / regression (57 files, 7 suites); [`evidence/phase4/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase4) |
| **`phase5-checkpoint`** | [`92ee1ece792773fb4bf190d9db40bcf612d28966`](https://github.com/robzilla1738/prism/tree/92ee1ece792773fb4bf190d9db40bcf612d28966) | Dev (57 files) + sealed `holdout-v1` (40 files, 29.2 MB; now dev/validation); [`evidence/phase5/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase5) |
| **`phase6-checkpoint`** | [`e155950b5cb04fe48df6d98c40fa2174760df07f`](https://github.com/robzilla1738/prism/tree/e155950b5cb04fe48df6d98c40fa2174760df07f) | Dev (57 files) + `silesia.raw` MT decode; [`evidence/phase6/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase6) |
| **`phase7-checkpoint`** | [`bcc4d333689d449174c665d2c75ecf624c4c30b2`](https://github.com/robzilla1738/prism/tree/bcc4d333689d449174c665d2c75ecf624c4c30b2) | Dev + sealed `holdout-v2` (124 files, `1.284 GiB`; preserves `owid_co2_data.csv` `BUG-001` failure); [`evidence/phase7/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase7) |
| **`phase8-checkpoint`** | [`b1837e74b49de7d3ecd305486c67eddc71665297`](https://github.com/robzilla1738/prism/tree/b1837e74b49de7d3ecd305486c67eddc71665297) | Sealed `holdout-v3` (207 files, `2.547 GiB`, `0` fail) + Vault/Drive Phase 8B.2 + cross-arch CI [`50684747489`](https://github.com/robzilla1738/prism/actions/runs/50684747489); [`evidence/phase8/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase8) |
| **`phase9-checkpoint`** | [`892844768f38d2ac1ea0ce59e9da480772d8c278`](https://github.com/robzilla1738/prism/tree/892844768f38d2ac1ea0ce59e9da480772d8c278) | Sealed `holdout-v4` (227 files, `4.187 GiB`, `2,267/2,267` `0` fail) + Vault `PVAE` + cross-arch CI [`50691468399`](https://github.com/robzilla1738/prism/actions/runs/50691468399); [`evidence/phase9/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase9) |
| **`phase10-checkpoint`** | [`cf63f4a2230190a03e6f65ac9cc511fd78bee1a9`](https://github.com/robzilla1738/prism/tree/cf63f4a2230190a03e6f65ac9cc511fd78bee1a9) | Sealed `holdout-v5` (230 files, `5.363 GiB`, `2,067/2,067` `0` fail) + `DeferredFlush` + Search P10B + cross-arch CI [`50697467895`](https://github.com/robzilla1738/prism/actions/runs/50697467895); [`evidence/phase10/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase10) |
| **`phase11-checkpoint`** | [`ede8292afe00640a0d5d41f3f89a7da794f53b1f`](https://github.com/robzilla1738/prism/tree/ede8292afe00640a0d5d41f3f89a7da794f53b1f) | Sealed 50/50 `holdout-v6` (234 files, `5.251 GiB`, `2,206/2,206` `0` fail; caught `BUG-008`) + Vault vs `restic` + Search v2 + cross-arch CI [`50704244020`](https://github.com/robzilla1738/prism/actions/runs/50704244020); [`evidence/phase11/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase11) |
| **`phase12-checkpoint`** | [`497a83dc0274843a4b0628bcd50a4070b47cb009`](https://github.com/robzilla1738/prism/tree/497a83dc0274843a4b0628bcd50a4070b47cb009) | Killed `BUG-008` + sealed 51/49 `holdout-v7` (233 files, `5.258 GiB`, `2,155/2,155` `0` fail; caught `BUG-009`, `BUG-010`) + `PV7P\x02` Vault + Search v3 + cross-arch CI [`50712410950`](https://github.com/robzilla1738/prism/actions/runs/50712410950); [`evidence/phase12/`](https://github.com/robzilla1738/prism/tree/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase12) |

Related hotfix commits in history: `effd22504ea24395fd0f2a46c6545df6563ce480` (Phase 7.1 `BUG-001` fix), `f1887858704b064530bf2b8b42859fccca46eb40` (Phase 7.2 `BUG-002` + `BUG-005` fixes). See [`docs/BENCHMARKS.md`](BENCHMARKS.md) and [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full caveats and raw CSVs.

---

## 3. Suspended Living Weights Research (MLX / Metal — Not on `main`)

Living Weights explored lossless/adaptive GPU weight representation on Apple Silicon (MLX/Metal). Research is **suspended** to focus on Prism Archive (`.pzm`), with **zero Living Weights code in `main` or the `prism` CLI**.

| Stage | Branch at Checkpoint | Immutable Commit Link | Summary & Notes |
| --- | --- | --- | --- |
| **Original draft** | `claude/festive-hamilton-22sdc6` | [`270b6d7fb7697d395a9cceb016d622c4bfb73b69`](https://github.com/robzilla1738/prism/tree/270b6d7fb7697d395a9cceb016d622c4bfb73b69) | Initial Living Weights research draft. |
| **Initial research branch** | `living-weights` | [`461ad6f6d379e88e1133ebd1599306580d8928b5`](https://github.com/robzilla1738/prism/tree/461ad6f6d379e88e1133ebd1599306580d8928b5) | Initial Living Weights MLX/Metal experiments and reports. |
| **Adaptive research checkpoint (suspended)** | `living-weights-adaptive` | [`d34cc5322cf981d2de3bc0824c54cbaf77672b55`](https://github.com/robzilla1738/prism/tree/d34cc5322cf981d2de3bc0824c54cbaf77672b55) | Final suspended checkpoint: [`CHECKPOINT_HANDOFF.md`](https://github.com/robzilla1738/prism/blob/d34cc5322cf981d2de3bc0824c54cbaf77672b55/lab/living_weights/adaptive/CHECKPOINT_HANDOFF.md) (135 committed files; Cycles 1/2/3A audited, Cycle 3B paused at 59/60 under host contention, sealed 3-family eval never unsealed / `0 B` downloaded, `whole_system_power` and `hw_dram_bytes` `UNVERIFIED_UNPRIVILEGED`, `physical_16gb_capacity` unverified, 28 local-only files withheld). No model weights or binaries are committed to Git. |

---

## 4. Failed Experiments, Preserved Failures & Superseded Directives

- **Permanent failure & bug log:** [`docs/FAILED-EXPERIMENTS.md`](https://github.com/robzilla1738/prism/blob/7449e62814cbc996643c446136405082ecd00993/docs/FAILED-EXPERIMENTS.md) (local copy: [`FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md)) — preserves `BUG-001`–`BUG-010` and rejected prototypes across Phases 2–12.
- **Original `holdout-v2` failure (`owid_co2_data.csv`, `BUG-001`):** [`fast_holdout_v2.csv`](https://github.com/robzilla1738/prism/blob/7449e62814cbc996643c446136405082ecd00993/lab/realworld/v7_bench/evidence/phase7/holdout_v2/fast_holdout_v2.csv) (`roundtrip_ok=false` preserved verbatim).
- **Known limitations:** [`KNOWN-LIMITATIONS.md`](KNOWN-LIMITATIONS.md)
- **Superseded research directives (original text preserved verbatim):**
  - [`MOONSHOT.md`](MOONSHOT.md) — prior Phase 8–12 research directive ([pinned at `7449e62`](https://github.com/robzilla1738/prism/blob/7449e62814cbc996643c446136405082ecd00993/docs/MOONSHOT.md))
  - [`RESEARCH-PROMPT.md`](RESEARCH-PROMPT.md) — prior stream-compression research prompt ([pinned at `7449e62`](https://github.com/robzilla1738/prism/blob/7449e62814cbc996643c446136405082ecd00993/docs/RESEARCH-PROMPT.md))
- **Unimplemented draft specs & proposals:**
  - [`V2-SPEC.md`](V2-SPEC.md) (`.pzm` v2.0 `PZM\x02` draft — rejected by current readers)
  - [`SPEC-APPENDIX.md`](SPEC-APPENDIX.md) (pre-1.2 review appendix; proposed §4 header never adopted)
  - [`TOKEN-TAPE.md`](TOKEN-TAPE.md) (unimplemented `TokenTapeDeflate` candidate note)

*Verification note:* `phase4-checkpoint`–`phase12-checkpoint` tags, `main` (`7449e62`), `claude/festive-hamilton-22sdc6` (`270b6d7`), `living-weights` (`461ad6f`), and `living-weights-adaptive` (`d34cc53`) were verified against `git ls-remote origin`.
