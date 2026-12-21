# Living Weights Adaptive-Execution Checkpoint Handoff

**Status:** **SUSPENDED & CHECKPOINTED** (pivoting Prism to **Prism Archive** on `origin/main`)  
**Branch:** `living-weights-adaptive` (branched from `living-weights` at `461ad6f6d379e88e1133ebd1599306580d8928b5`; `main`, `living-weights`, and all frozen tags remain untouched)  
**Checkpoint Date:** `2026-12-21`  
**Owner:** `@auditor` (Transition A checkpoint)  
**Host Tested:** Apple M5 Max (`applegpu_g17s`, 18 cores, 128 GiB unified RAM, macOS `27.2.1`, `mlx==0.33.0`, `.venv-comp` `mlx==0.32.2`, `.venv-comp-nf12` `mlx==0.32.4`)

---

## 1. Exact Suspension State

| Cycle | Scope | Status at Suspension | Key Evidence |
|---|---|---|---|
| **Cycle 1** | Reality re-audit (`294` checks, `17` flags), macOS `27.2.1` unprivileged telemetry audit, `verify_adaptive.py` (`15/15`), Cycle 1 exec VETOs #1–#3 | **Complete & audited** | `verifier/reality_recheck.md`, `verifier/recompute_audit.json`, `verifier/verify_adaptive_selftest.json`, `verifier/cycle1_exec_audit.json` |
| **Cycle 2** | Active-doc errata (`5` files, `38/38` checks), `BA12-G4` & `INT5`/`INT6` fixes (VETOs #1–#4 lifted), `pairs=10` sweeps (`qwen7b`, `smollm17b`, `binade`, `nf12`), prior-art audit | **Complete & audited** | `verifier/cycle2_verification_scorecard.md`, `verifier/c2_*.csv` (`4` raw JSONs withheld local-only — see §5), `verifier/cycle2_exec_audit.json` |
| **Cycle 3A** | `hw_counter_probe.py`, `E1M7-BA`, `PRISM-ADAPT v2`, `hf_loader.py` (`linear`/`llama3`/`yarn`), `exact_merge_nax_v2.py` (`N=8/16/32`), §8 CLIs, `exp2_beyond_lmhead.py` (Regime 3 closed), `baselines_runner.py` flat telemetry + `--model-dir`, `lossy_chart.{md,json}`, `multiversion_baselines.json`, `PROVENANCE_AND_PRIOR_ART.md`, `ONE_PAGE_EXPLAINER.md`, `SEALED_EVAL_SPEC.md`, `5` pre-freeze patches + `27`-file SHA-256 freeze lock | **Complete, audited & frozen** | `verifier/cycle3a_verification_audit.md`, `verifier/cycle3a_exec_audit.json`, `exec/cycle3a_freeze_manifest.json`, `verifier/sealed_eval_plan.json`, `theory/beyond_lmhead_report.md`, `prior_art/PROVENANCE_AND_PRIOR_ART.md`, `baselines/lossy_chart.md` |
| **Cycle 3B (Dev `pairs=10`)** | `run_cycle3b_10pair.py --suite dev_all` | **PAUSED & KILLED at `59/60` of Suite 1 (`c3b_qwen7b_core`)** — stopped 1 sample before `p9.5` (`prism_spec_e1m7`). Suites 2–6 never started; no `c3b_*.{json,csv}` written. | Summarized below from local-only `c3b_dev_run.log` (withheld from Git — see §5) |
| **Cycle 3B (Sealed 3-Family)** | `<= 18.000 GB` `--opaque` blind fetch of 3 unseen BF16 causal LM families | **NOT STARTED (`0 B` downloaded, never unsealed, `downloads_authorized: false`)** | `verifier/SEALED_EVAL_SPEC.md`, `verifier/sealed_eval_plan.json` |

### Interrupted `c3b_qwen7b_core` Partial Snapshot (Non-Final, Heavily Contended)

Captured from `59/60` fresh subprocess samples (`p0.0..p9.4`, `all sw=0`, **external host load `l1 = 8.07..159.88`**, missing `p9.5`). Reported strictly as descriptive raw medians — **not** a quiet `pairs=10` CI verdict:

| Arm | `n` | Median `tok/s` | Median `b4 tok/s` | Median `fp_peak` (MB / GiB) | Median GPU-rail `mJ/t` raw (`valid n`) | Median `P13%` |
|---|---:|---:|---:|---:|---:|---:|
| `mlx_bf16` | 10 | `31.04` | — | `15,694.9` (`14.62 GiB`) | `230.5` (`10`) | `1.3%` |
| `ba12_g4_lex` (Contract B) | 10 | `40.98` | — | `12,655.4` (`11.79 GiB`) | **`304.0`** (`10`) | **`3.5%`** |
| `prism_rex4_lex` (Contract B) | 10 | `42.06` | — | `12,680.4` (`11.81 GiB`) | `949.0` (`9`) | `39.5%` |
| `prism_spec_e1m7` (Contract B) | 9 | `52.34` | — | `12,740.4` (`11.87 GiB`) | `1,044.2` (`9`) | `16.6%` |
| `pav2_ba12` (Contract B decode `M<=8`) | 10 | `53.86` | `105.59` | `13,218.6` (`12.31 GiB`) | `859.2` (`10`) | `66.2%` |
| `pav2_int6` (Contract A) | 10 | `54.70` | `118.05` | `12,727.8` (`11.85 GiB`) | `893.3` (`10`) | `24.1%` |

*(Cycle 2 verified `pairs=10` numbers remain in `verifier/cycle2_verification_scorecard.md` and `verifier/c2_*.csv`.)*

---

## 2. Durable Download Ledger Snapshot (Preserved Outside Git)

The durable ledger lives outside Git at `<workspace>/.living-weights-state/download_ledger.json` and is **completely intact**. Deleting local model caches or weights **never refunds** committed download bytes.

| Field | Value (`seq=6906`) |
|---|---:|
| Hard mission ceiling | `100,000,000,000 B` (`100.000 GB`) |
| Cumulative spent / committed | `28,552,803,648 B` (`28.553 GB`) |
| Active reservations / uncertain held | `0 B` (`0` active, `0` uncertain) |
| Released reservations | `26` (`12` opaque blind-eval + `14` dev-large) |
| Over-ceiling bytes | `0 B` |
| **Remaining allowance** | **`71,447,196,352 B` (`71.447 GB`)** |
| Downloads during Cycles 1–3B & Transition A | **`0 B`** |

*(Tracked `disk_usage_bytes` in ledger reports `18,663,226,808 B` for non-opaque `dev-large` downloads; temporary blind-eval `opaque=true` reservations from pre-pivot Phase 3B blind eval account for the remaining `9,889,576,840 B` of the `28,552,803,648 B` total.)*

---

## 3. Contaminated Runs, Unresolved Claims & Missing Hardware

- **Contaminated Timing Runs (ALL prior multi-pair sweeps):** External host load (`wdavdaemon`, `jamf`, `node`, Chromium builds, `CoreSimulator`, etc.) pushed `loadavg1 > 4.0` during Phase 3 (`21.1–25.9`), former blind eval (`8.3 → 7.1`), Cycle 2 `pairs=10` (`qwen7b_core` `3.83 → 43.40`, `smollm17b_core` `16.57 → 30.38`, `qwen7b_binade` `8.21 → 15.75`, `qwen7b_nf12` `5.32 → 57.46`, plus `1` system-wide swapout spike of `32,612` pages on `c2_qwen7b_core` `p2 ba12_g4_lex`), Cycle 3A `lossy_chart`/`multiversion_baselines` (`14.8–104.5`), and paused `c3b_qwen7b_core` (`8.07–159.88`). Never cite exploratory single-run peaks (e.g., `1.80×` or `158.73 t/s`) over paired medians/CIs.
- **`whole_system_power = UNVERIFIED_UNPRIVILEGED`:** On macOS `27.2.1` (`uid=502`), `powermetrics` requires root, `IOReport` DRAM/CPU/ANE energy channels are frozen (`delta=0`), and `AppleSmartBattery PowerTelemetryData` updates only ~`60 s`. All energy values are strictly **`gpu_rail_only_ioreport_nj`** (`raw` and `above_idle` kept separate; `0.0 mJ/t` glitches excluded with valid `n`).
- **`hw_dram_bytes_status = UNVERIFIED_UNPRIVILEGED`:** `IOReportCreateSubscription("AMC Stats")` returns `NULL` unprivileged (`uid=502`, independently verified twice); `Bandwidth` is PCIe-only; `MTLDevice.counterSets` exposes only `GPUTimestamp`; `xctrace` has no DRAM-bandwidth template. All byte-read figures are strictly **`software_accounted_buffer_bytes`** (+ `128 B` cache-line estimate), never "measured physical DRAM traffic".
- **`physical_16gb_capacity = UNVERIFIED`:** Missing hardware — all tests ran on a `128 GiB` M5 Max. Soft `12.5 GiB` (`13.422 GB` decimal) cap passes do **not** verify behavior on a physical 16 GB Mac (`repro_physical_capacity.sh` remains unrun on 16 GB hardware).
- **Prefill & `exact_merge_nax*` Exactness:** `direct-nax` / `M > 8` batched prefill (`level-b-fused` and MLX tiled `mx.matmul` / causal `SDPA(l>1)`) remain **non-bit-identical** to sequential `M=1` (`level-b-fused` flipped `top1` on `Phi-4-mini`). `exact_merge_nax` and `exact_merge_nax_v2` are explicitly **`NEAR_EXACT_1ULP_ORDER_DIFF` (not Contract B)**.
- **Development vs Unseen Evidence:** `TinyLlama-1.1B-Chat-v1.0` and `Phi-4-mini-instruct` were unsealed prior to Cycle 1 and are **dev evidence only (never unseen again)**. No sealed 3-family unseen evaluation was executed.
- **Shannon-Limit Wording:** Speculative generation amortizes reading full weights across `τ` verified tokens — it **exceeds the `16 / H(W)` per-token full-weight-read bandwidth bound** and does **not** break Shannon's source-coding limit.
- **Contract A Disclosure:** Contract A (`INT6_g32_e8m0` adaptive `lm_head`) verifies greedy top-1 token identity under MLX `0.33.0` Metal-FTZ tie-breaking only — **no logit, sampling, or training/gradient equivalence**.
- **Regime 3 Closed (`theory/beyond_lmhead_report.md`):** Whole-transformer interior exact skipping (top-down suffix `k=1..4`, SwiGLU dead neurons, `B=64` KV-page exact softmax pruning) is closed empirically and aligned with prior art (`IBP`/`CROWN`, `CATS+MaskedFold arXiv:2612.21007`, `BLASST arXiv:2512.12087`).
- **License Note:** Installed PyPI wheel `zipnn==0.5.4` declares **`MIT License`**, not `Apache-2.0` (`prior_art/PROVENANCE_AND_PRIOR_ART.md`).
- **Prior-Art Scope:** No worldwide priority or legal FTO is claimed.

---

## 4. Offline vs Re-Obtain Reproduction Map

> **Important:** SHA-256 hashes and manifests **identify** exact files and detect corruption — they **cannot restore** deleted weight bytes. Re-downloading upstream weights after local cleanup would consume the permanent `100.000 GB` ledger (cleanup never refunds prior spend).

### A. Reproducible Completely Offline (Even After Local Model Cleanup)
- Programmatic audit recomputation (`verifier/recompute_audit.py` — `38/38` active-doc checks & `294` historical comparisons against committed JSON/CSV artifacts).
- Two-leaderboard harness self-test (`verifier/verify_adaptive.py --self-test`: `15/15` synthetic/CSPRNG/Metal-FTZ checks; `--regress-veto4` uses synthetic `build_stress_cases` tensors, no downloaded weights needed!).
- `exec/hw_counter_probe.py` (unprivileged macOS telemetry check, no weights).
- Rust `PLW\x01` unit & adversarial tests (`cargo test --offline --locked`) and `download_guard.py` loopback mock tests (`bash lab/living_weights/reproduce_living_weights.sh --skip-smollm`).
- Pure CPU/GPU synthetic checks in `audit_cycle3a_exec.py` (`65,536` patterns, `19` stress cases, `MODE_RAW` fallbacks).
- All committed tables, scorecards, CSVs, reports, prior-art dossiers, and theory math JSONs.

### B. Requires Original Licensed Model Files (Re-Obtain Pinned Upstream Inputs if Deleted Locally)

| Model | Role | License | Repo / Pinned Revision | Total Bytes | Key Weight SHA-256 / Manifest |
|---|---|---|---|---:|---|
| `SmolLM2-135M` | CPU roundtrip, `lifecycle_demo.py`, smoke | `apache-2.0` | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `269,060,552 B` | `model.safetensors`: `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` (`lab/realworld/holdout-v3/manifest.tsv`) |
| `Qwen2.5-0.5B` | Small dev LLM, `reproduce_hardest_failure.py` Ziv check | `apache-2.0` | `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` | `988,097,824 B` | `model.safetensors`: `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` (`lab/realworld/holdout-v4/manifest.tsv`) |
| `Granite-Embed-125M` | Encoder dev check | `apache-2.0` | `ibm-granite/granite-embedding-125m-english` @ `main` *(unpinned branch ref in v5 manifest)* | `249,313,784 B` | `model.safetensors`: `ee70cb80637b769409e4ccfde7d188bb2c564495d1a63cde3ca60741b2a7302d` (`lab/realworld/holdout-v5/manifest.tsv`) |
| `Qwen2.5-7B-Instruct` | Main 7B dev, `exp2`, `pav2`, `exact_merge_nax_v2`, `binade`/`nf12`, `reproduce_hardest_failure.py` | `apache-2.0` | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` | `15,238,339,496 B` | `4` shards + configs pinned in `lab/living_weights/evidence/dev_large_manifest.json` (`a1333e62...`, `f5d25a27...`, `8efdec4c...`, `1a72d403...`) |
| `SmolLM2-1.7B-Instruct` | 1.7B dev, `exp2`, `pav2`, `lossy_chart`, `bench_multiversion` | `apache-2.0` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` @ `31b70e2e869a7173562077fd711b654946d38674` | `3,424,887,312 B` | `model.safetensors`: `f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8` (`lab/living_weights/evidence/dev_large_manifest.json`) |
| `TinyLlama-1.1B-Chat-v1.0` | Former blind `slot_a` (now dev) | `apache-2.0` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` @ `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | `2,201,964,652 B` | `model.safetensors`: `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933` (`lab/living_weights/verifier/blind_eval_scorecard.md`) |
| `Phi-4-mini-instruct` | Former blind `slot_b` (now dev) | `mit` | `microsoft/Phi-4-mini-instruct` @ `cfbefacb99257ffa30c83adab238a50856ac3083` | `7,687,612,188 B` | `2` shards pinned in `lab/living_weights/verifier/blind_eval_scorecard.md` (`bc703090...`, `7ff79b9d...`) |

*(Derived local caches under `target/lw-models/*-{plw-rex*,spec-*,ba12-cache,int5spec-cache,pav2-*-cache}` are regenerable locally from the raw models above via their respective pack scripts with `0 B` downloads.)*

---

## 5. Checkpoint Screening, Sanitization & Withheld Local-Only Files

All `5` modified tracked files and all `157` files on disk under `lab/living_weights/adaptive/` (`135` non-ignored + `22` gitignored `__pycache__/*.pyc`) were screened for secrets, API keys, credentials, private prompts, personal home paths (`/Users/<user>`), machine hostnames (`BGM-*`), foreign emails, model weights, and binaries:
- **Secrets / tokens / credentials / hostnames / weights / binaries:** `0` found.
- **Private prompts / unseen model identities:** `0` found (`sealed_eval_plan.json` has `UNSELECTED_PRIVATE` slots and category names only; `downloads_authorized: false`).
- **Path relativization performed (no scientific numbers altered):**
  - `5` `.md` reports (`baselines_report.md`, `cycle3a_exec_report.md`, `hardware_diagnosis.md`, `PROVENANCE_AND_PRIOR_ART.md`, `prior_art_dossier.md`): converted `file:///Users/...` links to repo/file-relative links and `<repo-root>`.
  - `1` metadata JSON (`prior_art_table.json`): `"repo"` field set to `"pzm-review"`.
  - `7` `.py` scripts (`audit_binade_self_draft.py`, `audit_nf12_and_mlx_tuning.py`, `build_lossy_chart.py`, `bench_h14_h15_prototypes.py`, `verify_ba12_deep.py`, `run_cycle2_10pair.py`, `run_cycle3b_10pair.py`): replaced hardcoded `.venv-*` paths with `str(Path(__file__).resolve().parents[5] / ".venv-...")` and verified via `py_compile`.
  - **Pre- vs post-sanitization SHA-256 note for the `3` frozen-list `.py` files modified by path relativization** (`sealed_eval_plan.json` preserves the original pre-pause Cycle 3B lock hashes untouched):
    - `exec/bench_h14_h15_prototypes.py`: `9166dd9367c0d3e7...` → `7bbdeaa49115257ac2923c0e311677a459f085671e215e61ebcf50f355ef74be`
    - `exec/verify_ba12_deep.py`: `10ca4fab541d6fd8...` → `d1e4f291ab7b7f716905b885aac170a1645081c589ca128631a57d4da5cf7858`
    - `verifier/run_cycle3b_10pair.py`: `8bbe7d9b2f561744...` → `00ed464f4e1ee0206bf8460e8a588a8d0c7b1c606753498bdd274b5db14b105a`

### Local-Only Files Explicitly Withheld From Git (`6` non-ignored + `22` gitignored `.pyc`)

| File (unmodified local-only) | Reason Withheld |
|---|---|
| `lab/living_weights/adaptive/verifier/c3b_dev_run.log` | Interrupted `59/60` scratch log under `l1=159.88` contention; summarized in §1 above. |
| `lab/living_weights/adaptive/verifier/c2_qwen7b_core_10pair.json` | Frozen raw JSON whose `env_pre`/`env_post` process list records unrelated local OS/security daemon args (`jamf`, `wdavdaemon`); numeric CSV `c2_qwen7b_core_10pair.csv` and scorecard are committed. |
| `lab/living_weights/adaptive/verifier/c2_qwen7b_binade_10pair.json` | Same (`wdavdaemon` in `env_pre`/`env_post`); numeric CSV committed. |
| `lab/living_weights/adaptive/verifier/c2_qwen7b_nf12_10pair.json` | Same (unrelated local workspace path + `CoreSimulator` + `wdavdaemon` in `env_pre`/`env_post`); numeric CSV committed. |
| `lab/living_weights/adaptive/verifier/c2_smollm17b_core_10pair.json` | Same (unrelated local workspace path + `jamf`/`wdavdaemon` in `env_pre`/`env_post`); numeric CSV committed. |
| `lab/living_weights/adaptive/baselines/cycle2_smollm17b_smoke.json` | Exploratory raw smoke JSON containing `9` absolute local workspace paths; kept unmodified locally. |
| `lab/living_weights/adaptive/**/__pycache__/*.pyc` (`22` files) | Generated Python bytecode (already matched by `.gitignore`). |
