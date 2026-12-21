# Pre-Registered Sealed 3-Family Evaluation & Falsification Specification

**Status:** `PRE_FREEZE_DRAFT` (`0 B` downloaded; NO weights may be fetched until `@coordinator` approves code freeze AND `@auditor` populates SHA-256 hashes of all frozen source files in [sealed_eval_plan.json](sealed_eval_plan.json)).  
**Owner:** `@auditor` (Sole Benchmark Owner & Sole Download Coordinator, full VETO authority).  
**Host:** Apple M5 Max (`applegpu_g17s`, 18 cores, 128 GiB unified RAM, macOS `27.2.1`, `HF_HUB_OFFLINE=1` during all execution).

---

## 1. Download Budget, Privacy & Disk Safety Contract

| Constraint | Value |
|---|---:|
| Hard mission ceiling | `100,000,000,000 B` (`100.000 GB`) |
| Current cumulative spent (`.living-weights-state/`, `seq=6906`) | `28,552,803,648 B` (`28.553 GB`) |
| Current remaining allowance | `71,447,196,352 B` (`71.447 GB`) |
| **Sealed 3-family sub-cap (strict hard limit)** | **`<= 18,000,000,000 B` (`18.000 GB` decimal)** |
| **Minimum remaining post-seal (protects `>= 20 GB` floor)** | **`>= 53,447,196,352 B` (`53.447 GB` decimal)** |
| Current free disk (`/System/Volumes/Data`) | `87 GiB` |
| Minimum free disk required before & during eval | `>= 30 GiB` (download/pack sequentially; delete derived blind caches only AFTER evidence JSON + hashes are verified; deletion never refunds ledger!) |

**Strict Blinding Rules:**
1. All reservations use `download_guard.py reserve --opaque` (`0` repo IDs, URLs, filenames, revisions, OIDs, or model-identifying hashes in `download_ledger.json`).
2. Model identities (`slot_1`, `slot_2`, `slot_3`) and prompt texts remain **100% private from `@inventor` and `@sys-exec`** until single-shot execution finishes and the scorecard is frozen.
3. Zero code edits, hyperparameter retuning, threshold changes, or per-model mode switches are permitted after freeze (`--no-edits` gate). If a loader fails on an unseen HF architecture pattern that was claimed supported, record the failure honestly before deciding whether to publish or patch (any patched rerun must be labeled `POST_UNSEAL_PATCH`, never `sealed`).

---

## 2. Unseen Model-Family Eligibility & Exclusion List

Must select **3 distinct open-licensed (`Apache-2.0` / `MIT` / similarly permissive, ungated) native BF16 causal LM families**, exercising architectural diversity (e.g., dense standard GQA/MHA, different vocab size, tied vs untied `embed_tokens`/`lm_head`, QK-norm or sliding/hybrid norm or non-Llama FFN/RoPE where available). Total downloaded bytes across all 3 slots (`safetensors` + configs + tokenizers) **`<= 18,000,000,000 B`**; target slot mix spans `~1–4 B` / `~2–8 GB` each so at least one slot exercises `> 4 GB` sustained DRAM-bandwidth decode.

**Strictly EXCLUDED families (already seen in dev, `holdout-v3..v7`, or former blind eval):**
- `Qwen2` / `Qwen2.5` (`0.5B`, `7B`), `SmolLM2` / `Llama-Smol` (`135M`, `1.7B`), `Granite-Embed` (`125M`)
- `TinyLlama` / `LlamaForCausalLM` (`1.1B` — unsealed in `#80`, now dev evidence)
- `Phi-4-mini` / `Phi3ForCausalLM` (unsealed in `#80`, now dev evidence)
- Encoder/vision/audio/legacy families on disk: `ALBERT`, `MiniLM`, `AST`, `BART`, `BERT`, `BGE`, `ColBERT`, `DeBERTa`, `DistilBERT`, `E5`, `ViT` (`facial_emotions`, `falconsai_nsfw`, `vit_base`, `vit_tiny`), `T5`/`FLAN-T5`, `GPT-2`, `GTE`, `Jina`, `MobileNetV3`, `ModernBERT`, `mxbai`, `mBERT`, `Nomic`, `Pythia`, `ResNet`, `RoBERTa`, `Snowflake`, `Swin`, `Wav2Vec2`, `Whisper`, `YOLOS`.

---

## 3. Private Workload, Metrics & Protocol

Each of the 3 sealed families runs under **`BENCHMARK LOCK ON`**, **`pairs = 10` fresh OS subprocesses per arm**, randomized A/B ordering inside every pair, `>= 0.6 s` cooldown (`>= 2.0 s` before DVFS energy probes), `gen_tokens = 64` (and `>= 64` for Contract A checks), with standardized **paired `geomean_ratio`** primary (+ `median_ratio` & ratio-of-medians), median/IQR per arm, and **10,000-resample paired bootstrap 95% CI**.

**Private Prompt Categories (7 distinct inputs, hidden until unseal):**
1. `short_code` (~16–32 tok prompt, deterministic code completion)
2. `short_math` (~16–32 tok prompt, step-by-step arithmetic/algebra)
3. `short_prose` (~24–48 tok prompt, open-ended creative/expository prose)
4. `multilingual` (~24–48 tok prompt, non-English script e.g. ES/FR/DE/JA/ZH)
5. `long_prompt` (`M = 128` and `M = 2048` prefill context)
6. `high_entropy` (ambiguous/adversarial low-predictability prompt)
7. `chat_instruct` (conversational instruction following)

**Measured Fields per Sample (NO missing top-level fields):**
- `decode_tok_s` (`batch = 1` AND `batch = 4` separately)
- `cold_ttft_ms`, `warm_ttft_ms`, `prefill_14_ms`, `prefill_128_ms`, `prefill_2048_ms`, `total_request_ms`
- `fp_load_bytes`, `fp_run_bytes`, `fp_peak_bytes` (`footprint -p <pid> -j`, `bytes per unit = 1`; reported in BOTH decimal `GB` and binary `GiB`)
- `swapouts_delta` (`vm_stat`, must disclose any non-zero system-wide delta)
- **Live Two-Counter Byte Accounting (NOT hardware DRAM traffic unless verified):** `software_accounted_buffer_bytes` (`orig_bf16_bytes_read` vs `prism_actual_bytes_read`: draft + verify + `lm_head` coarse + meta + intermediate R/W + `128 B` cache-line-adjusted tail + fallbacks), `fallback_count`, `survivor_pct`, plus **`hw_dram_bytes_status = "VERIFIED" | "UNVERIFIED_UNPRIVILEGED"`** (audited independently against unprivileged `MTLDevice.counterSets`, `IOReport` `AMC`/`DCS`/`MCC`/`Memory`/`GPU Stats`, and `xctrace`). NEVER label software-accounted buffer bytes as "measured physical DRAM traffic" unless an actual hardware counter confirms them.
- `gpu_mj_per_tok_raw`, `gpu_mj_per_tok_above_idle`, `pstate_p13_pct` (`gpu_rail_only_ioreport_nj`; any `0.0 mJ/t` `IOReport` glitch flagged and excluded with valid `n`)
- `whole_system_power = "UNVERIFIED_UNPRIVILEGED"`, `physical_16gb_capacity = "UNVERIFIED"`
- **Quiet-host pre-flight gate & contamination disclosure:** Refuse to start Cycle 3B / sealed timing unless `loadavg1 <= 4.0` and no competing heavy CPU/GPU processes are running. Record `contaminated` flag + `loadavg_before` / `loadavg_after` + competing process list on every sample. If external OS load spikes mid-run, report **clean-only** AND **all-pairs** transparently side-by-side; NEVER cite exploratory peaks (e.g., `1.80×`) over paired `geomean_ratio` (`1.63×`).

**Two-Leaderboard Arms (Strictly Separate):**
- **Ref:** `mlx_bf16_tuned` (`mlx==0.33.0`), `mlx_0322_wired` (matched ref for `binade`), `mlx_0324` (matched ref for `nf12`).
- **Contract B (`0` raw-bit diffs):** `ba12_g4_lex`, `prism_rex4_lex`, `prism_spec_e1m7` (frozen), `binade_r4_official` (`0.32.2`), and `PRISM-ADAPT v2` (if shipped in Contract B mode).
- **Contract A (`100%` exact greedy under MLX `0.33.0` Metal-FTZ tie-breaking; explicit non-equivalence disclosure):** `PRISM-ADAPT v2` (if Contract A mode), plus explicit pass/fail check on `binade_sd4_official` (`0.32.2`) and `nf12_official` (`0.32.4`).
- **Separate Lossy Chart:** `mlx_q8`, `mlx_q4`, `mlx_mxfp4` (refused entry to Leaderboards 1 & 2).

---

## 4. Pre-Registered Falsification Thresholds (`ci95_low > T`)

**Summaries MUST include BOTH (i) equal-weight mean across the 3 families AND (ii) leave-largest-family-out!**

| Claim ID | Claim Under Test | Pass Condition (per-family & aggregate) | Automatic FALSIFICATION Rule |
|---|---|---|---|
| **C0 — Integrity & Safety** | Lossless container, raw fallback, crash rejection | `0` corruptions accepted (`>= 5` mutants + interrupted write); `CSPRNG <= 16.05 b/w` (`MODE_RAW`); `0` `KeyError`/crash fallbacks across all 3 families (including permanent regression test for VETO #4 `18/18` `MODE_RAW` `KeyError: 's1'`). | **ANY** silent corruption acceptance, `CSPRNG > 16.05 b/w`, or unhandled crash falsifies C0. |
| **C1 — `BA12-G4` Energy-First Exact** | Contract B exact + DVFS-free low GPU-rail energy vs `REX-4` & beats `Binade R4` | `0` raw-bit diffs (`m14`, `dec64`, `m128`) vs `mlx_bf16`; `ci95_low > 1.0` vs `mlx_bf16` speed; **equal-family `rex4/ba12` GPU-rail `mJ/t` ratio `ci95_low >= 2.0×`**; peak footprint `< binade_r4_official` (`0.32.2`) AND `< 12.5 GiB` on any slot `<= 16 GB`. | Non-zero bit diff, `ci95_low <= 1.0` vs MLX, or `rex4/ba12` GPU-rail `mJ/t` `< 2.0×` falsifies C1 on that family. |
| **C2 — `PRISM-ADAPT v2` Winning Fixed Config** | ONE fixed config improves over frozen `prism_spec_e1m7` with zero duplicate blowup | Contract B `0` diffs (or Contract A `100%` greedy exact across ALL `7` prompts × `64` tok, explicitly disclosed); `ci95_low > 1.0` vs `mlx_bf16_tuned`; **`ci95_low > 1.0` vs frozen `prism_spec_e1m7`** (equal-family & leave-largest-out); peak OS footprint `< 1.0×` raw BF16 (`< 12.5 GiB` for `<= 16 GB` models); **two-counter `prism_actual_bytes_read / orig_bf16_bytes_read <= 0.65×`** on `short_code` + `short_math`. | Any exactness failure, `ci95_low <= 1.0` vs `e1m7`, duplicate memory `>= BF16`, or two-counter ratio `> 0.65×` on structured prompts falsifies C2 (must revert to frozen `e1m7` / `BA12-G4`!). |
| **C3 — Mechanism Ablations (`>= 15%` contribution)** | Each claimed mechanism earns its complexity | (a) Self-speculation vs non-spec `BA12-G4`: **`>= 15%` speedup** (`ci95_low >= 1.15×`) on equal-family `short_code`+`short_math`; (b) `(float)bfloat` DVFS fix vs unpatched `REX-4`: **`>= 15%` lower GPU-rail `mJ/t`**; (c) Adaptive `lm_head` vs dense exact `lm_head` (if shipped): **`>= 15%` fewer `lm_head` bytes read** (incl. 128B CL + fallback) on structured prompts. | Any component contributing `< 15%` on its target metric is flagged **NON-ESSENTIAL / CUT**. |
| **C4 — Honest Regime Disclosures** | No cherry-picking | Report `high_entropy`, `multilingual`, `long_prompt`, `batch=4`, `cold/warm TTFT`, `prefill M=14/128/2048`, and `binade_sd4_official` raw speed side-by-side **even where Prism `< 1.0×`**. Report `"exceeds 16/H(W) per-token full-weight-read bound"`, **never** `"breaks Shannon's limit"`. | Omitting a failing category or mixing raw/above-idle energy / GB/GiB / Contract A/B invalidates the scorecard. |

---

## 5. Pre-Download Code Freeze & Cycle 3 Audit Checklist

Before ANY blind download executes, `@auditor` MUST record exact SHA-256 digests in [sealed_eval_plan.json](sealed_eval_plan.json) and verify `git status` contains zero unhashed source edits across:
- `lab/living_weights/adaptive/exec/` (all winning `*.py`, including `BA12-ADAPT` / `PRISM-ADAPT v2` engines and `N = 16, 32` `EXACT-MERGE` multi-model engines + `hw_counter_probe.py`)
- `lab/living_weights/adaptive/cli/` (`prism_adaptive_demo.py`, `reproduce_hardest_failure.py`, `lifecycle_demo.py`)
- `lab/living_weights/adaptive/baselines/baselines_runner.py` (flat telemetry keys + `--model-dir`) & `bench_multiversion.py` (`N = 8, 16, 32`)
- `lab/living_weights/adaptive/theory/exp2_beyond_lmhead.py` (whole-transformer exact skipping proofs independently re-checked before citing!)
- `lab/living_weights/adaptive/verifier/verify_adaptive.py` (including permanent VETO #4 `MODE_RAW` `KeyError: 's1'` regression gate)
- `lab/living_weights/adaptive/verifier/SEALED_EVAL_SPEC.md` (self-hash recorded before unsealing!)

Once frozen, the `<= 18.0 GB` `--opaque` blind fetch executes under `@auditor` control, followed by single-shot execution and unsealing.
