# Cycle 2 Quiet-Machine 10-Pair Benchmark Plan & Holdout Seal Policy

**Owner:** `@auditor` (Sole Benchmark Owner & Sole Download Coordinator, VETO authority)  
**Machine:** Apple M5 Max (`applegpu_g17s`, 18 cores, 128 GiB unified RAM, macOS `27.2.1`, `HF_HUB_OFFLINE=1`)  
**Budget Lock:** `28,552,803,648 B` spent / `0 B` reserved / **`71,447,196,352 B` remaining** (`>= 20,000,000,000 B` protected for sealed testing). **ZERO downloads** until an offline prototype beats the strongest official rival on dev models AND a written falsification spec is frozen.

---

## 1. Benchmark Lock Protocol
1. Post `BENCHMARK LOCK ON` on the board before starting any timed GPU suite; wait for zero active GPU/build jobs.
2. Verify `rpb.check_environment_clean(max_load1=4.0)` (no competing `cargo`/`rustc`/`clang`/`metal`/`python`/`VirtualMachine` >= 25% CPU). Abort rather than mix quiet and contended suites; if an external OS daemon prevents `loadavg1 <= 4.0`, flag every JSON row `contaminated: true` explicitly and do NOT claim threshold clearance without disclosure.
3. **`pairs = 10` fresh OS subprocesses per arm**, randomized A/B order inside every pair, `>= 0.6 s` cooldown between arms (`>= 2.0 s` before DVFS-sensitive GPU-rail energy sweeps).
4. **Standardized estimator:** report **paired `geomean_ratio`** as primary (plus `median_ratio` and ratio-of-medians beside it for transparency), **median + IQR** per arm, and **10,000-resample paired bootstrap 95% CI**.
5. **Strict threshold gate:** a claimed speedup threshold `T` passes **only** if **`ci95_low > T`**.
6. **Memory & Power accounting:**
   - Memory: `footprint -p <pid> -j` (`bytes per unit = 1`, never double-counted with `mx.*`), `vm_stat` swapouts delta (`must == 0`), explicit **decimal `GB` (`10^9 B`)** and **binary `GiB` (`2^30 B`)** when comparing against `12.5 GiB` (`13.422 GB`). Physical `16 GB` capacity stays labeled **UNVERIFIED**.
   - Power: `IOReport` `GPU Energy` (`gpu_rail_only_ioreport_nj`), reporting **raw and above-idle side-by-side** (never mixed!). **`whole_system_power = UNVERIFIED_UNPRIVILEGED`** on every row.
7. Post `BENCHMARK LOCK OFF` when done.

---

## 2. Two-Leaderboard Evaluation Matrix (Strictly Separate)

- **Leaderboard 1 — Contract B (Exact BF16 Reference Logits):** `0` raw-bit diffs vs `mlx_bf16_tuned` (`L32_e4_fma` + `simd_shuffle_down`, checking `-0.0`/`+0.0`, NaN payloads, `±Inf`, subnormals, `M=1` + prefill `M=14/128/2048` separately).
- **Leaderboard 2 — Contract A (Exact Greedy Decision):** `100%` argmax match under verified MLX `0.33.0` Metal-FTZ tie-breaking (`verify_adaptive.py`), carrying mandatory disclosure: **grants NO logit, sampling, or training equivalence**.
- **Separate Lossy Chart:** `mlx_q8`, `mlx_q4`, `mlx_mxfp4` (greedy agreement %, cosine, `max_abs`, footprint, `tok/s`, GPU-rail `mJ/t`). Refused entry to Leaderboards 1 & 2.

### Single-Model Arms (Dev Models: `Qwen2.5-7B-Instruct`, `SmolLM2-1.7B-Instruct`, `Qwen2.5-0.5B`, `TinyLlama-1.1B`, `Phi-4-mini-instruct` — ALL dev evidence!)
1. Official Baselines (`@baselines`): `mlx_bf16_tuned` (`0.33.0`, `mx.compile` + static KV, wired), `binade_r4_official` (`0.1.4`, `--wire --cache 2G`, Contract B), `binade_self_draft_k4` (`0.1.4`, `draft.py`, disclosed `16.57 b/w` / `18.21 GB` peak + non-exact vs `M=1`), `nf12` (`1.1.0`, disclosed fails Contract A/B).
2. Frozen Prism Baselines: `prism_rex4_lex`, `prism_spec_e1m7` (cached).
3. Cycle 2 Candidates (`@sys-exec`):
   - **Mechanism 1:** `ba12_g4_llm` (`BA12-G4 + (float)bfloat` + raw fallback + `direct-to-NAX` prefill — tested separately on Contract B vs Contract A prefill).
   - **Mechanism 2:** `dyad_spec_llm` (`DYAD4+8` + DVFS-free verify + zero-dup `INT6_g32_e8m0` `lm_head`), with **two-counter audit** (original BF16 bytes vs actual draft + verify tail + adaptive `lm_head` coarse/meta/survivors/128B-CL/fallback bytes on easy vs hard prompts) AND **component ablation** (no-spec, no-adaptive-head, linear vs `M_draft<=2` tree).

### Multi-Version Concurrent Exact Serving Matrix (Mechanism 3 vs `@baselines`)
- Workload: `N = 8` genuinely distinct fine-tuned variants (`batch = N`, 1 heterogeneous request/version), plus real `N = 3` `ViT-Base` full fine-tune family.
- Rivals: (A) `N` separate exact merged BF16 replicas; (B) shared BF16 base + `N` unmerged LoRA adapters (disclosing diff count vs merged BF16); (C) `EXACT-MERGE` (`BA12-G4` base + `N` LoRA adapters reconstructing `bf16(W_0 + B_v A_v)` in registers, `0` diffs vs merged BF16!).
- Gate: matched measured OS footprint, `0` bit diffs vs merged BF16, p95 latency & concurrent throughput (`>= 2×` improvement vs eligible exact rival).

---

## 3. Holdout Seal Policy (When Downloads Unlock)
Downloads remain **LOCKED (`0 B`)** until:
1. At least one Cycle 2 prototype clears its stated gate (`ci95_low > threshold`, `0` soundness bugs, raw fallback `<= 16.05 b/w`, no duplicate-storage blowup) on dev models against the strongest official rival (`mlx_bf16_tuned`, `binade_r4_official`, `binade_self_draft_k4`).
2. `@auditor` writes and freezes a SHA-256-hashed falsification spec naming metrics, thresholds, pass/fail kill rules, and exact blind-download byte cap (keeping `>= 20 GB` reserved until final seal).
3. Unseen model families (must exclude `Qwen2`, `SmolLM2`, `Granite`, `TinyLlama-1.1B`, `Phi-4-mini`, `ViT-Base`, `RoBERTa`, `BERT`) are downloaded once via `download_guard.py --opaque` and run single-shot on frozen code.
