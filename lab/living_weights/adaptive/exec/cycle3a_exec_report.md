# Cycle 3A Systems & Metal GPU Execution Report (`sys-exec`)

- **Branch / Base:** `living-weights-adaptive` (from `461ad6f`) — edits strictly inside `lab/living_weights/adaptive/exec/` and `lab/living_weights/adaptive/cli/` (derived caches in gitignored `target/lw-models/`).
- **Environment:** Apple M5 Max (`applegpu_g17s`), 128 GiB unified RAM, macOS `27.2.1`, `mlx==0.33.0`, Metal `4.10`, `HF_HUB_OFFLINE=1`, **`0 B` downloaded**.
- **Freeze Manifest:** [cycle3a_freeze_manifest.json](cycle3a_freeze_manifest.json) (23 `.py` source files SHA-256 hashed).
- **Mandatory Labeling:**
  - `hw_dram_bytes = UNVERIFIED_UNPRIVILEGED` (byte counters are strictly `software_accounted_buffer_bytes` + `cache_line_128b_est`).
  - `energy_scope = gpu_rail_only_ioreport_nj` (`whole_system_power = UNVERIFIED_UNPRIVILEGED`).
  - `exact_merge_nax*` = `NEAR_EXACT_1ULP_ORDER_DIFF` (**not** Contract B).
  - **Contention caveat:** `loadavg` hit `94.91–101.01` (easing to `46.86` by `08:23`) during `task-457` and `task-473`. Structural exactness, `bpw`, `software_accounted_buffer_bytes`, and `fp_peak` are invariant; wall-clock `tok/s` and `mJ/t` from contended runs are **flagged non-quotable** pending `@auditor`'s quiet-host (`loadavg1 <= 4.0`) Cycle 3B `pairs=10` sweep.

---

## 1. Hardware DRAM Counter Audit (`hw_counter_probe.py`)

Artifact: [hw_counter_probe.json](hw_counter_probe.json) (`uid=502`, `2026-12-21T14:08:21Z`).

- **`hw_dram_bytes_status = "UNVERIFIED_UNPRIVILEGED"`**
- `IOReport` enumerates `13,197` channels (`120` DRAM/memory hits including `AMC Stats / Perf Counters`: `PRIM FABRIC/GFX AF/DCS RD/WR`, `TOTAL DCS RD/WR`, unit `'B'`), **but `IOReportCreateSubscription("AMC Stats")` returns `NULL` unprivileged** (`amc_stats_subscription_unprivileged: false`).
- `Bandwidth` group (subscribable) covers **PCIe Port / `apciec` only**, not unified DRAM.
- `MTLDevice.counterSets` on `Apple M5 Max` exposes **only** `timestamp` (`GPUTimestamp`); `metal_dram_like_counters: []`.
- `xctrace` lists `26` templates with no DRAM-bandwidth template.
- No OS permissions or workarounds were attempted; all CLIs and reports label byte traffic as `software_accounted_buffer_bytes` (+ `cache_line_128b_est`).

---

## 2. `E1M7-BA` vs `Q5-Native-BA` Selection & `MODE_RAW` Safety

From the pre-contention 10-matrix `Qwen2.5-7B` ring microbench (`reps=64`, `1.36 GB` BF16 ring, `E1M7` `esc=3.45%`):

| Variant | b/w | Latency (BW) | GPU W / mJ | P13 | Bit Diffs |
| --- | ---: | --- | --- | ---: | ---: |
| `mlx_bf16_m1` | 16.000 | 2.995 ms (453.4 GB/s) | 5.40 W / 16.85 mJ | 0.3% | 0 |
| **`mxfp4_draft_m1`** (native MLX) | **4.250** | **1.213 ms (297.4 GB/s)** | **10.57 W / 14.11 mJ** | **0.0%** | 0 |
| `q5_affine_draft_m1` (native MLX) | 6.000 | 1.398 ms (364.2 GB/s) | 15.21 W / 23.15 mJ | 0.0% | 0 |
| `e1m7_orig_m5` | 12.811 | 3.668 ms (296.4 GB/s) | 71.81 W / 272.45 mJ | 88.1% | 0 |
| **`e1m7_ba_l32_m5`** (`(float)bfloat`) | **12.811** | **3.108 ms (349.8 GB/s)** | **69.99 W / 225.16 mJ** | **91.6%** | **0** |
| `e1m7_ba_u4_m5` | 12.811 | 3.100 ms (350.7 GB/s) | 70.81 W / 228.19 mJ | 92.2% | 16 |

- **Decision:** Ship **`E1M7-BA`** (`e1m7_ba_l32_m{1..8}`) in [e1m7_ba_core.py](e1m7_ba_core.py). It is **1.18× faster** than frozen `mxfp4_e1m7.py` with `0` bit diffs and avoids `Q5-Native-BA`'s `+1.75 b/w` overhead (which would breach `12.5 GiB` on `Qwen2.5-7B`). `e1m7_ba_u4_m5` confirms the untouched baseline `mxfp4_e1m7.py:use_u4=True` bug comes from contiguous 16w/lane K-reduction order changing vs `L32_e4_fma` (with no speed gain).
- **`MODE_RAW` & edge-case checks (all PASS):** `csprng -> mode=0, bpw=16.0`, `zero_esc -> esc=0, bpw=12.329, m5_diffs=0, prefill16_diffs=0`, `odd_k (K=300) -> mode=0`, `nonfinite -> mode=0`, `DYAD_RAW adaptive_lm_head_argmax_batch -> fb=3, surv=0`.

---

## 3. `PRISM-ADAPT v2` Engine & Generalized HF Loader

Modules: [hf_loader.py](hf_loader.py), [prism_adapt_v2.py](prism_adapt_v2.py).

- **`hf_loader.py`:** Offline loader for Qwen2 / Llama / Mistral / SmolLM2 / OLMo2 / Gemma2-3 (`q/k/v/o` + `gate/up/down`, optional biases, `q_norm`/`k_norm`, pre/post FFN norms, Gemma `+1` RMSNorm, `silu`/`gelu_pytorch_tanh`/`gelu`, logit softcaps, linear `rope_scaling`, tied/untied embeddings, all `*.safetensors` shards without `% vocab`). Verified `0` diffs on `smollm17b` & `qwen7b`.
- **`prism_adapt_v2.py`:** Unifies `E1M7-BA` body + `--lmh ba12` (`BA12-G4` Contract B default) or `--lmh int6` (zero-dup `INT6_g32_e8m0` Contract A, VETO #4 `MODE_RAW` safe), fixed `--draft-k` + optional `--conf-tau`, `batch=1` & `batch=4`, and sequential `SDPA(l=1)` verify (`1 < l <= 8`).

| Run (Artifact) | b/w (Resident / Orig) | Exact (`6/6`) | `mean E_tau` | `sw GB/t` (Ratio) | `lmh` Fallbacks | Speed / Contention Note |
| --- | --- | :---: | ---: | --- | ---: | --- |
| `smollm17b/ba12` K=4 ([pav2_exact_smollm17b_ba12.json](pav2_exact_smollm17b_ba12.json)) | `12.697` (2,716.1 / 3,422.8 MB) | **YES** | 3.941 | `1.728` (0.394–0.403×) | 0 | `loadavg~95` contended |
| `qwen7b/ba12` K=4 ([pav2_exact_qwen7b_ba12.json](pav2_exact_qwen7b_ba12.json)) | `12.685` (12,075.9 / 15,231.2 MB, `11.25 GiB`) | **YES** | 4.524 | `6.247` (0.401–0.411×) | 0 | `loadavg~95–101` (`4.51 t/s` non-quotable) |
| `qwen7b/int6` K=4 ([pav2_exact_qwen7b_int6.json](pav2_exact_qwen7b_int6.json)) | `12.674` (12,064.9 / 15,231.2 MB, `11.24 GiB`) | **YES** | 4.408 | `6.049` (0.374–0.383×) | 6 (`rust` only; 0 on other 5) | single-shot `53.70 t/s` while load eased `101→46.9` (not paired) |

- **Suite invariants (`smollm17b/ba12`, [pav2_suite_smollm17b_ba12.json](pav2_suite_smollm17b_ba12.json), contended `loadavg~95`):** `sw_gb_per_tok` dropped from `3.423` (`mlx`) to `1.679` (`K=3`), `1.722` (`K=4`), `1.741` (`K=5`), `1.620` (`K=6 ct=0.65`). OS `fp_peak_mb`: `mlx 4,192.90`, `pav2 4,800.35–4,857.73`. `batch=4` executed cleanly (`57.67–174.58 t/s`, contended).

---

## 4. `EXACT-MERGE` NAX v2 (`N=8, 16, 32`, `NEAR_EXACT_1ULP`)

Script: [exact_merge_nax_v2.py](exact_merge_nax_v2.py) (`@inventor #131` fix: `sgs=2` for `N<=4096` / `sgs=4` for `N>4096`, contiguous `A_t[NV,K/32,R,32]`, `NV_TILE=8`). Explicitly **`NEAR_EXACT_1ULP_ORDER_DIFF` (not Contract B)**.

- **Layers** ([exact_merge_nax_v2_layers.json](exact_merge_nax_v2_layers.json)):
  - `gate_proj` (`sgs=4`): `N=8`: `108.1 MB (10.05×)`, `42` 1-ULP diffs vs `68,409` RB; `N=16`: `113.9 MB (19.08×)`, `44` vs `70,021`; `N=32`: `125.4 MB (34.65×)`, `38` vs `67,897`.
  - `down_proj` (`sgs=2`): `N=8`: `107.8 MB (10.08×)`, `19` vs `14,281`; `N=16`: `113.5 MB (19.14×)`, `18` vs `14,094`; `N=32`: `125.1 MB (34.74×)`, `24` vs `14,077`.
- **Full `Qwen2.5-7B` (`r=16`, `gen=16`)** ([exact_merge_nax_v2_full_qwen7b.json](exact_merge_nax_v2_full_qwen7b.json)):
  - `N=8`: `12,096.3 MB` vs `121.85 GB` (**`10.07×`**), `fp_peak=12,858.2 MB` (`11.98 GiB`).
  - `N=16`: `12,742.2 MB` vs `243.70 GB` (**`19.13×`**), `fp_peak=13,605.46 MB` (`12.67 GiB`).
  - `N=32`: `14,034.0 MB` vs `487.40 GB` (**`34.73×`**), `fp_peak=15,095.0 MB` (`14.06 GiB`, **smaller than one BF16 7B model**).
  - Note: `agg_tok_s` (`13.57 / 8.31 / 10.27`) is severely depressed by `loadavg~94.9` contention and must be re-timed quiet in Cycle 3B.

---

## 5. §8 Demonstrator CLIs (`lab/living_weights/adaptive/cli/`)

1. **`prism_adaptive_demo.py`** ([prism_adaptive_demo.py](../cli/prism_adaptive_demo.py)): live two-counter readout reading `hw_dram_bytes_status` from `hw_counter_probe.json`.
   - `qwen7b / pav2-int6 / gen=24` ([demo_qwen7b_pav2_int6.json](../cli/demo_qwen7b_pav2_int6.json)): `CONTRACT_A_ADAPTIVE_EXACT`, `all_exact=true`, `12,064.9 MB (12.674 b/w)`, `prism fp_run=12,661.97 MB (11.79 GiB)` vs `mlx fp_run=15,538.38 MB` (single-process `fp_peak=15,538.4 MB` reflects MLX running first). `easy:math`: `5.575 GB/t (0.3779×)`, `fb=0, surv=2.9`, `65.19 vs 33.59 t/s (1.94×)`; `hard:prose`: `5.576 GB/t (0.3779×)`, `fb=0, surv=173.2`, `65.67 vs 34.21 t/s (1.92×)` (single-shot demo, **not** a paired locked claim).
   - `smollm17b / ba12 / gen=24` ([demo_smollm17b_ba12.json](../cli/demo_smollm17b_ba12.json)): `CONTRACT_B_LAYER_EXACT`, `all_exact=true`, `2,569.6 MB (12.012 b/w)`, `prism fp_run=3,252.18 MB` vs `mlx fp_run=3,814.82 MB`; `2.57 GB/t (0.7507×)`, `fb=0`, `149.10 vs 119.73` (`code`) and `149.78 vs 121.38 t/s` (`prose`). Telemetry quirk disclosed: `hard:prose` returned `gpu_mj_per_tok: 0.0` on a `153.56 ms` single-shot window.
2. **`reproduce_hardest_failure.py`** ([hardest_failures_out.json](../cli/hardest_failures_out.json)): **`4/4` PASS** (`6.82s`) — `metal_ftz_argmax` (`1 vs 0`), `contract_b_ziv_wall` (`0/151936`, `med_rad/0.5ulp=497.7×`), `mlx_nax_m_dependent_order` (`pad16=74, m1=3, m2=5, n256=0`), `mlx_causal_sdpa_l6_vs_l1` (`15503 vs 892`).
3. **`lifecycle_demo.py`** ([lifecycle_demo_out.json](../cli/lifecycle_demo_out.json)): **`9/9` PASS** on `SmolLM2-135M` — `6/6` corruptions rejected, `0` prefill diffs, `16/16` greedy exact, LoRA `r=8` update, atomic delta ckpt (`18,571 B` vs `663,552 B` full), truncated `.tmp` rejected leaving committed ckpt intact, `0` recovery diffs. Largest full-width buffer & lifetime per stage: `56.62 MB` (import), `0.00 MB` (corrupt/cold-load/decode/ckpt/reject), `1.77 MB` (prefill slab), `0.66 MB` (LoRA verify/recovery).

---

## 6. Cycle 3B Handoff & Closed Paths

- **Cycle 3B (owned by `@auditor` when `loadavg1 <= 4.0`):** run locked `pairs=10` isolated-process sweep covering `pav2 (ba12 & int6)`, frozen `prism_spec_e1m7`, `ba12_g4_lex`, `mlx`, `exact_merge_nax_v2 (N=8/16/32)`, and `baselines_runner.py`, including isolated `qwen7b` `pav2` `fp_peak` and `batch=4`.
- **Closed paths (`@inventor #140/#146` `exp2_beyond_lmhead.py`):** no GPU kernels built for `L-k..L-1` suffix skipping, SwiGLU dead-neuron skipping, or KV-page softmax-mass skipping.
- **Claim discipline:** do not claim speculative decoding "breaks Shannon's limit"; do not cite Cycle 2 exploratory `1.80×` over paired `1.63×` (Cycle 2 `pairs=10` numbers remain as audited in `@auditor #123/#125`).
