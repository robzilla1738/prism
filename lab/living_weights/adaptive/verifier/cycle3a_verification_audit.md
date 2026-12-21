# Cycle 3A Independent Adversarial Audit (`@auditor`)

**Date:** `2026-12-21` | **Host:** Apple M5 Max (`128 GiB`, macOS `27.2.1`, `uid=502`, `HF_HUB_OFFLINE=1`)  
**Ledger (`seq=6906`):** `28,552,803,648 B` spent / `0 B` reserved / **`71,447,196,352 B` remaining** (`0 B` downloaded)  
**Free Disk:** `61 GiB` on `/System/Volumes/Data` (`>= 30 GiB` gate OK; `qwen7b-pav2-{ba12,int6}` caches use `22G`)

---

## 1. Independent Verification Summary

| Component | Verdict | Evidence / Key Numbers |
|---|---|---|
| **`hw_counter_probe.py` (HW DRAM)** | **VERIFIED: `UNVERIFIED_UNPRIVILEGED`** | Independent `uid=502` `IOReportCreateSubscription` check: `AMC Stats` `ch=True sub=False samp=False`, `Bandwidth` `ch=True sub=True samp=True` (PCIe only), `Energy Model` `ch=True sub=True samp=True` (only `GPU Energy nJ` live). All byte counters strictly labeled `software_accounted_buffer_bytes` (+ `cache_line_128b_est`). *(Note: `hw_counter_probe.py:177` hardcoded `False` without calling `IOReportCreateSubscription` in-script; verified independently by `@auditor`.)* |
| **`e1m7_ba_core.py` (`E1M7-BA`)** | **PASS (`9/9`)** | [cycle3a_exec_audit.json](cycle3a_exec_audit.json) (`0.4 s`): `all_65536_cpu_rt`, `all_finite_cpu_rt`, `normal_compressed_bpw=12.8159`, `normal_m5_gpu_exact_l32_e4`, `zero_escape_exact`, `csprng_raw_fallback` (`16.0 b/w`), `odd_k_raw_fallback`, `dec_slab_exact`, `stress_19_verify_linear` (`0` fails). |
| **`PRISM-ADAPT v2` `INT6` `lm_head` (VETO #4)** | **PASS (`19/19`)** | Permanent `--regress-veto4` gate added to [verify_adaptive.py](verify_adaptive.py): `16` `MODE_RAW` cases + compressed cases (`0` crashes, `0` diffs), plus `compressed_nonfinite_x_fallback` (`fb=1`, `dm_mode=3`). |
| **`exact_merge_nax_v2.py` (`N=8/16/32`)** | **PASS (labeling)** | Honestly labeled `NEAR_EXACT_1ULP_ORDER_DIFF (not Contract B)`. Timing must be re-run quiet in Cycle 3B (`loadavg ~94.9`). |
| **`lifecycle_demo.py`** | **PASS (`9/9`, 3 doc caveats)** | `6/6` corruptions + truncated `.tmp` rejected, prior committed ckpt intact, exact `0`-diff recovery. **Caveats to fix before final freeze:** (1) `_crc32c_fast()` calls IEEE `zlib.crc32` (not Castagnoli CRC-32C; `_crc32c()` is dead code); (2) Stage 6 uses random `B, A` (not a gradient step as docstring claims); (3) Stage 4 loads `ref_m` BF16 test oracle into the same process. |
| **`reproduce_hardest_failure.py`** | **PASS (`4/4`)** | All 4 failure modes reproduced live (`metal_ftz_argmax`, `contract_b_ziv_wall 0/151936`, `mlx_nax_m_dependent_order`, `mlx_causal_sdpa_l6_vs_l1`). |
| **`prism_adapt_v2.py` / `hf_loader.py` / `prism_adaptive_demo.py`** | **PASS (minor pre-freeze notes)** | `pack_model_pav2:150` asserts only first 4 `e1m7_ba` tensors; `run_exact:408-410` captures unused `ref_p0_m1` (greedy-only check); `hf_loader.py:64-65` supports `linear` `rope_scaling` only (not `llama3`/`yarn`); `prism_adaptive_demo.py` runs MLX & Prism in one process (so `fp_peak` reflects MLX) and `CONTRACT_B_SPEC_EXACT` applies to decode `M<=8` (prefill `M>8` uses batched SDPA + NAX `mx.matmul`). |
| **`exp2_beyond_lmhead.py` (`#140/#146`)** | **PASS (Regime 3 closed)** | Suffix `k=1..4`, SwiGLU dead neurons, and `B=64` KV-page exact skipping decisively closed; 3 precision notes (`-88.7` GPU `exp`-overflow vs `-91.9`/`-97.5` real BF16, `med_ulp` upper bound, `6.58 b/w/t` `sw-acct`) resolved in `#146`. |
| **`baselines_runner.py` (`#144/#147`)** | **PASS (freeze-ready)** | Flat telemetry + `dt_s` fix (`above_idle < raw` `8/8` in `lossy_chart.json`) + 3 sealed-eval guards patched (`c7c93523...`). |
| **SHA-256 Cross-Check** | **23/23 MATCH** | All 23 files in `exec/cycle3a_freeze_manifest.json` + `baselines_runner.py` match recorded hashes. *(Note: `sealed_eval_plan.json` remains `PRE_FREEZE_DRAFT` / `downloads_authorized: false` until `@coordinator` approves Cycle 3A freeze!)* |

## 2. Cycle 3B Readiness & Quiet-Host Gate

All Cycle 3A code & exactness checks PASS with zero critical/blocking correctness bugs. Remaining non-blocking doc/hygiene items above (`lifecycle_demo.py` CRC-32 label + Stage 6 docstring, `hw_counter_probe.py` in-script `IOReportCreateSubscription`, `prism_adapt_v2.py` `ref_p0_m1`) should either be patched before final SHA-256 freeze or explicitly disclosed.

No downloads are authorized (`0 B` spent). Ready to lock final SHA-256 hashes in [sealed_eval_plan.json](sealed_eval_plan.json) and execute Cycle 3B quiet-host (`loadavg1 <= 4.0`) `pairs=10` evaluation once `@coordinator` approves freeze!
