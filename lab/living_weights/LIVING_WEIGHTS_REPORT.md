# Prism Living Weights — Research & Engineering Decision Record

**Branch:** `living-weights` (branched from `main` `7449e62`, frozen tags `phase4-checkpoint`..`phase12-checkpoint` untouched)  
**Host:** Apple M5 Max (`applegpu_g17s`, 18 cores, 128 GiB unified memory, macOS `27.2.1`, `mlx==0.33.0`, NAX enabled, `rustc 1.100.0`)  
**Download Ceiling Ledger (`.living-weights-state/download_ledger.json`, outside Git):**  
- **Hard Limit:** `100,000,000,000 B` (`100.000 GB`)  
- **Cumulative Spent:** **`28,552,803,648 B` (`28.553 GB`, `28.55%`)** — `18.663 GB` dev (`Qwen2.5-7B-Instruct` `15.238 GB` + `SmolLM2-1.7B-Instruct` `3.425 GB`) + `9.890 GB` private sealed blind eval (`TinyLlama-1.1B-Chat-v1.0` `2.202 GB` + `microsoft/Phi-4-mini-instruct` `7.688 GB`), `0` retries, `0` over-ceiling bytes  
- **Reserved:** `0.000 GB` | **Remaining:** **`71,447,196,352 B` (`71.447 GB`)**

---

## Five Mandatory Checkpoint Statements (§9)

1. **One publicly defensible sentence:**  
   On an Apple M5 Max, Prism Living Weights executes unmodified BF16 LLMs directly from CRC32C-verified compressed storage (`PLW\x01` / `PRISM-SPEC`) with **`0` bit differences across every full-vocabulary logit** against stock MLX BF16, cutting `Qwen2.5-7B-Instruct` (`15.23 GB` decimal) peak OS footprint to **`11.64–12.83 GB` decimal (`10.84–11.95 GiB`, strictly `< 12.5 GiB` = `13.42 GB`)** while accelerating `batch=1` generation by **`1.353×–1.367×`** (`REX-4`, paired median ratio), **`1.385×` paired geomean (`74.88 / 54.35 = 1.378×` ratio of medians)** on `Phi-4-mini-instruct` *(now development evidence, formerly blind eval)*, and **`1.563× [1.525, 1.618]`** across 6 diverse prompts (`1.866×` code) via **`PRISM-SPEC MXFP4-E1M7`**, exceeding the `16 / H(W) = 1.516×` per-token full-weight-read bandwidth bound (amortized across verified tokens; source entropy is unchanged) with zero extra draft-model memory.
2. **Strongest counterexamples (disclosed upfront):**
   - **GPU-rail power penalty (`IOReport` `gpu_rail_only_ioreport_nj`):** Custom integer bit-unpacking kernels draw **`3.50–5.59×` higher raw GPU-rail `mJ/tok` on `Qwen2.5-7B`** (`3.29–7.51×` across all models incl. `Phi-4-mini` `rex3_lex`: `898.8 / 119.7 = 7.51×`) than stock MLX BF16 (`Qwen2.5-7B`: `896.9 mJ/t` raw `REX-4` / `739.8 mJ/t` raw `MXFP4-E1M7` [`714.1 mJ/t` above-idle] vs `211.5 mJ/t` raw stock MLX). `DRAM0`/`CPU Energy`/`ANE0` are frozen unprivileged on macOS `27.2.1` and `AppleSmartBattery.PowerTelemetryData` refreshes only at `~60 s` whole-laptop cadence, so **whole-system Joules/request is `UNVERIFIED_UNPRIVILEGED`**.
   - **Prior-art & baseline disclosures (Cycle 1 audit, `2026-12-21`):** `vLLM RFC #63626` (`2026-10-25`) predates `REX-4`'s 15-exponent-window + escape + CSR exception core. Official `Binade` ships `binade/mlx/draft.py` (separate `+4.50 b/w` `Q4_G64` draft -> `16.57 b/w` / `18.21 GB` peak on `Qwen2.5-7B`, fails `M=1` Contract A/B due to `gemv_wide` order) — not benchmarked in `frontier_report.md`. **`TinyLlama-1.1B` and `Phi-4-mini-instruct` are now development evidence** (never unseen again).
   - **Former blind `PRISM-SPEC` regime limit (`Phi-4-mini-instruct`):** On `Phi-4-mini-instruct` (tied `200,064`-vocab `lm_head`, `τ = 2.85`), `PRISM-SPEC` did not exceed `1.516×` in aggregate (`1.142×`; `prose = 0.954×`, while `code = 1.530×`) and lost to `REX-4` (`74.88` vs `61.60 tok/s`).
   - **Prefill & exactness tradeoff:** Bit-identical `layer-exact` prefill remains `3.0–4.3×` slower on `M=14/128` (`1.29×` geo / `1.31×` med at `M=2048`), while faster zero-scratch `level-b-fused` (`1.5–1.9×` slower) flipped greedy tokens on `Phi-4-mini-instruct` (`top1 = 15/31`) and must never be claimed bit-identical.
   - **Physical 16 GB hardware gap:** **UNVERIFIED.** All capacity tests ran on a `128 GiB` M5 Max under a controlled `12.5 GiB` budget; physical 16 GB Mac confirmation requires running [repro_physical_capacity.sh](repro_physical_capacity.sh) on actual 16 GB hardware.
3. **Linked verified scorecards:**
   - Reality audit (41 local Safetensors + 2 HF cache): [reality_audit.md](evidence/reality_audit.md)
   - Track A/D information bounds & quantized probe: [bounds_report.md](bounds/bounds_report.md)
   - Beyond-exponents mantissa/cross-model/evolutionary discovery: [moonshot_math_report.md](moonshot/moonshot_math_report.md)
   - `PRISM-SPEC` prior-art audit & `MXFP4-E1M7` / `MXFP4-CS` report: [prior_art.md](prism_spec/prior_art.md), [prism_spec_report.md](prism_spec/prism_spec_report.md)
   - Frontier & competitors (ZipNN, OpenZL, Zstd, Binade, NF12, MLX-DFloat): [frontier_report.md](competitors/frontier_report.md)
   - Independent paired Phase 3 scorecard + energy + veto clearance: [phase3_final_scorecard.md](verifier/phase3_final_scorecard.md)
   - Unsealed frozen blind evaluation (`TinyLlama-1.1B` & `Phi-4-mini-instruct`): [blind_eval_scorecard.md](verifier/blind_eval_scorecard.md)
4. **One-command fresh-checkout reproduction:**
   ```bash
   # Offline CPU-only verification (~40s, 0 B downloaded: Rust v7_living 8/8, download_guard 23/23, SmolLM2-135M PLW roundtrip + 7/7 corruption rejection)
   bash lab/living_weights/reproduce_living_weights.sh

   # Full 15.24 GB Qwen2.5-7B-Instruct Gate 4 capacity & exactness reproduction (explicit opt-in download via guarded ledger)
   bash lab/living_weights/reproduce_living_weights.sh --with-7b --allow-download
   ```
5. **Next experiment most likely to overturn the conclusion:**  
   Measure **full-SoC / wall-plug Joules per token** (privileged `powermetrics` or external USB-C/AC power meter) on `Qwen2.5-7B-Instruct` AND run [repro_physical_capacity.sh](repro_physical_capacity.sh) on a **physical 16 GB Apple Silicon Mac**. If DRAM power savings do not offset the `3.3–5.6×` GPU-rail unpack energy penalty, compressed BF16 execution is a capacity + latency win at higher energy/token; conversely, moving the bit-unpacking path to lower-power SIMD/NAX instructions or proving net wall-plug savings resolves the energy question decisively.

---

## Gate-by-Gate Summary & Decision Record

| Gate | Status | Key Verified Evidence | Decision |
|---|---|---|---|
| **Gate 0 — Opportunity & First Experiment** | **PASSED** | 41/41 local models audited (`13.415 GB`); Phase 11 T5/BART stored `F32` (BF16/FP16-in-FP32) corrected transparently; 512 MiB ring `REX-4 ILV-512` `1.307×` vs MLX BF16 (`0` diffs; `CtrlU16` control `0.98×`), CSPRNG `16.00 b/w` fallback; `OpenZL 0.3.0`, `ZipNN 0.5.4`, `Binade 0.1.4`, `NF12 1.1.0`, `MLX-DFloat 0.2.2` benchmarked. | **KEEP** two-tier `PLW\x01 dense` (`10.64 b/w`) + `REX-4`/`REX-3` + `PRISM-SPEC`; **KILL** variable-gather GPU codecs (`C2_2_3_8`, `C2_3_8`, `EXP3-8`, `PHUFF32`, `REX-RICE` ran `0.46–0.82×`). |
| **Gate 1 — Exact Bounded Streaming (`PLW\x01`)** | **PASSED** | Pure safe Rust (`#![forbid(unsafe_code)]`, 0 external crates, `PTN\x01` preserved): `Qwen2.5-7B` `15.231 -> 10.128 GB` (`dense`, `10.639 b/w`, **`5.7 MiB` peak RSS**) / `11.473 GB` (`rex4`, `934 MB/s`) / `10.732 GB` (`rex3`, `690 MB/s`); ARM64 CRC32C `15–22 GB/s`; `100%` SHA-256 restore; `11/11` & `7/7` corruptions rejected. | **KEEP** `PLW\x01` as unified streaming + zero-copy execution container. |
| **Gate 2 — Real Execution (`>=20%` mem, `>=97%` speed)** | **PASSED** | `Qwen2.5-7B` `rex4_lex` `40.33 tok/s` (`1.367×`), `12,479 MB` (`-24.0%`); `rex4_lbf` `39.91 tok/s` (`1.353×`), `12,382 MB` (`-24.6%`); `rex3_lbf` `34.14 tok/s` (`1.158×`), `11,641 MB` (`-29.1%`); `SmolLM2-1.7B` `rex4` `123.0–143.8 tok/s` (`1.21–1.29×`), `-22.7%`; `Granite-125M` `-27.5%`, `0` diffs. | **KEEP** `REX-4` (`layer-exact` default for strict `BIT_IDENTICAL`) and `REX-3` (`-29%` max-capacity tier). |
| **Gate 3 — Specialist Dominance & Blind Replication** | **PASSED (with caveats)** | Beats fair `binade_r4_official` (`--wire --cache 2G`: `36.28 tok/s`, `13,982 MB` peak, `pf14/128 146/137 ms`, `19.6–27.5 b/w` CSPRNG) & `nf12` (`38.97 tok/s`, `15,202 MB` peak, `NON_ID` `6.18M` diffs, `28 b/w` CSPRNG) across `Qwen2.5-7B`, `SmolLM2-1.7B`, and unseen blind `Phi-4-mini-instruct` (`1.385×`, `BIT_ID` ALL) & `TinyLlama-1.1B` (`1.148×`, `BIT_ID` ALL). **`PRISM-SPEC MXFP4-E1M7`** reaches **`1.563× [1.525, 1.618]`** agg (`1.866×` code) on `Qwen2.5-7B` at `11.95 GiB` peak (`0` diffs), while honest blind eval shows it trails `REX-4` on 200K-vocab `Phi-4-mini` (`61.60` vs `74.88 tok/s`). | **KEEP** `REX-4` (`layer-exact`) for universal latency+memory dominance; **KEEP & REFINE** `PRISM-SPEC MXFP4-E1M7` for large (`>=7B`) / high-predictability workloads; restrict `level-b-fused` to explicitly opt-in non-bit-identical prefill. |
| **Gate 4 — Capacity (`12.5 GiB` Budget)** | **CONTROLLED PASS; PHYSICAL OPEN** | Under `12.5 GiB` (`13.42 GB` decimal) budget on `Qwen2.5-7B`: raw BF16 (`15.58–16.43 GB`), `binade_r4` (`13.98 GB` peak), and `nf12` (`15.20 GB` peak) all **exceed** `12.5 GiB`; **only Prism** (`rex3` `11.64 GB` / `10.84 GiB`, `rex4` `12.38–12.48 GB` median / `12.57 GB` max = `11.71 GiB`, `PRISM-SPEC e1m7` `12.83 GB` / `11.95 GiB`, `bs8` `11.91 GB` / `11.09 GiB`) fits strictly under `12.5 GiB` with `0` swapouts and `0` bit diffs (vs lossy `mlx_q8`/`mlx_q4` failing greedy match). Physical 16 GB Mac run remains **UNVERIFIED** pending hardware access ([repro_physical_capacity.sh](repro_physical_capacity.sh)). | **PAUSE** physical claim until run on actual 16 GB Mac; report controlled cap separately. |
| **Gate 5 — Entire Life (Scaled to 7B)** | **PASSED** | Full 7-stage verified trace on BOTH `SmolLM2-135M` (`269 MB`) and `Qwen2.5-7B-Instruct` (`15.231 GB`, [gate5_qwen7b.json](rust_stream/gate5_qwen7b.json)): streaming `PLW\x01` -> ARM64 CRC32C verify -> cold zero-copy load -> inference -> live LoRA fine-tuning with fused zero-scratch backward kernel (`rex4_512_bwd_dx`: `0.67s/step`, Stage 5 `11,696 MB` `mx_peak` / **`13,929.8 MB` (`12.97 GiB`) Stage 5 OS footprint** due to `1,819 MB` `decode_rex_cpu` malloc; **`11,870.5 MB` (`11.06 GiB`) Stage 7 resumed OS footprint** — `3.77 GB` below `~15.64 GB` raw BF16 / `4.56 GB` below Phase 3 `16.43 GB` `mlx_bf16`) -> `PLW\x01` delta + `3/3` crash truncations rejected -> fresh-process resume with **`0 / 152,064` post-update logit bit diffs** and bit-identical loss/weights/optimizer/40B PCG64 RNG. | **KEEP** — strongest end-to-end systems proof of the Living Weights thesis. |

---

## Beyond-Exponents Research Synthesis

1. **Why the `~10.5 b/w` single-model mantissa wall is real ([moonshot_math_report.md](moonshot/moonshot_math_report.md)):**  
   SVD low-rank + exact residual (22 matrices), 2D DCT-II / S-transform / MED reversible lifting, scalar K-means + residual, held-out ML predictors (LR / MLP / Hist-GBDT / Order-2), and intra-model cross-tensor probes (`Qwen2.5-7B` untied `2.18 GB` `embed_tokens ↔ lm_head`: `cos = 0.0009`) all fail to beat `~10.5 b/w`. The `0.037–0.049 b/w` `I(mant; exp)` signal matches the exact analytical i.i.d. Gaussian (`0.0533 b`) / Laplace (`0.0280 b`) binade PDF slope; `m3..m0` are `<= 0.0005 b/bit`.
2. **Genuine new discoveries beyond pure exponent coding:**
   - **Unseeded evolutionary discovery (`auto_discover.py`) `em8_csr` (`[exp_lo5, mant_hi3]` 256-entry codebook + 5b raw) + row/col exponent shift `em3_rc`:** reaches **`10.5226 b/w`** on all 7.615B 2D weights of `Qwen2.5-7B-Instruct` (`-0.1126 b/w` below `H_exp+8`) and cuts `REX-3` escapes by `-15.7%`.
   - **Cross-model fine-tune deltas (5 real offline families):** affine ordered-int deltas beat solo compression by up to **`-20.7%`** (`roberta_base -> roberta_go_emotions`: `498.7 -> 335.0 MB`) and `-17.7%` (`vit_base -> facial_emotions`); `expalign` hits `-57.4%` vs raw on FP16-in-FP32 (`bge -> e5`).
   - **Lossless compression of quantized weights (Track D):** conditioning `q` on free stored `q_center = -bias/scale` + joint `(scale, bias)` coding saves **`11.6–13.1%`** on `Q4 g128` (`3.69–3.76 b/w`), and **`MXFP4` `E8M0` collapses `-85%` to `-90%`** even at `T=256, a16` (`4.04 b/w`).
   - **`PRISM-SPEC` (`MXFP4-E1M7` & `MXFP4-CS`, [prism_spec_report.md](prism_spec/prism_spec_report.md)):** Because single-model lossless BF16 cannot beat `~10.5 b/w`, exceeding the `16 / H(W) = 1.516×` per-token full-weight-read bandwidth bound (without changing source coding entropy) requires amortizing full-weight reads across speculative tokens inside the *same* compressed representation. `MXFP4-CS` achieves `11.2585 b/w` (`~11.05 b/w` with `E8M0` collapse), and branch-free `MXFP4-E1M7` (`exp = (S-4) + ((0x65544320u >> (q<<2)) & 0xF) + (b>>7)`, `13.007 b/w`, `0` bit diffs) exceeds `1.516×` on `Qwen2.5-7B-Instruct` (`1.563× [1.525, 1.618]` aggregate, `1.866×` code, `11.95 GiB` peak OS footprint).

---

## Priority Checklist Status (User's 7 Ordered Objectives)

1. **Solve prefill performance:** `9.2×` speedup on `7B M=14` (`459.7 -> 49.7–52.8 ms`) and `5.9×` on `M=128` (`517.3 -> 88.1–107.0 ms`) via Metal `4.10` NAX `mpp::tensor_ops::matmul2d` (`level-b-fused`, `0 B` scratch) plus `0`-bit-diff `layer-exact` (`687–997 ms` at `M=2048`, `1.29×` MLX).
2. **Establish specialist dominance:** Beats fair `Binade` (`--wire --cache 2G`) and `NF12` on decode speed, real OS peak footprint (`< 12.5 GiB` vs both rivals `> 12.5 GiB`), `M=128` prefill, CSPRNG raw fallback, and bit-exact fidelity across `Qwen2.5-7B`, `SmolLM2-1.7B`, and unseen `Phi-4-mini-instruct`.
3. **Demonstrate physical capacity:** Controlled `12.5 GiB` proof complete & audited; portable one-command kit [repro_physical_capacity.sh](repro_physical_capacity.sh) ready for an actual 16 GB Apple Silicon Mac (physical 16 GB hardware not locally attached).
4. **Scale lifecycle experiment to 7B:** Complete & verifier-approved (`gate5_qwen7b.json`: `11.06 GiB` Stage 7 OS footprint, `0.67s/step` fused zero-scratch backward, `0/152,064` post-update logit diffs).
5. **Measure long contexts (2K, 8K, 32K):** Complete & verifier-approved (`longctx_qwen7b.json`: `0` bit diffs + `16/16` exact gen at `2K/8K/32K`; `32K` `rex3` `15.18 GB` vs MLX `19.32 GB` = `-4.14 GB` OS savings, `0` swapouts).
6. **Measure energy efficiency:** Complete via unprivileged macOS `IOReport` `GPU Energy` (`nJ` resolution); exposes honest `3.3–7.5×` higher GPU-rail `mJ/tok` for custom bit-unpackers vs stock MLX (`DRAM`/`CPU`/`ANE` rails frozen unprivileged; `MXFP4-E1M7` saves `-20%` GPU-rail energy vs `REX-4`).
7. **Preserve download budget:** `28.553 GB` cumulative spent / **`71.447 GB` remaining** out of `100.000 GB` hard ceiling.
