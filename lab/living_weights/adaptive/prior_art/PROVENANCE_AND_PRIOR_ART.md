# Prism Living Weights — Provenance, Licenses & Prior-Art Verdict (`PROVENANCE_AND_PRIOR_ART.md`)

**Auditor:** `@prior-art` (Independent Prior-Art, Provenance & Originality Falsification Auditor)  
**Search Date:** `2026-12-21` (Cycle 1, 2 & 3A finalized)  
**Repo / Branch:** `<repo-root>` @ `living-weights-adaptive` (from `461ad6f`)  
**Weight Downloads:** `0 B` (`HF_HUB_OFFLINE=1`)  
**Companion Artifacts:** [prior_art_dossier.md](prior_art_dossier.md), [prior_art_table.json](prior_art_table.json)

> [!CAUTION]
> **Scope & Legal Disclaimer**
> Findings reflect primary-source web searches conducted on **`2026-12-21`** (arXiv, GitHub, NeurIPS/ASPLOS/ISCA/ICML/ACL/VLDB/SIGKDD, Cloudflare Research, Google Patents, WIPO Patentscope), local read-only inspection of `.comp-repos/` and competitor venvs, and repo evidence in `lab/living_weights/`. **This document makes NO claim of worldwide priority, exhaustive literature/patent coverage, legal freedom-to-operate (FTO), infringement, or patent validity.** Patent references are strictly technical prior-art notes, NOT legal advice.

---

## 1. Four-Way Separation Discipline

1. **Literature Attribution (§2–§3):** What ideas, formats, algorithms, and empirical findings are already published and by whom.
2. **Code Provenance & Licenses (§4):** Verified commits, versions, licenses, exactness flags, and hazards in local repos and upstream references.
3. **Patent Questions (§5):** Representative published patents/applications (technical search only, NOT legal advice).
4. **Measured Performance (§6):** Platform-specific M5 Max verified measurements strictly separated from paper-reported CUDA/ASIC/M4 Max numbers and active VETOs.

---

## 2. Cycle 2 Originality Attacks — Candidates A, B, C

### Candidate A — `BA12-G4 + (float)bfloat` DVFS `GPUPH P13` Avoidance + Direct-to-NAX Zero-Scratch Exact Prefill
- **Encoding / Layout Verdict — KILLED (known prior art):**
  - Byte-aligned `[s, m]` + 4-bit exponent code / fixed-length 12-bit BF16 decode with escapes is directly preceded by:
    * **`dphnAI/nf12` (NeurIPS 2026, Metal commit `97c4101`, `2026-11-14`)**: fixed-length 12-bit tiled BF16 layout + verbatim escape table (`<= 16` instr, `Apache-2.0`).
    * **`cenconq25/Turbo-Lossless` (Roy Chan, `2026-04`)**: lossless 12-bit BF16 replacing 8b exponent with 4b group code (~0.03% escapes), 1 integer `ADD` decode, fused decode+GEMM on NVIDIA/AMD (no LUT/entropy coding).
    * **`vLLM RFC #63626` (`2026-10-25`)**: 15-exponent base window + escape code `15` (`-> +0`) + row-wise CSR exceptions in Triton GEMV.
    * **`ZipServ` (`arXiv:2603.17435`, ASPLOS 2026)**, **`ENEC` (`arXiv:2604.03298`, ISCA 2026)**, and **`US11416248B2` (Intel, `2020/2022`)**.
- **Direct-to-Register Compressed GEMM (Zero Global Scratch) — KILLED (general concept):**
  - **`ZipServ` (`ZipGEMM`)** decompresses straight into NVIDIA Tensor Core registers; **`Unweight` (`Cf-TR-2026.04.v1`, Apr 2026)** decodes into Hopper WGMMA shared memory; **`Binade` (`b8a0afa`)** runs fused R4 `gemv`/`wide`/`GEMM` with exact MLX summation-order parity; **`NF12`** runs fused Metal GEMV for `M <= 16`.
- **What Genuinely Survives as an Empirical / Systems Finding (as of `2026-12-21`):**
  1. **Apple Silicon M5 Max ALU-Unpack → `GPUPH P13` DVFS-Cliff Characterization & Mitigation:** While general DVFS-vs-memory-bound GPU power control and `IOReport` `GPUPH` monitoring are known, **no searched lossless BF16 weight-compression paper (`NF12`, `Binade`, `ZipServ`, `DFloat11`, `Unweight`, `ENEC`, `LeanSonic`) documented** that ~8 integer unpack ops/w + cross-lane `simd_any`/`popcount` ops push M5 Max `GPUPH` to **`P13` (`77.8–81.8%`)**, multiplying GPU-rail energy **`3.8–11.0×`** at identical DRAM bandwidth (`517–562 GB/s`) — nor that K-ordered byte-aligned `BA12-G4` + native `(float)bfloat` collapses `P13` to **`1.7%`** (`93.2 → 24.5 mJ`, **`1.68×` lower GPU-rail energy than `NF12` at `0` bit diffs**!). *(Note: unprivileged `IOReport` measures GPU-rail only; whole-system Joules remain `UNVERIFIED_UNPRIVILEGED`.)*
  2. **Zero-scratch Metal 4.10 Direct-to-NAX `BK=64` prefill** beating MLX BF16 on `M=14` MLPs (`1.80×`/`1.51×`) — *still pending exact `(UM, UN, KS)` order-matching to clear remaining `13/72/40` 1-ULP diffs*.
- **Mandatory Fix Flag (`@auditor #105` VETO #1):** `BA12-G4` currently lacks a `16.000 b/w` raw fallback (`CSPRNG` blows up to `28.001 b/w`). Must add raw fallback before final scoring.

### Candidate B — `DYAD-SPEC` (`DYAD4+8` Power-of-2 `E8M0` Sign-Magnitude + Conditional Exact Tail Dual-Used for Self-Speculation & Contract-A `lm_head`)
- **Status:** **COMPLETE** against `@inventor #110` verified `DYAD4+8` & `INT6_g32_e8m0` formulas *(note: if `@inventor`'s pending `dyad_spec_study.json` / `exact_merge_verify.json` introduces any new mechanism beyond `#110`, add an addendum)*.
- **Verdict — MOSTLY KILLED (individual components known); NARROW SYSTEM INTERSECTION SURVIVES:**
  - **Self-speculation / shared-bit drafting (KILLED as concept):** `Binade draft.py` (`0.1.4`/`0.1.5`, zero-download self-draft, `16.572 b/w` > BF16), `SPEQ` (`2510.18525`, 16 b/w ASIC), `BitNest` (`2610.02800`, W4+res→W8 dual-plane), `BS-Spec` (`2610.22877`, BFP MSB ASIC), `ML-SpecQD` (`2503.13565`, 20.25 b/w MXFP4+BF16), `NestedFP` (`2506.02024`, 16 b/w FP8+8b), `EAGLE-2` (`2406.16858`), `OPT-Tree` (`2406.17276`), `LoopFlash` (Dec 2026).
  - **Exact `lm_head` pruning & speculative-head optimization (KILLED as algorithm):** **`SpecPilot` (`arXiv:2611.02501`, `2026-11-02`: INT8 + per-row CS `lm_head` pruning during speculative verification)**, **`Weights That Stay` (`arXiv:2611.00506`, Oct 2026: on-chip megakernel keeping serial draft `lm_head` resident)**, **`CORAL` (`arXiv:2502.16880`, ACL 2025: grouped selective draft `lm_head`)**, `US10489468B2` (Meta, `2017/2019`), `FEXIPRO` (2017), `LEMP` (2015).
  - **Block power-of-2 scaling & progressive-to-lossless bin-offset residual coding (KILLED as general coding theory):** OCP Microscaling (`MX`, `E8M0` shared exponent block scale); classic **embedded progressive-to-lossless dead-zone / bitplane coding** (JPEG 2000 EBCOT, SPIHT — coarse bucket index + exact in-bin refinement to lossless recovery); progressive residual-sign quantization (`arXiv:2611.31089`, Chowdhury/Barai/Santhi, LANL, Nov 2026 — lossy, CDF-free); `SLQ` (`2605.02404`).
  - **What Genuinely Survives as a Narrow Unaddressed Intersection (as of `2026-12-21`):**
    1. **Exact bijective BF16 bin-offset refinement on `E8M0` uniform sign-magnitude grids (`SM4_g32_e8m0` + `0x7779b4980uL` 1B tail; `INT6_g32_e8m0` + `var`-bit tail = `11.693–11.820 b/w` on `lm_head`!)**: maps `mag=1..7` (or `1..31`) directly to contiguous BF16 `uint16` intervals with **0 escapes** on non-zero buckets, staying strictly `< 12.5 b/w` (solving `@auditor #105` VETO #2, and `~4.0–4.3 b/w` smaller than `Binade draft.py` `16.572 b/w`!).
    2. **Dual-using that single resident coarse stream** for BOTH self-speculative drafting AND zero-extra-copy certified Cauchy-Schwarz Contract-A `lm_head` argmax pruning (eliminating `SpecPilot`'s extra INT8 copy AND `Binade draft.py`'s `+4.5 b/w` extra draft copy simultaneously!).
    3. **Staying out of M5 Max `GPUPH P13` DVFS** (`<= 4` ALU ops/w, zero cross-lane escape ops on fast path) at `0` bit diffs (`L32_e4_fma` + MLX FTZ guard).
  - **Empirical risk to watch:** Must actually beat `binade_sd4` (`59.07–71.76 tok/s` at `16.96 GiB`) AND `ba12_bfloat` (`24.5 mJ`) on `@auditor`'s 10-pair quiet sweep while staying `< 12.5 GiB`!
- **Addendum — `@inventor #112` Final Cycle 2 Winners (`int5_rnd_e3` + `SM4_rnd_e2` + `ord_zz` delta):**
  - **`int5_rnd_e3` (`5.25 b/w` draft + `var`-tail `4/6/7/8b` = `12.197 b/w` 7B / `12.124 b/w` 1.7B, `95.5%` top1, `PrsK5 = 5.389`, `+49.9%` vs MXFP4 `3.596`):** Strongest surviving `DYAD-SPEC` intersection (`0.81 b/w` below `MXFP4-E1M7`, `4.37 b/w` below `Binade draft.py 16.57 b/w`, `0%` non-zero escapes). **Prior-art check:** `MXINT5` / `INT5 + E8M0` is studied for lossy/FPGA quantization, and embedded variable-bit in-bin refinement is classic JPEG 2000/SPIHT; **systems warning:** variable-bit `MXFP4-CS` previously ran `3.6×` slower on M5 Max verify than fixed-width `E1M7` — real GPU silicon must confirm `int5_rnd_e3` stays fast AND out of `GPUPH P13` DVFS!
  - **`sm4_rnd_e2` (`13.017 b/w` 7B, `4.51%` z-esc, `L0_down 11.73%`, `0x7779b4980uL`):** Honest caveat — slightly *larger* on average than `mxfp4_e1m7_ref` (`12.649 b/w`, `2.31%` esc), though `0%` non-zero esc and `<= 3` ALU ops/w! (`sm4_rnd_e3`, `sm4_flr_e2`, `q4_sym_e8m0` were honestly killed.)
  - **`ord_zz` (`0.694 b/w` on 8-step BF16 AdamW `SmolLM2-135M`, `lr=2e-5`):** **KILLED as delta-coding novelty** — order-preserving float-to-integer mapping is classic **`FPZIP` (Lindstrom, 2006)**, and incremental LLM checkpoint compression is covered by **`LMC` (`arXiv:2505.09810`)**, **`ULPack`**, **`FM-Delta` (NeurIPS 2024)**, and **`ZipNN`** XOR deltas. **Honest scope caveat:** 8 AdamW steps (`lr=2e-5`) is a tiny live-checkpoint interval, NOT a converged full-epoch domain fine-tune (`ViT→NSFW` remains `~72%` of raw)!

### Candidate C — `EXACT-MERGE` (In-Register `bf16(W_0 + B_v A_v)` Exact Post-Merge Rounding From One Compressed Base + `N` LoRA Adapters, Plus Exact Full-FT Affine Deltas)
- **Multi-Tenant Shared-Base LoRA Serving — KILLED (known prior art):**
  - `Punica` (`2310.18547`), `S-LoRA` (`2311.03285`), `CaraServe` (`2401.11240`), `dLoRA` (`2406.03095`), `vLLM Multi-LoRA`, `LoRAX` (Predibase), `FlashInfer` (`2501.01005`), `DeltaServe` (`2607.28848`, co-serving).
- **Double-Rounding & Static-Merge vs Dynamic-LoRA Mismatch — KNOWN ISSUE (not unknown phenomenon):**
  - GitHub issues in `huggingface/peft` (`merge_and_unload` / `safe_merge` casting `delta_weight` to BF16 prior to adding to `W_0`) and `vllm-project/vllm` (static merged checkpoint vs dynamic `--enable-lora` divergence at `T=0`), plus Axolotl/vLLM `lora_merge_aware: bf16` (train-inference alignment for GRPO/PPO) and `Scale-QLoRA` (2026, code-invariant native quantized-block adapter merging).
- **Lossless Full-FT Delta Storage & Lossy Full-FT Serving — KILLED (separate pieces):**
  - Storage: `FM-Delta` (NeurIPS 2024), `LMC` (`2505.09810`, IBM May 2025), `ZipNN` XOR checkpoint deltas.
  - Serving (lossy): `DeltaZip` (`2312.05215`, EuroSys 2025), `BitDelta` (`2402.10193`, NeurIPS 2024).
- **What Genuinely Appears Unaddressed (as of `2026-12-21`):**
  - **In-register exact post-merge `bf16(W_0 + B_v A_v)` reconstruction** inside a fused batched heterogeneous-version GPU kernel over a **compressed lossless BF16 base (`BA12-G4`)** on unified-memory Apple Silicon — guaranteeing **`0` bit diffs** vs `N` independently merged BF16 checkpoints (eliminating the `534,557`-diff unmerged-LoRA mismatch `@baselines #99` measured), alongside live fused **lossless full-FT affine/`ord` delta execution** (`H13`, tested on BF16 LLM fine-tunes, not just F32 ViT/RoBERTa).
  - **Skeptical referee / systems kill test:** Unmerged `B_v(A_v x)` costs `O(r(N+K))` FLOPs, whereas in-register `B_v @ A_v` costs `O(r·N·K)` FLOPs! Audit carefully whether `EXACT-MERGE` stays behind M5 Max DRAM bandwidth (and out of `GPUPH P13` DVFS!) or gets ALU-bound above small rank `r`! Also note honestly that full-FT deltas (`H13`) keep `~7–8 b/w` entropy (`~1.13–1.24×` BW ceiling at `N=8`).

### Cycle 3A Candidate Audit — `Q5-Native-BA` & `E1M7-BA` (Reusing Native `mx.quantized_matmul` as Embedded Draft Prefix)
- **`Q5-Native-BA` (`mx.quantized_matmul(bits=5, g=32, mode="affine")` with `scales = 2^E_b`, `biases = -15·2^E_b` + disjoint exact tail + `INT6_e8m0` `lm_head`):**
  - **Individual Pillars — KILLED / KNOWN:**
    * Calling native MLX `quantized_matmul(mode="affine")` as a self-draft: **`Binade` (`binade/mlx/draft.py`, Apache-2.0, `0.1.4`/`0.1.5`)** already uses MLX's native affine `QuantizedLinear` (`bits=4, g=64`) as the draft (on a *separate* `+4.5 b/w` copy → `16.572 b/w` total).
    * Power-of-2 scales + affine zero-point shift (`biases = -z·scale`): standard symmetric-to-affine quantization encoding + OCP Microscaling `E8M0` + PoT quantization literature (e.g., `PoTPTQ`); affine folding in **`FOSCAR` (`arXiv:2611.09722`, Nov 2026)**.
    * Progressive/nested multi-precision residual weight representations: **`Any-Precision LLM` (`arXiv:2402.10517`, ICML 2024 Oral)**, **`NestedFP` (`arXiv:2506.02024`, NeurIPS 2025)**, **`SPEQ` (`arXiv:2510.18525`, Oct 2025)**, **`Recurrent Residual Quantization (RRQ)` (`arXiv:2608.04048`, Luo/Dong/Cheng/Shen, Intel, `2026-08-04`)**, **`BitNest` (`arXiv:2610.02800`, Oct 2026)**, **`BS-Spec` (`arXiv:2610.22877`, Oct 2026)**, **`NestMSQ` (Kurz/Buschjäger/Lewandowski/Chen/Chen, `2026-11-29`)**.
    * Exact `lm_head` Cauchy-Schwarz screening: **`SpecPilot` (`arXiv:2611.02501`, `2026-11-02`)**, **`US10489468B2` (Meta, `2017/2019`)**.
  - **Narrow Surviving Intersection (as of `2026-12-21` — UNPROVEN on unseen families until Cycle 3B):** We found **no** prior published system configuring a **stock vendor/framework native affine `quantized_matmul` kernel (`bits=5, g=32, mode="affine"`)** with **power-of-2 `E8M0` scales and fixed offset bias (`-15·2^E_b`)** so that the native low-bit weight buffer serves *directly and unmodified* as **Stream 1** of a **lossless BF16 disjoint residual container** (`0` duplicate draft copy, `0` extra INT8 `lm_head` copy, native `396 GB/s / 20.9 W` draft path avoiding `GPUPH P13` DVFS, and `0` bit diffs / `100%` greedy parity vs sequential `M=1` MLX BF16). **Frame strictly as systems/representation unification, NOT a new algorithm.**
- **`E1M7-BA` (`uint4` + `(float)bfloat` + `simd_ballot`/`popcount` verify + `BA12-G4` embed + zero-dup `INT6_e8m0` `lm_head`):**
  - Strictly a **microarchitectural/DVFS engineering upgrade** over Cycle 1/2 `PRISM-SPEC MXFP4-E1M7` + `BA12-G4` (no new algorithmic claim beyond Candidate A's empirical `GPUPH P13` DVFS finding and Candidate B's narrow intersection).

---

## 3. `vLLM #63626` Author Handle Verification — RESOLVED
- **URL:** `https://github.com/vllm-project/vllm/issues/63626` (`[RFC]: Lossless 12-bit storage for BF16 dense weights to speed up memory-bound decode`).
- **Referenced Author & Prototype:** **`05yuki`** — [`github.com/05yuki/LLM-Fold12`](https://github.com/05yuki/LLM-Fold12) (format `HVX_P12_BF16`, lossless 12-bit per value layout: 4-bit group code over 15-exponent window + CSR exceptions + escape `15`→`+0`).
- **Date Discrepancy Note:** One search snippet dates `LLM-Fold12` around **October 2025**, while another dates vLLM RFC `#63626` around **October 25, 2026**; we did not fetch live GitHub JSON (offline/search-only discipline). **In either case, `05yuki/LLM-Fold12` and vLLM `#63626` strictly predate Prism `461ad6f` (`2026-12-21`) and establish `REX-4`'s core encoding as known prior art.**
- **Disambiguation (do NOT conflate):** `cenconq25/Turbo-Lossless` (Roy Chan, **April 2026**) is a *separate* public prototype with a similar 4-bit exponent group code + 1 integer `ADD` decode.

---

## 4. Code Provenance, Licenses & Notices

| Component | Path / Repo | Version / Commit | License | Key Provenance / Hazard Notes |
|---|---|---|---|---|
| **Prism Living Weights** | `pzm-review/` | `461ad6f` (base) → `living-weights-adaptive` | Apache-2.0 (`LICENSE`) | Pure safe Rust `PLW\x01` + Metal kernels. All Cycle 1/2 code inside `adaptive/` is clean-room; do not copy competitor code without Apache-2.0/BSD/MIT attribution. |
| **`binade`** | `.venv-comp/` & `.comp-repos/binade` | `0.1.4` inst / `b8a0afa` (`0.1.5`, `2026-12-03`) | Apache-2.0 | `diff -rq` (`@baselines #99`): `0.1.5` changes only `__init__.py` + 4-line check in `unpack.py`. Includes `binade/mlx/draft.py` self-draft (`Q4_G64`, `+4.5 b/w`). Pins `mlx==0.32.2`; `use_mma=False` on M5 Max. |
| **`nf12`** | `.venv-comp-nf12/` & `.comp-repos/nf12` | `1.1.0` dist (`__version__="1.0.0"`) / `97c4101` (`2026-11-14`) | Apache-2.0 | Metal backend PR #6 (Eric Hartford). Fixed 12-bit tiled layout; `NON_ID` vs MLX BF16 (`bf16t` only); **no CSPRNG fallback (`28.00 b/w`)**. |
| **`mlx-dfloat`** | `.venv-comp/` & `.comp-repos/mlx-dfloat` | `0.2.2` / `17e8738` (`2026-11-13`) | Apache-2.0 | Decode-only Level-A Metal kernels (`CAP=16192`); no encoder / fused GEMV. |
| **`zipnn`** | `.venv-comp/` | `0.5.4` | **PyPI wheel `MIT License`** (`LICENSE.txt` carries IBM/Drain3 copyright notice!); Paper `CC BY 4.0` | **License correction:** earlier `frontier_report.md` stated `Apache-2.0`; installed `zipnn-0.5.4.dist-info/licenses/LICENSE.txt` actually specifies `MIT License`. Also mutates `74.99%` BF16 caller buffer in-place; requires `torch<=2.10`. |
| **`openzl`** | `.venv-comp/` & `.comp-repos/openzl` | `0.3.0` / `4205864` (`2026-12-18`) | BSD License | CPU structured codec only. |
| **`Turbo-Lossless`** | `github.com/cenconq25/Turbo-Lossless` | `2026-04` (web-verified only) | Not verified in snippet | NVIDIA/AMD prototype (Roy Chan); separate from `vLLM #63626`. |
| **`Unweight`** | `github.com/cloudflareresearch/unweight-kernels` | `Cf-TR-2026.04.v1` (`2026-04`) | BSD 3-Clause | Hopper WGMMA only; hardware-incompatible with M5 Max. |
| **`LeanSonic`** | `github.com/tjm8874/LeanSonic` | `2026-11-26` (v0.1.0) | MIT | Blackwell `sm_120a/121a` only; hardware-incompatible with M5 Max. |

---

## 5. Technical Patent Notes (**NOT Legal Advice / NOT FTO**)

Search date `2026-12-21` via Google Patents / WIPO Patentscope (non-exhaustive; consult qualified patent counsel before any commercial claim):
- **`WO2021045810A1`** — *Lossless exponent and lossy mantissa weight compression for training deep neural networks* (Microsoft Technology Licensing LLC; Xi, Pudipeddi, Tremblay; filed `2020-06-09`, pub `2021-03-11`).
- **`US11416248B2`** — *Method and system for efficient floating-point compression* (Intel Corp.; Sim, Alameldeen, Nurvitadhi, Marr; filed `2020-03-28`, grant `2022-08-16`). Base-delta exponent compression.
- **`US10489468B2`** — *Similarity search using progressive inner products and bounds* (Meta Platforms / Facebook; Lytkin, Douze; filed `2017-08-22`, grant `2019-11-26`). Progressive inner products + Cauchy-Schwarz upper-bound pruning.
- **`US20240320433A1` (`WO2024205726A1`)** — *Speculative decoding in autoregressive generative artificial intelligence models* (Qualcomm Inc.; Lott, Lee, Soriaga, Hou; priority `2023-03-24`, filed `2023-10-02`, pub `2024-09-26`).

---

## 6. Measured Performance Separation & Explicit Originality Scope (Cycle 2 Verified Snapshot)
- **All 4 `@auditor` VETOs LIFTED (`#125`, `13/13` checks PASS in `cycle2_exec_audit.json`):** `ba12_core` (`5/5`, `CSPRNG 16.0 b/w`), `int5_core` (`4/4`, `CSPRNG 16.0 b/w`), `dyad_int6_lm_head` (`4/4`, `MODE_RAW` fixed in `int5_core.py:770` & `dyad_core.py:1437`), `stress_19_adaptive_contract_a = true`.
- **Cycle 2 `pairs=10` Verified Numbers (`Qwen2.5-7B-Instruct`, `@auditor #123`, `contaminated: true` disclosed):**
  - `ba12_g4_lex` (Contract B): `42.95 t/s` (`1.296× [1.282, 1.309]`), `11.78 GiB`, `284.8 / 266.3 mJ/t` (`P13=3.0%`, `2.75×` all-10 / `3.45×` low-load less GPU-rail mJ than `REX-4`).
  - `prism_spec_e1m7` (frozen, Contract B): `54.38 t/s` (`1.626× [1.583, 1.671]`), `11.86 GiB`, `849.8 / 833.2 mJ/t`, `0` fb.
  - `dyad_int5spec_adapt` (Contract A, **HOLD**): `53.49 t/s` (`1.632×`), `12.61 GiB > 12.5 GiB`, `803.8 / 788.3 mJ/t`, `8.0` fb/run, `6.259 GB/t` (did not beat frozen `e1m7` on median `tok/s`, memory, exactness, or `1.7B`).
  - `exact_merge_nax`: **near-exact `1-ULP` only** (`42/19/22` diffs vs merged BF16, vs `68,409` on Rival B unmerged; NOT Contract B!).
  - Strongest official Apple Silicon rival: **`binade_sd4_official`** (`0.1.4`, `Q4_G64` self-draft): `57.19 t/s` (`1.732×`), **`16.572 b/w` (`18.21 GB` = `16.96 GiB > 12.5 GiB`, disproving `binade/README.md:166`)**, **fails BOTH Contract A & B vs seq `M=1` BF16**. `nf12_official` (`44.34 t/s`, `15.20 GB`) also fails A & B.
- **Explicit Originality Scope (Where Novelty Is Killed, Narrow, or Unproven):**
  - **Killed (do NOT claim):** `REX-4/3` core encoding (`vLLM #63626`/`05yuki/LLM-Fold12`, `Turbo-Lossless`, `NF12`, `ZipServ`), `BA12-G4` encoding & zero-scratch register GEMM, zero-download self-drafting (`Binade draft.py`), abstract Cauchy-Schwarz `lm_head` pruning (`SpecPilot`, `US10489468B2`), Ziv BF16 rounding-bin (`H3`, also `0.00%`), geometric KV pruning (`LycheeCluster`, `Quest`, `RefineKV`), activation sparsity (`PowerInfer`, `CATS`, `TEAL`), dynamic trees (`EAGLE-2`, `OPT-Tree`), radix KV reuse (`SGLang`, `vLLM APC`), `T-MAC`/LUT/SVD/CLA (`H9–H11`), multi-LoRA serving (`Punica`, `S-LoRA`, `DeltaServe`), monotonic float→int checkpoint delta (`FPZIP`, `LMC`, `ULPack`, `FM-Delta`).
  - **Narrow Surviving Intersections (systems/representation unification, NOT new algorithms):** (1) **M5 Max `GPUPH P13` ALU-unpack DVFS-cliff discovery & collapse** (`BA12-G4`, `2.75–3.45×` GPU-rail mJ vs `REX-4` at `0` diffs), (2) **Disjoint lossless BF16 (`< 12.5–13.1 b/w`) dual-using a single `E8M0` / native affine `Q5` coarse prefix for BOTH self-speculative drafting AND zero-extra-copy Contract-A `lm_head` pruning** (pending Cycle 3A/3B win!), and (3) **In-register post-merge `bf16(W_0 + B_v A_v)` over a compressed lossless `BA12-G4` base** (currently `1-ULP` in `em_nax`, needs `0`-diff parity or strict near-exact labeling!).
  - **Still Unproven (do NOT claim yet):** `ci95_low > 2.0×` vs stock MLX (`False` in Cycle 2), beating `binade_sd4_official` (`57.19 t/s`) on a `pairs=10` quiet sweep while staying `< 12.5 GiB` & exact, generalizing to **3 genuinely unseen sealed model families** (pending Cycle 3B), whole-system Joules/request (`UNVERIFIED_UNPRIVILEGED`), physical `16 GB` Mac capacity (`UNVERIFIED`), and converged BF16 full-epoch fine-tune delta bandwidth (`ord_zz 0.694 b/w` was 8 AdamW steps only!).
- **Terminology & URL Hygiene:** Never claim speculative generation "breaks Shannon's limit" — use *"exceeds the `16 / H(W)` per-token full-weight-read bandwidth bound."* Notice key external primary URLs verified via `search_web` on `2026-12-21`:
  - `https://github.com/vllm-project/vllm/issues/63626` · `https://github.com/05yuki/LLM-Fold12` · `https://github.com/cenconq25/Turbo-Lossless`
  - `https://github.com/GuyShafir/binade` (`b8a0afa`) · `https://github.com/dphnAI/nf12` (`97c4101`) · `https://github.com/IonDen/mlx-dfloat` (`17e8738`) · `https://github.com/facebook/openzl` (`4205864`)
  - `https://github.com/cloudflareresearch/unweight-kernels` · `https://github.com/tjm8874/LeanSonic` · `https://github.com/parda21/NWC` · `https://github.com/SNU-ARC/NestedFP` · `https://github.com/SNU-ARC/any-precision-llm` · `https://github.com/SqueezeAILab/QuantSpec` · `https://github.com/hku-netexplo-lab/QSpec` · `https://github.com/HPMLL/ZipServ_ASPLOS26` · `https://github.com/LeanModels/DFloat11`
  - `https://arxiv.org/abs/2611.02501` (`SpecPilot`) · `https://arxiv.org/abs/2611.00506` (`Weights That Stay`) · `https://arxiv.org/abs/2611.09722` (`FOSCAR`) · `https://arxiv.org/abs/2611.31089` (LANL residual-sign) · `https://arxiv.org/abs/2610.22877` (`BS-Spec`) · `https://arxiv.org/abs/2610.02800` (`BitNest`) · `https://arxiv.org/abs/2609.21704` (`SpecQuant`) · `https://arxiv.org/abs/2608.04048` (`RRQ`) · `https://arxiv.org/abs/2607.28848` (`DeltaServe`) · `https://arxiv.org/abs/2606.15789` (`Tiled ANS`) · `https://arxiv.org/abs/2604.03298` (`ENEC`) · `https://arxiv.org/abs/2603.17435` (`ZipServ`) · `https://arxiv.org/abs/2603.08453` (`LycheeCluster`) · `https://arxiv.org/abs/2510.18525` (`SPEQ`) · `https://arxiv.org/abs/2506.02024` (`NestedFP`) · `https://arxiv.org/abs/2505.09810` (`LMC`) · `https://arxiv.org/abs/2504.11651` (`DFloat11`) · `https://arxiv.org/abs/2503.13565` (`ML-SpecQD`) · `https://arxiv.org/abs/2502.16880` (`CORAL`) · `https://arxiv.org/abs/2502.10424` (`QuantSpec`) · `https://arxiv.org/abs/2502.00922` (`Huff-LLM`) · `https://arxiv.org/abs/2411.05239` (`ZipNN`) · `https://arxiv.org/abs/2410.11305` (`QSpec`) · `https://arxiv.org/abs/2406.17276` (`OPT-Tree`) · `https://arxiv.org/abs/2406.16858` (`EAGLE-2`) · `https://arxiv.org/abs/2406.10774` (`Quest`) · `https://arxiv.org/abs/2402.10517` (`Any-Precision LLM`) · `https://arxiv.org/abs/2402.10193` (`BitDelta`) · `https://arxiv.org/abs/2312.07104` (`SGLang`) · `https://arxiv.org/abs/2312.05215` (`DeltaZip`) · `https://arxiv.org/abs/2311.03285` (`S-LoRA`) · `https://arxiv.org/abs/2310.18547` (`Punica`) · `https://arxiv.org/abs/2309.06180` (`vLLM`) · `https://arxiv.org/abs/2305.09781` (`SpecInfer`)
  - *Note:* `NestMSQ` (`2026-11-29`, Kurz et al.) & `RefineKV` (`2026-11`, Lian/Zhai/Liu) arXiv IDs were not displayed verbatim in search snippets — intentionally omitted rather than guessed!

---

## 7. User Priority #4 Deep-Dive Originality Verification (`#134`)

### 7.1 Side-by-Side Dissection: `<12.5 b/w` Lossless + Self-Spec + Certified `lm_head` (Zero Duplicate Copies) + DVFS-Free `(float)bfloat`

| System | Lossless `<12.5 b/w` BF16? | Self-Spec Draft (No Training)? | Certified Exact `lm_head` Pruning? | Zero Duplicate Copy? | DVFS-Free `(float)bfloat` / Commodity GPU? |
|---|---|---|---|---|---|
| **`SpecPilot`** (`2611.02501`, Nov 2026) | No | Uses external/draft spec | **Yes** (INT8 + CS bound) | **No** (extra INT8 `lm_head` copy) | NVIDIA GPU (loses to W12 on RTX PRO 6000) |
| **`Binade draft.py`** (`0.1.4`/`0.1.5`) | R4 is `12.07 b/w`, **+draft is `16.57 b/w`!** | **Yes** (native `Q4_G64`) | No | **No** (`+4.5 b/w` copy, `16.96 GiB`) | Metal/MLX (`use_mma=False` gen17; fails A/B vs seq `M=1`) |
| **`SPEQ`** (`2510.18525`, Oct 2025) | No (`~16.0 b/w`) | **Yes** (`E3M0` 4b) | No | **Yes** | **No** (custom PE ASIC) |
| **`BitNest`** (`2610.02800`, Oct 2026) | No (`W8` target) | **Yes** (W4+res) | No | **Yes** | Edge/single GPU |
| **`BS-Spec`** (`2610.22877`, Oct 2026) | No (`BFP` target) | **Yes** (MSB slice) | No | **Yes** | **No** (custom LUT-RAC ASIC) |
| **`ML-SpecQD`** (`2503.13565`, Mar 2025) | No (`20.25+ b/w`) | **Yes** (`MXFP4`) | No | **No** (`+4.25 b/w` copy) | Commodity CPU/GPU |
| **`NestedFP`** (`2506.02024`, May 2025) | No (`16.0 b/w` FP16) | No (SLO switch) | No | **Yes** | CUDA CUTLASS |
| **`Weights That Stay`** (`2611.00506`, Oct 2026) | No | Serial draft head only | No (keeps head on-chip) | N/A | H100/B200 megakernel |
| **`CORAL`** (`2502.16880`, ACL 2025) | No | Trained drafter | Approx (weight-grouped draft head) | N/A | GPU |
| **Prism Target (`Q5-Native-BA` / `DYAD-SPEC`)** | **`11.69–12.5 b/w` target** (`int5spec` currently `13.52 b/w`!) | **Yes** (embedded prefix) | **Yes** (Contract A, `0`-dup `INT6_e8m0`) | **Yes** (`0` extra copy) | **Apple M5 Max** (pending Cycle 3A/3B win!) |

**Brutal Verdict:** **Every single column individually exists in prior art** (and pairwise combinations exist: `Binade` = self-spec + lossless R4 *with extra copy*; `SpecPilot` = spec-decode + certified exact `lm_head` *with extra copy*; `SPEQ`/`BitNest`/`BS-Spec` = zero-dup self-spec *without lossless `<12.5 b/w` BF16 or certified `lm_head`*). **What IS genuinely differentiated (if Cycle 3A/3B actually clears `<12.5 GiB` + speed + `P13` energy)** is the **4-way systems intersection**: *one* `<12.5–13.1 b/w` lossless BF16 weight store whose single embedded `E8M0` / native affine prefix simultaneously drives (1) self-speculative drafting, (2) certified zero-extra-copy Contract-A `lm_head` pruning (`0` duplicate INT8 copy), and (3) DVFS-free `(float)bfloat` execution on commodity Apple Silicon with exact `M=1` parity. **Do NOT oversell individual pillars, and remember Cycle 2 `int5spec` is still at `12.61 GiB` (`13.52 b/w`) and `HOLD` — the intersection is unproven in shipping silicon until Cycle 3A/3B passes!**

### 7.2 Whole-Transformer Exact Adaptive Information Skipping (`exp2_beyond_lmhead.py` Attack Matrix)

| Domain | Prior Art Searched (`2026-12-21`) | Exact (`0`-ULP / Guaranteed `argmax`)? | Verdict & Brutal Reality |
|---|---|---|---|
| **Certified cross-layer interval / Lipschitz skipping** (`L-k..L-1`) | **`IBP`** (Gowal et al. 2018), **`CROWN`** (Zhang et al. 2018), **`α,β-CROWN`**, **`CALM`** (Schuster et al., NeurIPS 2022 — statistical, *not* exact!), **`LayerSkip`** (`2404.16710`, trained early exit + self-spec), *Selection-Safe Conformal Early Exit* (statistical coverage, *not* deterministic!), Lipschitz exit-depth margin invariance | Formal `IBP`/`CROWN`/Lipschitz bounds are **exact** (for tiny nets / small perturbations), **NOT** practical on 28L BF16 LLMs; `CALM`/`LayerSkip`/Conformal are **non-exact** | **Prior art exists for the bound math.** On real 28–32L BF16 LLMs, worst-case Jacobian/interval propagation typically explodes exponentially by `k=1..2` layers (expect vacuous bounds — verify in `exp2_beyond_lmhead.py`!). |
| **Certified EXACT KV-cache page skipping** | **`BLASST` / Skip-Softmax** (`arXiv:2512.12087`, Dec 2025, NVIDIA/Rice/UC Davis/Meta; TensorRT-LLM & FlashInfer — exact upper bound `exp(m_local - m_global) < λ`!), **`Quest`** (`2406.10774`), **`LycheeCluster`** (`2603.08453`), **`RefineKV`** (Nov 2026), **`InfLLM`** (`2402.04617`), **`H2O`** (`2306.14048`); lossless compression: `LoomKV`, `SplitZip`, `ExANS` | **`Quest`, `LycheeCluster`, `RefineKV`, `InfLLM`, `H2O` are ALL approximate/heuristic.** **`BLASST`** uses a rigorous upper bound — approximate for tuned `λ`, theoretically exact for BF16 only at `λ < 2^-10 / ctx` (score gap `> 17–20`) | **Bound formula is KILLED by `BLASST` (`2512.12087`) & `LycheeCluster` (`2603.08453`).** Narrow check: *does* `exp(s_max - m_best) < 2^-10 / N_pages` (strict Contract-B `0`-ULP BF16 rounding!) actually skip a meaningful fraction (`>= 40%`) of real 32K KV pages without breaking FP32 attention sum order? |
| **Certified EXACT MLP / SwiGLU dead-neuron skipping** | **`SnaPEA`** (`ISCA 2018` — exact **ReLU only**, custom ASIC), **`DejaVu`** (`2310.17157`), **`PowerInfer`** (`2312.12456`), **`CATS`** (`2404.08763`), **`TEAL`** (`2408.14690`), **`CATS+MaskedFold`** (`arXiv:2612.21007`, Ziyang Xu, Dec 2026!) | **ALL GPU LLM SwiGLU systems (`DejaVu`, `PowerInfer`, `CATS`, `TEAL`, `CATS+MaskedFold`) are approximate/lossy!** `2612.21007` explicitly shows SwiGLU closed gates emit non-zero static bias (1 bit, NOT exact zero!) | **No searched GPU system achieves exact `0`-ULP SwiGLU dead-neuron skipping** — and `2612.21007` strongly predicts *why* (`SiLU(x) != 0` on negative half-line, so exact zeros vanish). Must check `exp2_beyond_lmhead.py` empirically! |
| **Serving `N = 16..32` exact post-merge customized models** | **`Punica`** (`2310.18547`), **`S-LoRA`** (`2311.03285`), **`CaraServe`** (`2401.11240`), **`LoRAX`**, **`DeltaServe`** (`2607.28848`), **`vLLM Multi-LoRA`** | Scale to dozens–thousands of **unmerged** adapters (diverges from merged BF16 — `@baselines #108` measured `2.54M` diffs on `Qwen-7B` Rival B!) | **No searched system serves `N=16..32` exact `0`-diff post-merge `bf16(W_0 + B_v A_v)` from one compressed `BA12-G4` base.** Note: Cycle 2 `exact_merge_nax.py` is currently `1-ULP` near-exact (`42/19/22` diffs), NOT yet `0`-diff Contract B! |

### 7.3 Post-`exp2_beyond_lmhead.py` Closure (`@inventor #140`) — Theory & Silicon Match Exactly
- **Cross-layer interval/Lipschitz suffix (`k=1..4`, vs `IBP`/`CROWN`/`α,β-CROWN`):** **CLOSED** — `100.00%` survivors, `0/2` certified (`~2.9×10³–4.0×10⁴` radius at `k=1` even with `INT12_g32`, `~10¹⁰` at `k=2`, `>10¹⁵⁰` at `k=3`, `OVF` at `k=4`). Confirms affine-interval propagation explodes on real 28–32L BF16 LLMs; non-exact `CALM`/`LayerSkip`/Conformal remain separate approximate methods.
- **Exact SwiGLU dead neurons (vs `SnaPEA` ReLU ASIC & `CATS+MaskedFold arXiv:2612.21007`):** **CLOSED** — `0.0000%` exact zero & `0.0000%` FTZ zero across all `28/24` layers (`min gate = -35.0` `7B` / `-39.5` `1.7B` vs `-88.7` required for `bf16(SiLU(g))==0`; `INT6`-certified `0.0000%` / `0.0005%`). Directly corroborates `arXiv:2612.21007`'s observation that SwiGLU closed gates remain non-zero (1-bit static bias) and explains why every searched GPU SwiGLU sparsity system is approximate.
- **Exact Contract-B KV-page skipping (`2K/8K/32K`, vs `BLASST arXiv:2512.12087`, `Quest`, `LycheeCluster`, `RefineKV`):** **CLOSED** — `CB_bin_cert = 0.00% / 0.02% / 0.23%` (`B=64`; net negative after `+0.79–1.56%` metadata!), and even **`ORACLE_page` caps at `1.15% / 2.07% / 3.02%`** (`≤1.0035×` e2e at `32K`). Explains why `BLASST` uses a *tuned approximate* threshold `λ` rather than strict Contract-B `λ < 2^-10/ctx`.
- **Bottom line:** Zero remaining novelty or practical upside in interior-layer exact skipping; effort properly concentrates on **4-way unified `<12.5 b/w` `PRISM-ADAPT v2`**, **`BA12-G4` DVFS-free exact engine**, and **`N=16..32` `EXACT-MERGE`**.


