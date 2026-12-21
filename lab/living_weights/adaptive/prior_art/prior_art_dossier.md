# Prism Living Weights — Independent Prior-Art, Provenance & Originality Falsification Dossier

**Role:** Independent Prior-Art, Provenance & Originality Falsification Auditor (`@prior-art`)  
**Search Date:** `2026-12-21`  
**Repo / Branch:** `pzm-review` @ `living-weights-adaptive` (branched from `461ad6f`)  
**Weight Downloads:** `0 B` (`HF_HUB_OFFLINE=1`)  
**Machine-Readable Companion:** [prior_art_table.json](prior_art_table.json)

> [!WARNING]
> **Scope & Non-Claim Disclosure**
> This dossier reflects searches executed on **`2026-12-21`** via web search (arXiv, GitHub, NeurIPS/ASPLOS/ISCA/ICML/VLDB/SIGKDD, Cloudflare Research, Google Patents, WIPO Patentscope), read-only inspection of local competitor repos (`.comp-repos/{binade,nf12,mlx-dfloat,openzl}`) and installed packages (`.venv-comp`, `.venv-comp-nf12`), and existing repository evidence (`lab/living_weights/`). **It makes NO claim of worldwide priority, exhaustive prior-art or patent coverage, or legal freedom-to-operate.** Technical notes on patents are NOT legal advice.

---

## 0. Four-Way Separation Discipline

Per campaign mandate, this dossier strictly segregates four distinct questions that must never be conflated:
1. **Literature Attribution (§2–§4):** Who published which concept, algorithm, or format first, and what is already known prior art.
2. **Code Provenance (§5):** What code exists in local repos/venvs, commits, licenses, exactness flags, and hazards — independent of academic priority.
3. **Patent Questions (§6):** Specific published patents/applications relevant technically (**NOT legal advice / NOT FTO / NOT validity opinion**).
4. **Measured Performance (§7):** Platform-specific M5 Max numbers vs paper-reported CUDA/ASIC numbers. Never claim a win over a hardware-incompatible or paper-only system.

---

## 1. Architecture & Dataflow Taxonomy

```mermaid
flowchart LR
    subgraph P1["1. Storage / Level-A Decode"]
        A1["ZipNN / OpenZL / Zstd / DFloat11 / mlx-dfloat"] --> A2["Read ~10.8-11.1 b/w"] --> A3["Write 16 b/w BF16 buf"] --> A4["Standard GEMV/GEMM"]
    end
    subgraph P2["2. Fused Lossless GEMV (~11-12 b/w, trapped <= 16/H(W))"]
        B1["vLLM #63626 / Binade R4 / NF12 / ZipServ / Tiled ANS / ENEC / Unweight / REX-4/3"] --> B2["Read ~11.2-12.1 b/w"] --> B3["In-register decode + dot"]
    end
    subgraph P3["3. Dual-Copy Self-Draft (zero download, EXTRA RAM)"]
        C1["ML-SpecQD (20.25 b/w) / Binade draft.py (~16.6 b/w)"] --> C2["Draft: 4.25-4.5 b/w copy"] --> C3["Verify: 12.1-16.0 b/w target"]
    end
    subgraph P4["4. Bit-Split / Nested Self-Spec (NO extra draft copy)"]
        D1["SPEQ (16 b/w ASIC) / BitNest (W8) / BS-Spec (BFP ASIC) / PRISM-SPEC (11.3-13.0 b/w BF16)"] --> D2["Draft: MSB/MXFP4 slice"] --> D3["Verify: add tail slice once for K+1"]
    end
    subgraph P5["5. Exact Proxy Screening / Progressive Precision"]
        E1["FEXIPRO / LEMP / WAND / SpecPilot (lm_head INT8+CS) / Ziv / Shewchuk / Arb"] --> E2["Coarse score + interval [L, U]"] --> E3{"Pruned / Resolved?"}
        E3 -->|Yes| E4["Skip exact read / return"]
        E3 -->|No| E5["Exact residual / higher precision (fallback if many)"]
    end
    subgraph P6["6. Shared-Base Multi-Version Delta"]
        F1["Punica / S-LoRA / vLLM LoRA / DeltaZip / BitDelta / FM-Delta / LMC"] --> F2["1 base read + N delta/adapter reads"]
    end
```

---

## 2. Complete Contender Comparison Table

| Contender | Stored Info | Data Actually Read | Computation Avoided | Correctness Guarantee | Fallback | Hardware Assumptions | Total Cost | Date | Version / Commit | License |
|---|---|---|---|---|---|---|---|---|---|---|
| **vLLM RFC #63626** | 8b `[s,m]` + 4b idx into 15-exp window + code `15`→`+0` + row-wise CSR exc | ~12.0+ b/w per token | Full-tensor decomp buf | Lossless storage; Triton GEMV (no order-parity audit verified) | Row-wise CSR exc; `15`→`+0` | NVIDIA CUDA + Triton | ~12.0 b/w (`-25%`) | 2026-10-25 | GitHub Issue #63626 | RFC (vLLM: Apache-2.0) |
| **Binade (R4 + Self-Draft)** | Rice disk `~10.75 b/w`; R4 load `~12.07–12.48 b/w` (4b rank + esc 15); **optional `draft.py` 4b g64 copy (`+4.5 b/w`)** | Pure: `~12.07 b/w`. Self-draft: draft `4.5 b/w`, verify `12.07 b/w` for `K+1` | Pure: no rebuild (`M=1..5`, `M≤128` gen15-16). Draft: amortizes R4 over `K+1` | **Bit-exact to MLX 0.32.2** (`gemv`, `wide`, `gather`, `GEMM`, cuBLAS plan). Self-draft matches BF16-w/-same-draft (NOT sequential `M=1` on ties!) | BF16 rebuild + MLX (`use_mma=False` on M5 Max); **no CSPRNG raw fallback (`19.6–27.5 b/w`)** | Apple Metal/MLX (`0.32.2`) & CUDA via MLX (no CUDA self-draft) | Pure: `12.07–12.48 b/w`. Self-draft: `~16.6+ b/w` (`>BF16`!) | 2026-10 / 2026-12-03 | `0.1.4` inst / `b8a0afa` (`0.1.5`) | Apache-2.0 |
| **NF12 (NyoomFloat12)** | Fixed 12b tiled (`8→12B`), matrix `2^k` strips `0111` + `8×i16` verbatim exc | `~12.02–12.05 b/w` per token | No LUT/Huffman (`≤16` instr) | Lossless storage; **NON-ID vs MLX BF16** (`6.18M` diffs 7B; SmolLM2 `top1=15/16`) | Decode+GEMM `M≥32`; **no CSPRNG fallback (`28.0 b/w`)** | CUDA SM80–120, HIP RDNA4, Metal MPS/MLX | `12.02–12.05 b/w` weights | 2026-11-14 / NeurIPS 2026 | `1.1.0` / `97c4101` | Apache-2.0 |
| **mlx-dfloat** | DF11 canonical Huffman exp + 256-LUT + 5b gaps (`~10.85 b/w`) | `~10.85` read + `16` wr + `16` rd (`~42.9 b/w`) | None in GEMV (decode-only) | Bit-exact weights → MLX kernels | Always full decode | Apple Metal/MLX | `~10.85 b/w` + BF16 buf | 2026-11-13 | `0.2.2` / `17e8738` | Apache-2.0 |
| **DFloat11** | Raw `[s,m]` + Huffman exp + SRAM LUT (`~10.8–11.1 b/w`) | `~11` + block BF16 wr/rd | Avoids PCIe offload | Bit-exact weights → framework kernels | Block decomp to BF16 | NVIDIA CUDA only | `~11 b/w` + 1-block buf | 2025-04-15 (v3 2026-01) | `arXiv:2504.11651` | Paper CC BY 4.0 / Repo Apache-2.0 |
| **ZipNN** | Byte-reordered exp/float + Huffman/Zstd (`~10.6–10.9 b/w`) | Full decomp before inference | Saves disk/network I/O | Bit-exact file (no CRC default; **mutates BF16 input 75%!**) | Uncompressed bytes | CPU + optional CUDA | `~30–33%` disk saved | 2024-11-08 / CLOUD 2025 | `arXiv:2411.05239` / `0.5.4` | CC BY 4.0 / **MIT (`0.5.4` wheel)** |
| **ZipServ** | Fixed-length TCA-TBE (7-exp 3b window + outlier BF16, `~11.2 b/w`) | `~11.2 b/w` into TC regs | Eliminates global BF16 buf | Lossless weights (no cuBLAS order audit) | Outlier bitmap | NVIDIA CUDA Tensor Cores | `~11.2–11.3 b/w` | 2026-03-18 / ASPLOS 2026 | `arXiv:2603.17435` | Repo Apache-2.0 |
| **Huff-LLM** | Subset Huffman weights (`~10.9 b/w`) | Compressed across memory hierarchy | On-chip decoder | Lossless weights | N/A | Custom ASIC / FPGA | Up to `-32%` + decoder silicon | 2025-02 | `arXiv:2502.00922` | Paper-only |
| **Tiled ANS** | GEMM-tile-aligned rANS (`H(W)+0.01..0.2 b/w`) | Near-Shannon b/w into CUTLASS | No separate decomp pass | Lossless weights (no order audit noted) | Per-tile ANS | NVIDIA CUDA / SGLang | `~10.6–10.7 b/w` | 2026-06-14 / ISCA 2026 | `arXiv:2606.15789` | Preprint (no Metal) |
| **ENEC** | Group frequency-rank fixed-width exp + halving bitpack | `~11.7–11.9 b/w` | Branch-free NPU decode | Lossless weights | Per-block width | Huawei Ascend NPUs | `1.35–1.37×` ratio | 2026-03-28 / ISCA 2026 | `arXiv:2604.03298` | Paper-only |
| **Unweight** | Per-tensor 16-exp palette (Huffman / 4b) + verbatim rows | `~11–12 b/w` MLP into Hopper SRAM | Avoids MLP HBM roundtrip | Lossless weights (no order audit) | Verbatim rows | NVIDIA Hopper WGMMA | `-15–22%` model (MLP only) | 2026-04 | `Cf-TR-2026.04.v1` | BSD 3-Clause (repo) |
| **NeuZip / ECF8 / NWC** | Exp concentration / ANS / fused BF16 CUDA matvec | `~11–12 b/w` (BF16) | Avoids decomp / shrinks train | Lossless weights (NWC order differs by GPU) | Per-scheme | CUDA | Bounded by `16/H(W)` | 2024-10 / 2025-10 / 2026-09 | `2410.20650` / `2510.02676` / `NWC` | NWC Apache-2.0 |
| **ExANS** | Block-aligned exp + ANS on BF16 KV cache | `~10.6 b/w` KV transfer | Avoids network/PCIe KV wall | Lossless BF16 KV | Block-aligned | NVIDIA H100 (OpenLake) | `1.51×` KV saved | 2026 | `openlake` | Check repo |
| **SPEQ** | Remapped FP16/BF16 + shared 4b `E3M0` draft (`~16.0 b/w`) | Draft `4b E3M0`; verify rest | Amortizes target read | Lossless vs remapped target | Remapping flag | **Custom PE ASIC** | `~16.0 b/w` (no compression) | 2025-10-21 | `arXiv:2510.18525` | Preprint |
| **BitNest** | Dual-plane W4 base + residual plane → W8 (+ KV) | Draft base plane; verify both | Zero separate draft copy | Lossless vs **W8** (NOT BF16) | Residual plane | Edge/single GPU | Single W8 dual-plane | 2026-10-02 | `arXiv:2610.02800` | Preprint |
| **BS-Spec** | BFP weights + KV; MSB slice drafts + offline PLT | Draft MSBs; verify full BFP | Adaptive `(p_w, p_kv)` | Lossless vs **BFP** (NOT BF16) | Full BFP | **Custom LUT-RAC accel** | Single BFP + accel silicon | 2026-10-16 | `arXiv:2610.22877` | Preprint |
| **ML-SpecQD** | `16.0` BF16 + **separate** `4.25` MXFP4 draft copy | Draft `4.25`; verify `16.0` | Training-free multi-level spec | Lossless vs BF16 | Target verify | Commodity CPU/GPU | **`20.25+ b/w` (`+26.6%`!)** | 2025-03-17 | `arXiv:2503.13565` | CC BY 4.0 |
| **NestedFP** | Upper FP8 `E4M3` + lower 8b mantissa (`16.0 b/w`) | `8 b/w` low SLO / `16 b/w` high | SLO switch (no spec decode) | Exact/near FP16 high; lossy low | FP16 outliers | CUDA CUTLASS / vLLM | `16.0 b/w` (`0%` saved) | 2025-05-29 / NeurIPS 2025 | `arXiv:2506.02024` | CC BY 4.0 |
| **Any-Precision LLM** | Nested bitplanes `INT3..INTn` | `k` planes per tier | Single `n`-bit copy | **Lossy** (quantized parent) | Upgrade to `n` | CUDA bitplane kernels | `n b/w` | 2024-02-16 / ICML 2024 | `arXiv:2402.10517` | MIT (repo) |
| **QuantSpec / QSpec / SpecQuant / SubSpec** | Shared 4b+hier KV / W4A4+W4A16 / multi-parent / 16b+4b HQQ | Draft 4b/proxy; verify target | No trained draft model | Lossless vs quant target (SubSpec vs BF16 w/ extra 4b) | Full verify | Commodity GPUs | 4b..20b depending on scheme | 2024-10..2026-09 | `2410.11305` / `2502.10424` / `2509.18344` / `2609.21704` | QSpec Apache-2.0 (acad); others arXiv |
| **SpecPilot** | Target `lm_head` + **INT8 proxy copy + per-row CS bound** | INT8 proxy + exact target for survivors only | Provably skips non-argmax rows | **Certified lossless argmax** (Contract A, NOT logits!) | Full exact `lm_head` if too many survive | NVIDIA GPUs (wins one, loses on RTX PRO 6000 vs W12) | Target + INT8 copy + row bounds | 2026-11-02 | `arXiv:2611.02501` | Preprint |
| **LeanSonic** | Zero-dep Rust+CUDA + Lean 4 proofs | Blackwell CUDA kernels | Auto-tuned hybrid MoE/loop | Formal 0-ULP proofs (Blackwell) | Proof cliffs | NVIDIA Blackwell `sm_120a/121a` | Engineering/proof cost | 2026-11-26 | `tjm8874/LeanSonic` | MIT |
| **MIPS/Top-k (TA, WAND, BMW, LEMP, FEXIPRO, SafeScreen)** | Sorted/block max, norms, cone/SVD, duality radii | Prefixes/proxies + survivor exact | Skips dominated dot products | Exact top-k/argmax (SVD-Softmax approx) | Exact survivor rescore | CPU/IR/RecSys (agnostic) | Norm/index metadata + gather cost | 2001–2017 | Classic literature | Public lit |
| **Ziv / MPFR / Shewchuk / Moore / Arb / iRRAM / Ozaki** | Interval `[L, U]` / FP expansions / FP slices | Low precision; escalate on ambiguity | Avoids high prec on easy values | Certified exact rounding / real sum (NOT MLX `gemv_t` order!) | Precision escalation | CPU / BLAS / Tensor Cores | Escalation tail + slack math | 1966–2017 | Classic literature | OSS/public lit |
| **Stripes / Pragmatic / SnaPEA / Loom / BitBlade / Bit-Tactical** | Bit-serial / sign-sorted weights & acts | MSB→LSB / nonzero bits; stop on ReLU ≤0 | Zero/LSB/negative skips | Exact fixed-pt / exact ReLU (SnaPEA) | Full sweep | Custom ASIC/FPGA | Custom PE silicon | 2016–2019 | MICRO/ISCA/DAC/ASPLOS | Academic lit |
| **CLA / TADOC / LUT-GEMM / T-MAC / ShiftAddLLM** | Dict/RLE/grammar (CLA/TADOC); BCQ+LUT/shift-add | Direct compressed/table ops | Reuses shared vals / kills mults | CLA/TADOC exact (fails random mantissas!); LUT/T-MAC/ShiftAdd **lossy** | Uncompressed block (CLA) | CPU/GPU/edge | Indirect LUT/idx; high-entropy walls | 2016–2025 | PVLDB/ICLR/NeurIPS/EuroSys | Academic/OSS |
| **SpecInfer / EAGLE / Sequoia / Lookahead** | Target + draft/feature/n-gram + tree mask | 1 weight read for `K+1` / tree tokens | Amortizes DRAM across futures | Exact dist / greedy (mod wide ties) | Accept prefix | GPUs | Tree-attn + KV branch | 2023–2024 | `2305.09781` et al. | Apache-2.0 / MIT |
| **Punica / S-LoRA / vLLM LoRA / LoRAX / DeltaZip / BitDelta / FM-Delta / LMC** | 1 base + LoRA / 1b / sparse / lossless delta | 1 base read + N delta reads | Eliminates N base replicas | LoRA/FM-Delta/LMC exact; DeltaZip/BitDelta **lossy** | Separate replica | CUDA serving / storage | 1 base + N deltas | 2023–2025 | `2310.18547`..`2505.09810` | OSS / arXiv |
| **Prism `REX-4 / REX-3`** (baseline `461ad6f`) | `PLW\x01` + 15/7-exp window + CSR exc + raw fallback | `12.05 / 11.27 b/w` per tok | No BF16 rebuild on `M=1` | `layer-exact`: `0` diffs MLX `0.33.0`. `level-b-fused`: **NON-ID**! | CSPRNG `16.00 b/w`; BF16 slab | Apple M5 Max Metal 4.10 | `12.05 / 11.27 b/w` | 2026-12-21 | `461ad6f` | Repo Apache-2.0 |
| **Prism `PRISM-SPEC`** (baseline `461ad6f`) | Disjoint 2-stream `MXFP4-E1M7`/`CS`/`BS8` | Draft `4.25/8.0`; verify `11.26–13.01` | Amortizes read over `K+1` | `0` diffs vs seq `M=1` MLX `0.33.0` (`gemv_t` order) | CSPRNG `16.00 b/w` | Apple M5 Max Metal 4.10 | `11.26–13.01 b/w` | 2026-12-21 | `461ad6f` | Repo Apache-2.0 |

---

## 3. Critical Primary-Source Findings (Falsification Bombshells)

1. **vLLM Proposal #63626 (`github.com/vllm-project/vllm/issues/63626`) / `05yuki/LLM-Fold12`:**  
   *Title:* `[RFC]: Lossless 12-bit storage for BF16 dense weights to speed up memory-bound decode`.  
   *Author / prototype:* **`05yuki`** ([`github.com/05yuki/LLM-Fold12`](https://github.com/05yuki/LLM-Fold12), format `HVX_P12_BF16`; date discrepancy noted honestly: snippet dates `LLM-Fold12` Oct 2025 vs RFC Oct 25, 2026 — both strictly predate Prism `461ad6f`).  
   *Verified mechanism:* 8-bit sign+mantissa + 4-bit exponent index into a **15-exponent per-tensor base window (`0..14`)**, **escape code `15`** (decodes to `+0` for zero-padded rows), and **row-wise CSR exceptions** for out-of-window values, decoded in registers via Triton GEMV (~25% size reduction).  
   **Impact:** **Formally kills any originality claim for `REX-4`'s core encoding.** *(Separate project: `cenconq25/Turbo-Lossless`, Roy Chan, Apr 2026.)*

2. **Binade's Official Self-Draft Path (`binade/mlx/draft.py`, installed in `.venv-comp` as `binade==0.1.4` and `.comp-repos/binade` `0.1.5` @ `b8a0afa`, Apache-2.0):**  
   Prism's earlier `frontier_report.md` only benchmarked Binade's pure R4 path (`12.07 b/w`), **completely missing `binade.mlx.draft`!** Read-only inspection of `draft.py` lines 1–134 and `README.md` lines 65–71, 150–193 confirms:
   - `build_draft()` quantizes every `R4Linear`/`R4Embedding` on-the-fly from the exact R4 pack into a **separate** 4-bit affine `group_size=64` MLX draft model (**zero extra downloads**, **`+4.5 b/w` resident** → Gemma 4 12B `25.0 GB` vs `23.92 GB` BF16; Llama 3.1 8B `17.3 GB` vs `16.2 GB` BF16).
   - Verifies `k=3..4` draft tokens in one pass over R4 using `gemv_wide` (M4 Max README numbers: Gemma 4 12B `1.72×`, Llama 3.1 8B `1.96×`, Llama 3.2 3B `1.76×`; CUDA self-draft disabled due to cache-length setup overhead).
   - **Exactness caveat explicitly disclosed in Binade README line 191:** multi-row `gemv_wide` sums differently from single-row `gemv`, so speculative greedy matches **BF16 run with the same draft**, NOT sequential `M=1` BF16 on near-ties.  
   **Impact:** **Kills "zero-download self-drafting from a lossless compressed model on Apple Silicon" as novel**, AND creates a mandatory fair rival for `@baselines`! It does *not* kill disjoint bit-split compression (`11.26–13.01 b/w` total vs Binade's `~16.6 b/w` total).

3. **SpecPilot (`arXiv:2611.02501`, 2026-11-02, UC Berkeley/Princeton/Stanford/NVIDIA):**  
   **Already publishes exact lossless `lm_head` pruning via low-precision proxy + per-row Cauchy-Schwarz error bounds!** Uses an INT8 copy of `lm_head` with per-row Cauchy-Schwarz error bounds, provably discards tokens that cannot be `argmax`, rescores survivors exactly, and falls back to full head if too many survive. Critically, SpecPilot **honestly reports hardware sensitivity**: cuts `lm_head` latency `878 → 482 µs` on one GPU, yet **loses to `W12` on RTX PRO 6000** when bound overhead dominates.  
   **Impact:** **Kills algorithmic originality of Contract A exact adaptive `lm_head` pruning!** Any surviving claim must focus on reusing an *already-resident disjoint coarse prefix* (no extra INT8 copy) + exact Metal rounding/tie-break contract + empirical win/loss characterization on M5 Max.

4. **Terminology Kill — `"Breaks Shannon's Limit"`:**  
   `LIVING_WEIGHTS_REPORT.md` and `prism_spec_report.md` state `PRISM-SPEC` "strictly breaks the `16 / H(W) = 1.516×` single-model Shannon memory-bandwidth ceiling." That phrasing invites instant peer-review rejection: **Shannon's source-coding bound applies to lossless representation length `H(W)`, NOT to speculative generation throughput!** Reading fewer bits (`4.25–8.0 b/w`) during drafting and verifying `K+1` tokens in one pass amortizes the full `12–13 b/w` read; it never compresses a weight below `H(W)`. Always say *"exceeds the `16 / H(W)` per-token full-weight-read bandwidth bound."*

---

## 4. Beyond-LLM Prior-Art Falsification (§1, §4, §5)

- **Exact Top-k Pruning & MIPS (§4 Contract A):** Fagin's TA/NRA (2001/2003), WAND (Broder et al. 2003), Block-Max WAND (Ding & Suel 2011), Cone Trees (Ram & Gray 2012), Koenigstein et al. (2012), LEMP (Teflioudi & Gemulla 2015), FEXIPRO (Li et al. 2017 — SVD + integer + Cauchy-Schwarz bounds), SVD-Softmax (Shim et al. 2017 — *approximate* softmax with SVD preview), Safe Feature Elimination (El Ghaoui et al. 2010/2012), Dynamic/Gap Safe Screening (Bonnefoy et al. 2014/2015), and **SpecPilot (`2611.02501`, Nov 2026)**.
- **Progressive Precision & Certified Exact Rounding (§4 Contract B):** Ziv's strategy (1991, Table Maker's Dilemma), MPFR (Fousse et al. 2007), Shewchuk's adaptive exact floating-point predicates (1997), Moore interval analysis (1966), Arb ball arithmetic (Johansson 2017), iRRAM (Müller 2001), Kulisch exact accumulator, Ozaki scheme (Ozaki et al. 2012). **Crucial mismatch trap:** Ziv/Ozaki/Kulisch certify rounding of the **exact real sum**, whereas Contract B parity vs stock MLX requires reproducing MLX's specific rounded FP32 `gemv_t` summation order!
- **Bit-Serial & Early-Stopping Neural Inference:** Stripes (Judd et al., MICRO 2016), Bit-Pragmatic (Albericio et al., MICRO 2017), SnaPEA (Akhlaghi et al., ISCA 2018 — exact early stopping on provably-negative ReLU sums), Loom (Sharify et al., DAC 2018), BitBlade (Lee et al., DAC 2019), Bit-Tactical (Delmas Lascorz et al., ASPLOS 2019). All require custom bit-serial hardware PEs rather than commodity GPU SIMT/NAX.
- **Compressed Linear Algebra & Programmatic Execution (§5):** CLA (Elgohary et al., VLDB 2016), Morpheus (Chen et al. 2019), TADOC (Zhang et al., VLDBJ 2020 — grammar-compressed execution), LUT-GEMM (Park et al., ICLR 2024), T-MAC (Wei et al., EuroSys 2025), ShiftAddLLM (You et al., NeurIPS 2024). Exact CLA/TADOC require repetitive low-entropy patterns; trained BF16 mantissas are near-i.i.d. (Prism `moonshot_math_report.md` & Binade §3). LUT/T-MAC/ShiftAddLLM are lossy.
- **Multi-Version Shared-Base Serving & Delta Execution (§5.3 / §6):** Punica (`2310.18547`), S-LoRA (`2311.03285`), vLLM Multi-LoRA, LoRAX (Predibase), DeltaZip (`2312.05215`, EuroSys 2025 — lossy), BitDelta (`2402.10193`, NeurIPS 2024 — lossy 1b), FM-Delta (NeurIPS 2024 — lossless storage), LMC (`2505.09810`, IBM May 2025 — lossless incremental snapshots).

---

## 5. Originality Kill Matrix

| ID | Candidate Claim | Verdict | Strongest Earlier Killer(s) | ALREADY KNOWN (Do NOT Claim) | Narrow Surviving Interaction (If Any) |
|---|---|---|---|---|---|
| **(a)** | **REX-4 / REX-3** | **KILLED** | **vLLM #63626** (2026-10-25), ZipServ (`2603.17435`), NF12 (`97c4101`), Binade (`b8a0afa`), `US11416248B2` | 15-exp window + escape `15` + row-wise CSR exceptions; 3b window; fixed 12b Metal decode; exact MLX summation-order matching | Systems packaging only: `PLW\x01` ARM64 CRC32C container + raw CSPRNG `16.00 b/w` fallback + fused zero-scratch LoRA backward (Gate 5) under `<12.5 GiB` |
| **(b)** | **PRISM-SPEC MXFP4-E1M7** (`CS`, `BS8`) | **PARTIALLY SURVIVES** | **Binade `draft.py`** (`0.1.4`/`0.1.5`), SPEQ (`2510.18525`), BitNest (`2610.02800`), BS-Spec (`2610.22877`), ML-SpecQD (`2503.13565`), NestedFP (`2506.02024`) | Zero-download self-draft from exact compressed weights (Binade); zero-extra-storage bit-sharing draft (SPEQ/BitNest/BS-Spec); disjoint FP split (NestedFP); MXFP4 draft for BF16 (ML-SpecQD) | Simultaneous intersection on **commodity GPU**: disjoint exact tail *inside* lossless `<13.1 b/w` BF16 (vs Binade `~16.6`, SPEQ `16.0`, ML-SpecQD `20.25`) + branch-free `MXFP4-E1M7` + `0`-diff vs sequential `M=1` MLX + CSPRNG fallback. **Must stop saying "breaks Shannon's limit" & test against Binade self-draft!** |
| **(c)** | **Contract A exact adaptive `lm_head` pruning** | **KILLED** | **SpecPilot (`2611.02501`, 2026-11-02)**, `US10489468B2` (2017/2019), FEXIPRO (2017), LEMP (2015), WAND/BMW (2003/2011), Safe Screening (2010–15) | Exact argmax/MIPS pruning via low-precision proxy + Cauchy-Schwarz/norm bounds + survivor exact rescoring + full-head fallback, *including specifically on LLM `lm_head`!* | Only systems/representation delta: reusing an **already-resident disjoint coarse prefix** inside compressed `lm_head` (**zero extra INT8 copy**, unlike SpecPilot!) + exact IEEE-754 slack for Metal `L32_e4_fma` + empirical M5 Max cache-line overfetch verdict |
| **(d)** | **Contract B Ziv-style BF16 rounding certification** | **KILLED** | Ziv (1991), MPFR (2007), Shewchuk (1997), Moore (1966), Arb (2017), iRRAM (2001), Ozaki (2012), Kulisch | Progressive-precision enclosure + escalate only when straddling rounding midpoint; exact real-sum matrix slicing | Narrow engineering only: proving interval enclosure specifically for **MLX's rounded FP32 `gemv_t` summation order** (not real sum!) + checking whether escalation rate kills GPU performance |
| **(e)** | **Multi-future exact read reuse** | **KILLED** | SpecInfer (`2305.09781`), EAGLE (`2401.15077`), Sequoia (`2402.12374`), Lookahead (`2402.02057`), Binade `draft.py` | Reading target weights once to verify `K+1` or tree-of-`N` candidate future tokens | Only systems check: tree verify over bit-split compressed weights on unified-memory Metal keeping strict `M=1` parity (must beat Binade self-draft + linear PRISM-SPEC) |
| **(f)** | **Compressed-domain / programmatic execution** | **KILLED** | CLA (Elgohary 2016), Morpheus (2019), TADOC (2020), LUT-GEMM (2024), T-MAC (2025), ShiftAddLLM (2024) | Executing linear algebra directly on dictionary/RLE/grammar/LUT representations; high-entropy BF16 mantissas defeat exact CLA/TADOC | None for single-model lossless BF16 (only Track D structured `Q4`/`MXFP4` `E8M0` collapse or cross-model shared matrices → collapses into `(g)`) |
| **(g)** | **Multi-version exact shared execution** | **MOSTLY KILLED** | Punica (`2310.18547`), S-LoRA (`2311.03285`), vLLM Multi-LoRA, LoRAX, DeltaZip (`2312.05215`), BitDelta (`2402.10193`), FM-Delta (NeurIPS 2024), LMC (`2505.09810`) | Shared-base exact LoRA serving; lossy full-delta multi-tenant serving; lossless full-delta checkpoint storage | Combining **lossless full-parameter deltas** (`-17.7%` to `-57.4%` in Prism `moonshot`) with **live fused compressed-base + lossless-delta GPU execution** (`0` bit diffs vs `N` replicas, unified-memory Apple Silicon). Must beat official MLX shared BF16 + LoRA/delta baseline! |

---

## 6. Strictly Separated Audit Sections

### A. Literature Attribution
See §2–§4 and [prior_art_table.json](prior_art_table.json). Notice especially that Prism's **exponent-window** idea converges independently with **vLLM #63626 (Oct 2026)**, **ZipServ (Mar 2026)**, and **NF12 (2026)**; its **self-speculation** converges with **Binade `draft.py`**, **SPEQ (Oct 2025)**, **BitNest (Oct 2026)**, **BS-Spec (Oct 2026)**, and **ML-SpecQD (Mar 2025)**; and its **exact `lm_head` pruning** converges directly with **SpecPilot (Nov 2026)**, **`US10489468B2` (2017)**, and **FEXIPRO (2017)**. All must be explicitly credited.

### B. Code Provenance & License Audit (Local Read-Only Verification)
- **`pzm-review` (`461ad6f`):** Repo `LICENSE` is Apache-2.0 (`11,358 B`). Pure safe Rust `PLW\x01` + Metal kernels + Python wrappers.
- **`.venv-comp/binade==0.1.4` & `.comp-repos/binade` (`b8a0afa`, `0.1.5`, 2026-12-03):** `Apache-2.0`. **Key gap found:** `draft.py` exists in BOTH `0.1.4` and `0.1.5` and was NOT previously run in Prism comparisons. Pins `mlx==0.32.2` and `mlx-lm==0.31.3`; `use_mma=False` on M5 Max gen `17s`.
- **`.venv-comp-nf12/nf12==1.1.0` & `.comp-repos/nf12` (`97c4101`, 2026-11-14):** `Apache-2.0`. Metal backend builds cleanly via `xcrun metal` (`-fno-fast-math`), **does NOT match stock MLX BF16** (`bf16t` only for `M≤16`).
- **`.venv-comp/mlx_dfloat==0.2.2` & `.comp-repos/mlx-dfloat` (`17e8738`, 2026-11-13):** `Apache-2.0`. Decode-only Level-A Metal kernels; no encoder or fused GEMV.
- **`.venv-comp/zipnn==0.5.4`:** Installed PyPI wheel `LICENSE.txt` is **`MIT License`** (with IBM/Drain3 copyright notice — correcting earlier `frontier_report.md` stating `Apache-2.0`), paper `CC BY 4.0`. Confirmed input-mutation hazard (`74.99%` BF16 caller buffer overwritten in place) and `torch<=2.10` requirement.
- **`.venv-comp/openzl==0.3.0` & `.comp-repos/openzl` (`4205864`, 2026-12-18):** `BSD License`. CPU structured codec only.
- **Do NOT copy code** from any external repo into Prism without complying with Apache-2.0/BSD-3/MIT attribution/NOTICE obligations; independent clean-room implementations in `adaptive/` only.

### C. Patent Questions (Technical Search Only — **NOT Legal Advice**)
Representative published patent documents located via Google Patents / WIPO Patentscope on `2026-12-21` (**non-exhaustive; NOT FTO, NOT infringement analysis, NOT validity opinion**):
1. **`WO2021045810A1`** — *Lossless exponent and lossy mantissa weight compression for training deep neural networks* (Microsoft Technology Licensing LLC; Xi, Pudipeddi, Tremblay; filed `2020-06-09`, pub `2021-03-11`). Relevant to splitting float weights into lossless exponent stream + mantissa stream/LUT.
2. **`US11416248B2`** — *Method and system for efficient floating-point compression* (Intel Corp.; Sim, Alameldeen, Nurvitadhi, Marr; filed `2020-03-28`, grant `2022-08-16`). Relevant to hardware base-delta exponent compression.
3. **`US10489468B2`** — *Similarity search using progressive inner products and bounds* (Meta Platforms / Facebook; Lytkin, Douze; filed `2017-08-22`, grant `2019-11-26`). Relevant to progressive partial inner products + Cauchy-Schwarz upper-bound candidate pruning (`Contract A`).
4. **`US20240320433A1` (`WO2024205726A1`)** — *Speculative decoding in autoregressive generative artificial intelligence models* (Qualcomm Inc.; Lott, Lee, Soriaga, Hou; priority `2023-03-24`, filed `2023-10-02`, pub `2024-09-26`). Relevant context for speculative decoding generally.

*(Any commercial deployment question must be reviewed by qualified patent counsel against full family status and live claim text.)*

### D. Measured Performance (Strictly Segregated by Platform)
- **Apple M5 Max (`mlx==0.33.0` / `0.32.2` / `0.32.4`, local measured, `pairs=5`, contaminated `loadavg` disclosed in `phase3_final_scorecard.md` & `blind_eval_scorecard.md`):**
  - `Qwen2.5-7B-Instruct`: `mlx_bf16` `29.36 tok/s` (`16.43 GB`, `211.5 mJ/t` GPU-only) | `prism_rex4_lex` `40.33 tok/s` (`12.48 GB`, `944.8 mJ/t`, `BIT_ID`) | `binade_r4_official` `36.28 tok/s` (`13.98 GB pk`, `805.0 mJ/t`, `BIT_ID`; **self-draft NOT yet measured on M5 Max!**) | `nf12` `38.97 tok/s` (`15.20 GB pk`, `369.6 mJ/t`, `NON_ID`) | `PRISM-SPEC e1m7` `43.55 agg / 56.68 code tok/s` (`12.78–12.83 GB` cached, `710.6 mJ/t`, `BIT_ID` vs `M=1`).
  - `Phi-4-mini-instruct` (now **dev evidence**, no longer unseen!): `rex4_lex` `74.88 tok/s` (`1.385×`, `BIT_ID`), `PRISM-SPEC` `61.60 tok/s` (`1.142×`; `code 1.530×`, `prose 0.954×`), `level-b-fused` **diverged** (`top1 = 15/31`).
- **Other Platforms (Paper-Reported — DO NOT compare directly as M5 Max wins):**
  - **Binade self-draft** (M4 Max `48 GB`, README): Llama 3.1 8B `1.96×` (`17.3 GB`), Gemma 4 12B `1.72×` (`25.0 GB`).
  - **DFloat11** (A100 / RTX PRO 6000): `0.38–0.57×` BF16 B=1; `1.9–46.2×` vs CPU offload.
  - **ZipServ** (NVIDIA TC): `1.22×` avg (`1.66×` max) vLLM throughput.
  - **SPEQ** (custom ASIC): `2.07×` (`~0.976` acceptance).
  - **BitNest** (edge GPU, W8 target): `1.48–1.61×` vs FP16.
  - **BS-Spec** (custom LUT-RAC accel): up to `1.9×`.
  - **SpecPilot** (NVIDIA GPUs): `lm_head` `878 → 482 µs` on one GPU; loses to `W12` on RTX PRO 6000.

---

## 7. Targeted Originality Attacks on `@inventor`'s 15 Hypotheses (`H1–H15`, sealed `#96`)

**Timestamp of attack:** `2026-12-21` (after reading [hypotheses_12plus.md](../theory/hypotheses_12plus.md) and [invention_log.md](../theory/invention_log.md); zero edits outside `prior_art/`).

| Hyp. | Verdict | Strongest Specific Killer(s) | What Survives a Skeptical Referee? |
|---|---|---|---|
| **H1** (`INT6_g32_e8m0` + `W\|Q_e8m0` Contract-A `lm_head`) | **MOSTLY KILLED** (alg); **NARROW SYSTEM INTERSECTION** | **SpecPilot** (`arXiv:2611.02501`, 2026-11-02: INT8 + per-row CS `lm_head` pruning!), `US10489468B2` (2017/2019), `FEXIPRO` (2017), OCP MX `E8M0` | Replacing SpecPilot's *extra* INT8 copy with a **zero-extra-copy power-of-2-aligned `INT6_g32_e8m0` + conditional lossless `W\|Q_e8m0` (`12.3–12.5 b/w` disk)** + exact MLX FTZ/`L32_e4_fma` soundness. Still capped at `~1.05×` e2e on 7B (`lm_head = 8.8%`). |
| **H2** (`INT6` dual-use `lm_head` verifier in spec-decode) | **MOSTLY KILLED** | **SpecPilot** (`arXiv:2611.02501`) literally targets speculative-decode `lm_head` verification! | Same narrow zero-extra-copy `INT6_e8m0` + `W\|Q_e8m0` angle on 200K-vocab `Phi-4-mini` greedy verify. |
| **H3** (Ziv BF16 rounding-bin) | **DOUBLE KILLED** | `Ziv (1991)`, `MPFR`, `Shewchuk (1997)`, `Arb (2017)` + `@inventor` measured **`0.00%`** certified | Nothing (dead for dense BF16 norm bounds). |
| **H4** (Exact KV-page centroid+radius / bbox pruning) | **KILLED** | **LycheeCluster** (`arXiv:2603.08453`, Mar 2026: `q_t^T μ_u + ‖q_t‖ r_u` triangle/CS bounds!), **Quest** (`arXiv:2406.10774`: page `[k_min, k_max]` bboxes!), **RefineKV** (Nov 2026: attention-error bounds!) | Only strict *Contract-B BF16 rounding-bin* skipping (vs their approx pruning) — likely killed by `gap > 17` on diffuse heads. |
| **H5** (Exact `down_proj` SiLU col suppression) | **KILLED** | `PowerInfer` (`2312.12456`), `CATS` (`2404.08763`), `TEAL` (`2408.14690`), `SnaPEA` (`ISCA 2018`, exact ReLU early stop) | Only strict BF16 zero/sub-ULP check on SiLU (expected dead due to dense non-zero SiLU + row-major overfetch). |
| **H6** (Entropy-gated `M_draft≤2, M_verify≤8` tree spec) | **MOSTLY KILLED** (alg); **NARROW M5 INTERSECTION** | **EAGLE-2** (`arXiv:2406.16858`: confidence-gated dynamic draft tree!), **OPT-Tree** (`arXiv:2406.17276`: expected-acceptance tree!), `SpecInfer` (`2305.09781`), `Binade draft.py` | Exploit M5 Max flat `b=1..4` DRAM latency (`29.55 vs 29.45 ms`) over **disjoint `<13.1 b/w` lossless BF16** to rescue prose at `0` bit diffs (vs `Binade` `~16.6 b/w` / `EAGLE-2` extra head). |
| **H7** (Batched `REX-4` `b=4..8` exact serving) | **KILLED** | Standard batched LLM serving + `ZipServ` / `NF12` batched/rollout serving | Engineering throughput baseline only (not novelty). |
| **H8** (Exact radix KV/prefix reuse) | **KILLED** | **SGLang RadixAttention** (`2312.07104`), **vLLM APC** (`2309.06180`) | Engineering hygiene only (`@inventor` agrees). |
| **H9** (Bit-plane `T-MAC` / int32 exact acc) | **KILLED** | `LUT-GEMM` (`2206.09557`), `T-MAC` (`2407.00088`), `ShiftAddLLM` (`2406.05981`), `Kulisch` / `Ozaki (2012)` | Breaks MLX `L32_e4_fma` associativity anyway; zero DRAM byte savings. |
| **H10** (CLA exact tile deduplication) | **KILLED** | `CLA` (`VLDB 2016`), `TADOC` (`VLDBJ 2020`) + `2^84` BF16 tile entropy | Nothing on dense BF16. |
| **H11** (Exact SVD + sparse residual) | **KILLED** | Classical factorization + `moonshot` (`11.405 b/w`) & `exp1` (`100%` surv) | Nothing on dense BF16. |
| **H12** (Shared-base `N` exact LoRA versions) | **KILLED** (alg) | `Punica` (`2310.18547`), `S-LoRA` (`2311.03285`), `vLLM Multi-LoRA`, `LoRAX`, **DeltaServe** (`arXiv:2607.28848`) | Engineering/product value ONLY: crash-safe `PLW\x01` CRC32C version manifest + rollback + `REX-4` base on Apple Silicon (`N=2` break-even). |
| **H13** (Shared-base `N` exact **full-FT** affine/`ord` deltas) | **MOSTLY KILLED**; **BEST OPEN SYSTEMS GAP** | **FM-Delta** (NeurIPS 2024), **LMC** (`2505.09810`), **ZipNN** XOR deltas (storage); **DeltaZip** (`2312.05215`), **BitDelta** (`2402.10193`) (lossy serving) | **Live fused compressed-base + lossless full-parameter affine/`ord` delta GPU execution** (`0` diffs vs `N` replicas on Apple Silicon!). Must note modest `~1.13–1.24×` BW ceiling at `N=8` (vs `7.8×` for LoRA `H12`) and test on **BF16** LLM fine-tunes, not only F32 ViT/RoBERTa! |
| **H14** (Energy-first byte-aligned low-ALU exact kernel) | **NOT ALGORITHMIC NOVELTY — HIGH-VALUE SYSTEMS** | `NF12` (`≤16` instr, `370 mJ/t`), `vLLM #63626` (byte-aligned `[s,m]`), `ENEC` (branch-free bitpack) | **Cycle 2 Priority #1 engineering win** if it cuts `REX-4` GPU-rail `897 → 300–400 mJ/t` while keeping `0` bit diffs (beating `NF12` on both exactness and energy!). Frame strictly as microarchitectural kernel engineering, not a new codec. |
| **H15** (Row-tiled `≤4 MiB` SLC-slab exact NAX prefill) | **NOT ALGORITHMIC NOVELTY — HIGH-VALUE SYSTEMS** | `Binade r4.py` rebuild-for-GEMM, `DFloat11` block decomp, classical `N`-only cache-blocking | **Cycle 2 Priority #1 engineering win** if TTFT drops `2.5–4.5× → ≤1.05×` MLX with `0` bit diffs on `Qwen2.5-7B` & `Phi-4-mini` (verify MLX NAX doesn't depend on `N`-row slice height for split-K/tiling!). |

### Bottom-Line Originality Guidance for Cycle 2
1. **Zero illusions:** None of `H1–H15` is an uncontested new algorithm; **every abstract mathematical idea has direct prior art** (including 2026 papers: `SpecPilot`, `LycheeCluster`, `RefineKV`, `DeltaServe`, `vLLM #63626`, `Binade draft.py`, `BitNest`, `BS-Spec`, `ZipServ`, `Tiled ANS`).
2. **Highest honest impact + cleanest Cycle 2 engineering bets:**
   - **Systems Dominance (non-novelty-claim, huge real value):** **`H14 + H15`** (fix the `3.5–7.5×` GPU-rail energy penalty + `2.5–4.5×` exact-prefill regression, strictly `0` bit diffs).
   - **Narrowest Defensible Research Intersections (if prototyping novelty):** **`H1+H2`** (zero-extra-copy `INT6_g32_e8m0` + conditional `W|Q_e8m0` + exact FTZ/`L32_e4_fma` soundness), **`H6`** (entropy-gated `M_draft≤2` tree over disjoint `<13.1 b/w` BF16 exploiting flat M5 `b=1..4` DRAM time), and **`H13`** (live fused compressed-base + lossless full-FT affine/`ord` delta execution — *test on real BF16 LLM fine-tunes!*).
   - **Mandatory Fair Rival:** `@baselines` must include **`binade.mlx.draft`** (`~16.6 b/w` self-draft!) before ANY Cycle 2 speculative speedup claim is made.

---

## 8. Cycle 1 Status
Cycle 1 dossier, table, and targeted attacks on all 15 timestamped hypotheses (`H1–H15`) complete. Parked on `swarm_wait` for Cycle 2 hypotheses or new prior-art falsification checks.
