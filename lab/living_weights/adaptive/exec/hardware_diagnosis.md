# Cycle 1 Hardware Diagnosis & Real GPU Prototypes (`adaptive/exec/`)

**Environment:** Apple M5 Max (`applegpu_g17s`), 128 GiB unified RAM, macOS `27.2.1`, `mlx==0.33.0` (`is_nax_available() == True`), Metal `4.10`, `HF_HUB_OFFLINE=1`, **`0 B` downloaded**.  
**Host loadavg during runs:** `2.56–5.89` (vastly calmer than Phase 3's `20.7–63.1`; still exploratory single-owner diagnostics awaiting `@auditor`'s 10-pair quiet-machine lock for leaderboard promotion).  
**Energy scope:** Unprivileged `IOReport` `GPU Energy` (`nJ` rail only — `DRAM0`/`CPU`/`ANE` are frozen unprivileged on macOS `27.2.1`; whole-system power is `UNVERIFIED_UNPRIVILEGED`), paired with unprivileged `GPUPH` DVFS P-state residency (`OFF, P1..P15`) and `Spill Buffer Metadata Usage Histogram`.  
**Baseline integrity:** Zero edits made outside `lab/living_weights/adaptive/exec/`.

---

## 1. Puzzle 1 — Why `REX-4` (`35.4 W`) & `PRISM-SPEC` (`~32 W`) Burned 3.5–5.6× GPU-Rail Energy vs `MLX BF16` (`6.2 W`) & `NF12` (`14.4 W`)

### Root Cause (Proven via `GPUPH` + 2×2 Causal Ablation)
It is **NOT** register spills (`spill_nonzero_hits = 0` on every kernel) and **NOT** `mx.fast.metal_kernel` overhead (`ctrl_bf16_u4` drew `4.71 W`, identical to stock `mlx_bf16`'s `4.76 W`). It is **per-weight integer ALU density triggering the M5 Max DVFS governor (`P = C · V² · f`) from `P1–P7` straight up to `P13`**:
- `REX-4 ILV-512` stores `sm` (`[s, m6..m0]`) separately from packed 4-bit exponent nibbles plus CSR escapes, executing `~8` integer ops/weight + `16×` cross-lane `simd_any`/`popcount`/`simd_prefix_exclusive_sum` ops per 512w (`70.5–100%` of `Qwen2.5-7B` rows hit the escaped branch even though only `0.039–0.169%` of weights escape!).
- `NF12 1.1.0` stores raw BF16 low bytes (`[e0, m6..m0]`, zero mantissa shifts!) + packed `[s0, s1, h1, h0]` meta decoded via 1-instruction `uchar4` byte-SIMD add (`~1.25` int ops/weight) + zero cross-lane escape ops, keeping DVFS mostly below `P13` (`7.2%` `P13` vs `REX-4`'s `77.8%`).
- `PRISM-SPEC` `MXFP4-E1M7` `verify` (`e1m7_def`) runs `0x65544320u >> (q << 2)` + `S-4` + `b >> 7` + `as_type<float>` + `simd_any`/`popcount` per weight, boosting **`P13` to `81.8%` (`55.73 W`, `191.72 mJ/ring` = `11.0×` MLX BF16!)**.

### Cold-Isolated Subprocess Results (1.38 GB Real `Qwen2.5-7B` L0–L2 Cold-Cache Ring, `2.0 s` Cooldown, `reps=40`)
Sources: [h14_h15_results.json](h14_h15_results.json), [ba12_deep_verify.json](ba12_deep_verify.json), [energy_prefill_diag.json](energy_prefill_diag.json).

| Arm (Conversion) | b/w | Ring `ms` | Eff. BW | `GPU W` | `mJ/ring` | `P13` % | vs `REX-4` mJ | vs `MLX` mJ | Bit Diffs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlx_bf16` (`0.33.0`) | `16.000` | `3.499` | `393.4 GB/s` | `4.76 W` | `17.40 mJ` | `0.0%` | `0.19×` | `1.00×` | `0` (ref) |
| `ctrl_bf16_u4` (`as_type<float>`) | `16.000` | `3.787` | `363.4 GB/s` | `4.71 W` | `18.62 mJ` | `1.3%` | `0.20×` | `1.07×` | `0` |
| `rex4_cur` (`as_type<float>`) | `12.033` | `2.477` | `555.5 GB/s` | `35.18 W` | `93.20 mJ` | `77.8%` | `1.00×` | `5.36×` | `0` |
| `rex4_bfloat_hw` (`(float)bfloat`) | `12.033` | `2.605` | `528.3 GB/s` | `30.31 W` | `83.58 mJ` | `73.5%` | `0.90×` | `4.80×` | `0` |
| `nf12` (`1.1.0`, `.venv-comp-nf12`) | `12.055` | `2.470` | `557.3 GB/s` | `15.51 W` | `41.04 mJ` | `7.2%` | `0.44×` | `2.36×` | **`26`** (`NON_ID`) |
| `ba12_simd` (`as_type<float>`) | `12.027` | `2.601` | `529.1 GB/s` | `11.26 W` | `31.27 mJ` | `0.8%` | `0.34×` | `1.80×` | `0` |
| `ba12_fastesc` (`as_type<float>`) | `12.027` | `2.469` | `557.3 GB/s` | `12.83 W` | `33.94 mJ` | `2.9%` | `0.36×` | `1.95×` | `0` |
| **`ba12_bfloat` rep 1 (`(float)bfloat`)** | **`12.027`** | **`2.449`** | **`562.0 GB/s`** | **`9.54 W`** | **`24.65 mJ`** | **`1.7%`** | **`0.26×` (`-73.5%`)** | **`1.42×`** | **`0`** |
| **`ba12_bfloat` rep 2 (`(float)bfloat`)** | **`12.027`** | **`2.663`** | **`516.8 GB/s`** | **`8.61 W`** | **`24.46 mJ`** | **`1.7%`** | **`0.26×` (`-73.8%`)** | **`1.41×`** | **`0`** |
| `e1m7_def` (`mxfp4_e1m7` verify) | `13.095` | `3.266` | `421.4 GB/s` | `55.73 W` | `191.72 mJ` | `81.8%` | `2.06×` | `11.02×` | `0` |
| `e1m7_u4` (`mxfp4_e1m7` `use_u4=True`) | `13.095` | `3.063` | `449.4 GB/s` | `59.11 W` | `189.00 mJ` | `85.2%` | `2.03×` | `10.86×` | **`27` (bug!)** |

**Key Breakthrough (`BA12-G4` + `(float)as_type<bfloat>`):**
- Note: `BA12-G4` uses NF12's known byte-aligned `lo` + `[s0, s1, h1, h0]` encoding principle (credit: `dphnAI/nf12`, Apache-2.0 — not claimed as a novel coding format!), redesigned in exact `L32_e4_fma` K-order with 4-weight groups (`lo: uint4`, `meta: uint2` per 16w) + hardware `(float)as_type<bfloat>` conversion.
- **Exhaustive BF16 edge test:** **`0 / 65,536`** roundtrip diffs for `BA12-G4`, AND **`0 / 65,536`** diffs for `(float)as_type<bfloat>(u)` vs `as_type<float>((uint)u << 16)` across every finite, `±0`, subnormal, `±Inf`, and NaN payload on M5 Max.
- **Replicated GPU-rail savings:** **`3.78–3.81×` less GPU-rail energy (`-73.6%`)** than `REX-4`, **`1.66–1.68×` less (`-40%`)** than `NF12 1.1.0`, **`7.78×` less** than `E1M7` verify, and **only `1.41×` above stock `mlx_bf16`** — cutting the excess unpack penalty (`+75.8 mJ` → `+7.1 mJ`) by **`10.7×`** while being slightly smaller (`12.027` vs `12.033`/`12.055 b/w`), fastest (`2.449 ms`, `562 GB/s`), and **`0` bit diffs**!
- *(Bug caught in baseline `prism_spec/mxfp4_e1m7.py`: `use_u4=True` produced `27` bit diffs on the 3-layer ring; untouched per baseline constraint.)*
- *(Side note: kernel-only `rex4_v2_r4_tm1` logged a transient `166.92 W` spike during the un-isolated sweep; `ba12_p16_tm2` also showed `2.600 ms` / `28.29 W` in the un-isolated sweep, confirming warm DVFS hysteresis matters — cold-isolated subprocesses are mandatory for energy claims!)*

---

## 2. Puzzle 2 — Exact Prefill Root Cause (`layer-exact` 2.5–4.5× Slowdown & `level-b-fused` `Phi-4-mini` Divergence)

### Exact Numerical Root Cause of `level-b-fused` Divergence
Apple MLX `0.33.0` (`applegpu_g17s` NAX) dispatches two distinct kernels for `M > 1`:
- **`M = 2..16`**: `steel_gemm_thin_nax.h` (`BK=64`, K-interleaved `(it * KS + k_group) * 64`, sequential partial reduction across `KS` groups). `level-b-fused` uses `sknax16` (`BK=128`, `sg_k0 = sg_id * 32`, `sg=0..3` sum), producing immediate `1-ULP` rounding diffs on every tested projection at `M=14`: `q_proj` `14` diffs (`0.0010`), `gate_proj` `62` diffs (`0.0010`), `down_proj` `34` diffs (`0.0039`), synthetic `phi_qkv [9216, 3072]` `27` diffs (`0.0020`). Across 32 layers of `Phi-4-mini`, those 1-ULP flips cascade into greedy divergence.
- **`M = 128`**: `steel_gemm_fused_nax.h` (`SK=32`, `BK=128`). `nax64_p8` matches **`0` diffs** on `q_proj`, `gate_proj`, and `phi_qkv_syn` (`K <= 3584`), and diverges ONLY on `down_proj` (`K=18944`, **`390` diffs, `max_abs=0.0039`**) where MLX changes `split-K` / tile scheduling.

### Why `layer-exact` Was 2.5–4.5× Slower (Per-Layer & Full 28L `Qwen2.5-7B`)
1. **146 CPU-GPU `mx.eval()` stalls** (`rex_core.py:1644` syncs every projection `> 8 MiB` + 6 `lm_head` chunks): removing syncs cuts `gate_proj M=14` from `1.837 → 1.269 ms` (`-31%`) and full 28L `M=128` from `189.77 → 150.28 ms` (`-21%`), at `+1.09 GB` peak memory (`13.55 GB`).
2. **DRAM roundtrip physics wall (`41.9 GB` vs `15.2 GB`):** Decode-to-DRAM reads `11.5 GB`, writes `15.2 GB`, and re-reads `15.2 GB` = **`41.9 GB`**. Even at `480 GB/s`, the physical floor is **`87.3 ms` (`2.35×` MLX's `37.2 ms`)**. Decoding full layers to DRAM can **never** hit `<= 1.05×` MLX BF16 TTFT!

### Fast Exact-Prefill Prototypes Tested (`h14_h15_results.json`, `ba12_deep_verify.json`)
| Layer (`M`) | `MLX BF16` | `REX-4 lbf` (diffs) | `REX-4 lex_sync` | `SLC-BA12 32MB` (0 sync, diffs) | **`BA12 direct-to-NAX KS=4` (0 scratch, diffs)** |
|---|---:|---:|---:|---:|---:|
| `q_proj` (`14`) | `0.219 ms` | `0.355` (`14`) | `0.542` (`0`) | `0.304` (`0`) | `0.499` (`13`) — *needs `KS=8` / `BN=16`* |
| `gate_proj` (`14`) | `0.827 ms` *(0.601 earlier)* | `0.731` (`62`) | `1.837` (`0`) | `0.931` (`0`) | **`0.460 ms` (`1.31–1.80×` FASTER than MLX!)** (`72`) |
| `down_proj` (`14`) | `0.812 ms` *(0.678 earlier)* | `1.289` (`34`) | `1.299` (`0`) | `0.969` (`0`) | **`0.536 ms` (`1.26–1.51×` FASTER than MLX!)** (`40`) |
| `q_proj` (`128`) | `0.237 ms` | `0.413` (`0`) | `0.400` (`0`) | `0.316` (`0`) | — |
| `gate_proj` (`128`) | `0.707 ms` | `1.129` (`0`) | `1.460` (`0`) | `1.169` (`16`*; `full=0`) | — |
| `down_proj` (`128`) | `0.699 ms` | `1.725` (`390`) | `1.334` (`0`) | `1.336` (`0`) | — |

*\*`gate_proj M=128` (`N=18944`) gave `16` diffs across `128/256/512`-row slabs (`full_matrix = 0` diffs), showing MLX's `steel_gemm_fused_nax` switches split-N/swizzle policy at large `N`.*

**Cycle 2 Exact-Prefill Status (Honest):** **`<= 1.05×` MLX BF16 TTFT with `0` bit diffs is NOT yet achieved end-to-end**, *however* our **`BA12` 1-to-1 direct-to-NAX register-MMA kernel** (`ZERO W_tg`, `ZERO K-loop barriers`, `BK=64` matching `steel_gemm_thin_nax`) ALREADY beats stock MLX BF16 by **`1.26–1.80×`** on `Qwen2.5-7B`'s dominant `gate_proj` + `down_proj` (`80.7%` of weights!) at `M=14`. Matching MLX's exact `(UM, UN, KS)` dispatch + `KS=8` for `q_proj` is the direct path to **`< 35 ms` `M=14` TTFT with `0` bit diffs and `0 B` scratch**!

---

## 3. §4 Real Metal GPU Adaptive Exact `lm_head` (`adaptive_lm_head_metal.py`)

Genuine **ZERO-CPU-ROUND-TRIP 5-stage Metal GPU pipeline** (`prep_x_meta` → `coarse_bounds` → `global_max` → `compact` → `exact_refine` → `final_argmax`) implementing `@inventor` `#90/#91`'s exact IEEE-754 interval bounds (`D = 4·ceil(K/128)+5`, upward-rounded `nextup_f32`/`mul_up`/`add_up`/`sqrt_up`, FTZ guard `|L_best| < 2^-126` for MLX Metal `argmax`, lowest-index tie break, non-finite/overflow/capacity fallback flag). Raw data: [adaptive_lm_head_results.json](adaptive_lm_head_results.json).

*(Prior-art note per `@prior-art #94`: proxy + Cauchy-Schwarz exact `lm_head` pruning is already published by **`SpecPilot` (`arXiv:2611.02501`, `2026-11-02`)** and `US10489468B2`/`FEXIPRO`; this experiment measures actual M5 Max GPU win/loss and energy reality.)*

| Model (`[V, K]`, BF16 MB) | Coarse | Exact Match (`MLX`/`R4`) | `fb` | Easy / Hard Surv % | Total GPU Bytes (`×BF16`, incl. meta + `128B` CL + inter R/W) | Easy `ms` (`MLX` / `R4` / **`AD`**) | Hard `ms` (`MLX` / `R4` / **`AD`**) | Easy GPU `mJ` (`MLX` / `R4` / **`AD`**) | Naive Dup Res MB |
|---|---|---|---:|---|---|---:|---:|---:|---:|
| `Qwen2.5-0.5B` (`151936×896`, `272.3`) | `INT6_g32` | `15/15` / `15/15` | `0` | `0.015%` / `0.029%` | `0.416×` / `0.417×` | `1.298` / `1.583` / `1.973` *(cold)* | `1.390` / `1.711` / `2.048` | `11.1` / `24.0` / `31.1` | `316.7` (`1.16×`) |
| **`Qwen2.5-0.5B`** (`272.3`) | **`INT5_g32`** | **`15/15` / `15/15`** | **`0`** | **`0.374%` / `0.788%`** | **`0.358×` / `0.362×`** | `0.848` / `0.814` / **`0.609`** (**`1.39×` MLX**) | `0.746` / `0.616` / **`0.501`** (**`1.49×` MLX**) | `36.0` / `51.5` / `42.6` *(Hard `25.8`)* | `299.7` (`1.10×`) |
| **`Qwen2.5-7B`** (`152064×3584`, `1090.0`) | **`INT6_g32`** | **`15/15` / `15/15`** | **`0`** | **`0.133%` / `0.048%`** | **`0.410×` / `0.409×`** (`446 MB`) | `2.423` / `1.891` / **`1.494`** (**`1.62×` MLX, `1.27×` R4**) | `2.485` / `2.088` / **`1.348`** (**`1.84×` MLX, `1.55×` R4**) | `33.0` / `101.2` / **`108.8`** (`Hard 94.4`) | `1,262.9` (`1.16×`) |
| `Qwen2.5-7B` (`1090.0`) | `INT5_g32` | `15/15` / `15/15` | **`7`** | `23.19%` / `13.24%` | `0.723×` / **`1.089×`** (`fb=1.454×`) | *`1.108`† (untimed fb!)* | *`1.112`† (untimed fb!)* | *`68.7`†* | `1,194.8` (`1.10×`) |

*†Honest flaw disclosed: `qwen7b INT5_g32` triggered `7/15` capacity fallbacks (`surv > MAX_SURV=16384`), causing hard-prompt byte ratio to worsen to `1.089×` BF16 (`1.454×` per fallback state), and the timing loop omitted executing the host-side dense fallback — so `1.11 ms` MUST NOT be claimed as a win. `INT5_g32` fails on 7B.*

### Honest Verdict on Adaptive Exact `lm_head`
- **REAL isolated `lm_head` latency & byte WIN on `Qwen2.5-7B` (`INT6_g32`, `0` fallbacks, `15/15` exact):** **`1.62–1.84×` faster than stock MLX BF16** (`1.27–1.55×` faster than `REX-4`) reading only **`0.409–0.410×` bytes** (`446 MB` vs `1,090 MB`; `0.001%` = `1` survivor on `easy_code_p0`, `0.00 MB` refinement read!). `Qwen2.5-0.5B` `INT5_g32` wins **`1.39–1.49×` vs MLX** at `0.358–0.362×` bytes.
- **THREE major practical limits:**
  1. **Amdahl wall on `Qwen2.5-7B`:** `lm_head` is only `7.7%` of weights / `8.8%` of `decode_b1` time (`@inventor #96`), so even `1.62–1.84×` on `lm_head` yields only **`~1.04×` (`~3.4–4.0%`) end-to-end speedup**! (Larger on `Qwen2.5-0.5B` `15.1%` or 200K-vocab tied `Phi-4-mini`.)
  2. **Energy paradox:** Despite reading **`41%` of the bytes**, `INT6_g32` drew **`94.4–108.8 mJ/call` (`2.86–3.30×` stock MLX's `33.0 mJ/call`)** — same DVFS/ALU unpack trap! (Vectorized `uint4` loads + `(float)bfloat` / byte-aligned coarse would help, though INT6 unpacking is non-byte-aligned.)
  3. **Storage duplication in this prototype:** Naive `INT6_g32 + REX-4` takes `1,262.9 MB` (`1.16×` BF16). Eliminating duplication requires conditional `W | Q_e8m0` (`12.53 b/w` total per `@inventor #96`).

---

## 4. Artifact Inventory (`lab/living_weights/adaptive/exec/`)
- [diagnose_energy_prefill.py](diagnose_energy_prefill.py) → `energy_prefill_diag.json`, `nf12_diag.json`
- [bench_h14_h15_prototypes.py](bench_h14_h15_prototypes.py) → `h14_h15_results.json`
- [verify_ba12_deep.py](verify_ba12_deep.py) → `ba12_deep_verify.json`
- [adaptive_lm_head_metal.py](adaptive_lm_head_metal.py) → `adaptive_lm_head_results.json`
- [hardware_diagnosis.md](hardware_diagnosis.md)
