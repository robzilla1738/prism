# Apple Silicon Metal & MLX Kernel Report (M5 Max `applegpu_g17s`)

All measurements offline (`HF_HUB_OFFLINE=1`, 0 bytes downloaded), `mlx==0.33.0` (`is_nax_available() == True`), `128 GiB` unified memory (`max_recommended_working_set_size = 115.4 GB`). Timings taken during swarm execution are exploratory under contended host loadavg; final quiet-machine paired runs belong in `verifier/run_paired_bench.py`.

## 1. Hardware Ceiling & SLC Cliff (`step1_ceiling.json`)
- Streaming `uint4` 128-bit read+reduce: `32 MiB = 867.1 GB/s` (in SLC), drops at `64 MiB = 559.0 GB/s`, plateaus at `256–1024 MiB = 484.5–502.4 GB/s` (`step2_opt.py` 4× unroll: `512 MiB` real BF16 `428.3 GB/s`, CSPRNG `462.0 GB/s`).
- Single Qwen2.5-0.5B layers (`0.22–8.31 MiB`) fit inside M5 Max SLC, so cold-cache rings (`>= 512 MiB`) and full 24-layer runs (`682.5–988 MiB`) are required to measure true DRAM bandwidth.

## 2. §4 First Experiment — 512 MiB Cold-Cache Ring (`16 × [4096, 4096]` real Qwen BF16 tiles)
Sources: `step2_kernels.json`, `step2_opt.json`, `step2_v3.json`, `step2_cascade.json`, `step3_rex_rice.json`.

| Path / Codec | b/w | Mem Saved | Time (ms) | Eff. BW (orig / comp) | vs Stock MLX | Exact vs MLX |
|---|---:|---:|---:|---:|---:|---|
| Path 1: Stock MLX BF16 (`mx.matmul`) | `16.00` | `0.0%` | `1.192–1.398` | `384–450 GB/s` | `1.000×` | ref |
| Path 2: Custom BF16 Control (`CtrlU16 v2`) | `16.00` | `0.0%` | `1.384–1.435` | `374–388 GB/s` | `0.93–0.99×` | `0.00000 (0b)` |
| Path 3: Level-A (`pex3` decode+matmul) | `11.26` | `-29.6%` | `3.428` | `157 GB/s` | `0.400×` | `0.00000 (0b)` |
| **Path 4: `REX-4 ILV-512` (contig base+4b+CSR)** | **`12.02`** | **`-24.9%`** | **`1.058–1.096`** | **`490–508 / 368–381 GB/s`** | **`1.106–1.276×`** | **`0.00000 (0b)`** |
| Path 4: `REX-3 ILV-512-SP` (post-loop u16+u8) | `11.76` | `-26.5%` | `1.202` | `446 / 328 GB/s` | `0.991×` (at `1.192ms` MLX) | `0.00000 (0b)` |
| Path 4: `REX-3 BP32` (no-spill, 1B esc) | `11.26` | `-29.6%` | `1.536` | `350 / 246 GB/s` | `1.018×` (at `1.563ms` MLX) | `0.00000 (0b)` |
| Path 4: `REX-3 NO-ESC FLOOR` (diagnostic) | `11.00` | `-31.3%` | `1.194` | `450 / 309 GB/s` | `1.104×` (at `1.319ms` MLX) | n/a |
| Path 4: `PHUFF32` (32-lane canon. Huff, 12b LUT) | `10.91` | `-31.8%` | `1.669` | `322 / 219 GB/s` | `0.822×` | `0.00000 (0b)` |
| Path 4: `REX-RICE(k=1)` (zero-LUT `ctz(~qbuf)`) | `10.88` | `-32.0%` | `2.003` | `268 / 182 GB/s` | `0.614×` | `0.00000 (0b)` |
| Path 4: `EXP3-8` (255-entry triple LUT + 3B esc) | `11.38` | `-28.9%` | `2.179` | `246 / 175 GB/s` | `0.630×` | `0.00000 (0b)` |
| Path 4: `C2_4_8` (SIMD32 ballot `2→4→8`) | `11.19` | `-30.0%` | `2.292` | `234 / 164 GB/s` | `0.610×` | `0.00000 (0b)` |
| Path 4: `C2_3_8` (SIMD32 ballot `2→3→8`) | `11.05` | `-30.9%` | `2.502` | `215 / 148 GB/s` | `0.559×` | `0.00001 (4b)` |
| Path 4: `C2_2_3_8` (SIMD32 ballot `2→2→3→8`) | `10.79` | `-32.6%` | `3.019` | `178 / 120 GB/s` | `0.463×` | `0.00000 (0b)` |

Key findings:
- **Contiguous exponent ranges**: 456/456 (100%) real BF16 2D matrices across Qwen2.5-0.5B, SmolLM2-135M, and Granite-Embed-125M have contiguous top-7 exponents; 454/456 (99.6%) have contiguous top-15 (`0.026–0.029%` escape rate -> `0.008 b/w`).
- **CSPRNG `4096×4096` control**: triggers automatic `MODE_RAW` (`16.00 b/w`, no expansion).
- **Full Qwen2.5-0.5B all 169 2D mats (`987.9 -> 743.3 MB`, `12.04 b/w`)**: `REX-4 ILV-128` sub-warp 2 rows/SG (`r2_sg8`, `uint2` sm + `uint` codes) runs in `2.279 ms` vs MLX `2.516 ms` (`1.104×` faster).

## 3. Full End-to-End Integration (`rex_core.py`, `qwen_block.py`, `living_llm.py`, `pack_rex_cache.py`)
Pre-encoded caches loaded directly via `mx.load()` (zero NumPy intermediates, resolving `@verifier` #26 OS `phys_footprint` VETO). Rust `PLW\x01` emits byte-for-byte identical `REX-4` / `REX-3` execution streams (`0`-byte diff, `0`-bit Metal execution diff verified by `@format-rust` #29).

| Model / Mode | OS `phys_footprint` | `malloc_dirty` | `mx_active` | `mx_peak` | Prompt `M=14` bits diff | Decode `M=1` |
|---|---:|---:|---:|---:|---|---:|
| `qwen_mlx` | `1,019.4 MB` | `17.4 MB` | `988.1 MB` | `1,199.8 MB` | ref | `240.7 tok/s` (`long 238.4`) |
| `qwen_rex4` (`slab_nax <=4MiB`) | **`776.4 MB` (`-23.8%`)** | `17.3 MB` | `744.9 MB` | `864.9 MB` | **`0 / 2,127,104`** | `240.5 tok/s` (`long 255.3`) |
| `qwen_rex3` (`fused`) | **`742.5 MB` (`-27.2%`)** | `17.1 MB` | `711.2 MB` | `798.9 MB` | — | `239.9 tok/s` (`long 237.8`) |
| `smollm_mlx` | `299.4 MB` | `15.8 MB` | `270.0 MB` | `358.5 MB` | ref | `369.4 tok/s` (`long 379.7`) |
| `smollm_rex4` (`slab_nax <=4MiB`) | **`235.6 MB` (`-21.3%`)** | `17.3 MB` | `204.3 MB` | `247.8 MB` | **`0 / 688,128`** | `274.2 tok/s` (`long 307.9`) |

- **Exactness**: Weights 100% bit-exact (`0` bits diff) and `embed_tokens` lookup `0/12,544`. `slab_nax` (`<= 4 MiB` bounded slab retired per slab via `mx.eval`) yields `0` bit diffs on `M=14` prompt logits and `32/32` greedy token match on both models. `M=1` decode is honestly classified **`LOSSLESS_STORAGE_NON_IDENTICAL_EXECUTION`** (`decode_top1_agree = 31/31`, `min_cos = 0.99950` Qwen / `0.99982` SmolLM2; first 1-ULP divergence on token `151644` occurs at L12 `gate_proj[2294]` and `up_proj[2897]`, both with `0` escapes, where FP64 exact dot sits within `3.4e-8–8e-8` of the BF16 rounding midpoint).
- **Level-B prefill (`rex4_sgm_gemm.py`, `0` DRAM scratch)**: `simdgroup_matrix<bfloat,8,8>` hits `0.868×` on `embed_tokens M=128`, `0.742×` on `q_proj M=128`, `0.683×` on `gate_proj M=32` (6.7–16× faster than scalar `rex4_gemm_128`).
- **Two-tier Pareto design**: `PLW\x01 dense` (`10.635 b/w`, `-33.53%`, `4.6 MiB` RSS) for disk/transfer; `PLW\x01 rex4`/`rex3` (`12.04` / `11.26 b/w`, `-24.8%` / `-29.7%`) for zero-copy Metal execution.

## 4. Direct Rust `PLW\x01` Integration & 3rd-Architecture Check (`granite_check.json`)
`living_llm.py` now loads directly from `format-rust`'s CRC32C-verified `PLW\x01` archives via `rust_stream/plw_loader.py` (`--plw-path`, auto-defaulting to `cache/{model}_{mode}.plw`; `@verifier` `#33`/`#35` PASS) and exposes `--prefill {slab-exact,level-b-sgm,fused-scalar}`. `rex_core.py` also adds zero-copy `rex3_embed_128` so `qwen_rex3.plw` executes all 169/169 2D matrices as pure `REX-3` (`695.1 MB`, `11.255 b/w`, `-29.65%`).
- **`qwen_rex4.plw` (`slab-exact`)**: `744.9 MB` active / `864.8 MB` peak, `259.6 tok/s` long decode, greedy `16/16` exact (`40, 2776, ...`).
- **`qwen_rex4.plw` (`level-b-sgm`, 0 DRAM scratch)**: `744.9 MB` active / `953.4 MB` peak, `268.9 tok/s` (`long 271.4`), `M=128` prefill `42.8 ms` (vs `75.8 ms` synced `slab-exact`), prompt `13/14` top-1 (pos 13 tie break `40:16.125 == 9707:16.125`), `seeded_sample_match=true`.
- **`qwen_rex3.plw` (`100% REX-3` incl. `rex3_embed_128`)**: `697.7 MB` active / `823.9 MB` peak, `274.1 tok/s` (`long 262.5`), prompt `13/14` top-1 (pos 13 tie break), `seeded_sample_match=true`.
- **`smollm_rex4.plw` (`slab-exact`)**: `204.3 MB` active / `245.9 MB` peak, `384.2 tok/s` (`long 380.5`).
- **`granite_rex4.plw` (`hf_granite_embed_125m.safetensors`, 12L RoBERTa BF16 encoder, `0.458s` Rust encode at `3.50 MiB` RSS)**:
  - Size: `249.29 -> 187.71 MB` (`12.05 b/w`, `-24.70%`); `IOAccelerator` GPU memory `189.7 MB` (vs `~249 MB` raw, `-24%`), while post-load raw `phys_footprint = 336.5 MB` (vs `268.9 MB` `mx.load`) includes a fixed `117.4 MB` Metal unmapped graphics staging pool.
  - `slab-exact seq=16`: **`0 / 12,288` bits diff (`cls_cos=1.000000`)**; `slab-exact seq=64`: **`0 / 49,152` bits diff (`cls_cos=1.000000`)**; `slab-exact seq=1`: `2.16 ms` vs MLX `2.87 ms` (`1.324×`, `cls_cos=0.999984`).
  - `level-b-sgm seq=16/64`: `cls_cos=0.999961 / 0.999957`, `9.40 / 9.46 ms`.

## 5. Exact MLX `L32_e4_fma` Reduction — `0` Bit Diffs Across ALL 3 Models (`#37` Unlock!)
Matching MLX's `M=1` `gemv_axbpy` order (`32` lanes/row × `4` elems/lane, in-order `fma(w, x, acc)`, `simd_shuffle_down(16,8,4,2,1)` — identical to `REX-4/REX-3 ILV-128`'s native 128-element chunk!) with an `O(1)` sorted CSR escape cursor (`e_cur`) achieves **100% `BIT_IDENTICAL` execution (`0` bit mismatches, `0.0` max abs, `0` max ULP)** across every tested layer, logit, greedy token, and seeded sample on **ALL 3 offline BF16 architectures**:

| Model / Archive | Bits/w (Saved) | `mx_active` / `mx_peak` | Exactness vs Stock MLX BF16 | Exploratory Decode (tok/s) |
|---|---:|---:|---|---:|
| Qwen2.5-0.5B `qwen_rex4.plw` (`slab-exact`) | `12.039` (`-24.76%`) | `744.9 / 864.9 MB` | **`0 / 6,837,120`** (`M=14` + 31 dec), greedy `32/32`, seeded `8/8` | **`286.9`** (`long 282.5` vs MLX `268.7`) |
| Qwen2.5-0.5B `qwen_rex3.plw` (`100% REX-3`) | **`11.255` (`-29.65%`)** | **`697.7 / 824.0 MB`** | **`0 / 6,989,056`** (46 `M=1` steps), seeded `8/8` | **`277.5`** (`long 274.0` vs MLX `268.7`) |
| SmolLM2-135M `smollm_rex4.plw` (`slab-exact`) | `12.059` (`-24.63%`) | `204.3 / 247.8 MB` | **`0 / 2,211,840`** (`M=14` + 31 dec), greedy `32/32`, seeded `8/8` | `349.9` (`long 337.1` vs MLX `491.5`) |
| Granite-Embed-125M `granite_rex4.plw` (`slab-exact`) | `12.049` (`-24.70%`) | `187.8 MB` (`IOAccel 189.7`) | **`0/768` (`seq=1`), `0/12,288` (`seq=16`), `0/49,152` (`seq=64`)** | — |

`exact_m1=True` is now the default in `RexKernelRunner` and `living_llm.py` (opt out with `--fast-m1`). Note `rex4_exact` (`286.9 tok/s`) is actually **faster** than `rex4_fast` (`248.7 tok/s`) after fixing the `O(chunks * esc)` cursor to `O(1)`.

512 MiB cold-cache ring (`16 × [4096, 4096]`, calmer host):
- MLX BF16: `1.2667 ms` (`423.8 GB/s`)
- `REX-4 ILV-128 exact_m1`: **`1.0833 ms` (`1.169×`, `12.02 b/w`, `bits=0`)** vs `REX-4 ILV-128 fast_m1` `1.2806 ms` (`0.989×`)
- `REX-4 ILV-512`: **`0.9692 ms` (`1.307×`, `553.9 GB/s` effective = `98.2%` of theoretical `1.331×` BW ceiling, `12.02 b/w`, `bits=0`)**
- `REX-3 ILV-512`: `1.8836 ms` (`0.672×`, `11.26 b/w`, `bits=0`) — whereas `REX-3 ILV-128 exact_m1` on Qwen (`695.1 MB`, `11.255 b/w`) ran `277.5 tok/s` (`long 274.0 tok/s`).

## 6. Phase 2A Flagship Models — `Qwen2.5-7B-Instruct` (`15.23 GB`) & `SmolLM2-1.7B-Instruct` (`3.42 GB`)
### 6.1 SWAR `O(1)` Parallel Escape Upgrade & Full `REX-3 ILV-512` Support (`rex_core.py`)
Both `Qwen2.5-7B-Instruct` (`hidden=3584`, `inter=18944`, untied `lm_head`) and `SmolLM2-1.7B-Instruct` (`hidden=2048`, `inter=8192`, tied) are 100% `K % 512 == 0`, so `PLW\x01` emits `ILV-512`.
- Added `rex3_512_exact`, `rex3_embed_512` (refactored via `make_rex3_embed`), and `rex3_decode_slab_{128,512}` (making `qwen_rex3.plw` `M=14` `slab-exact` `0 / 2,127,104` + 15 decode `0` diffs!).
- Upgraded `rex4_{128,512}_exact` escaped rows from serial `while (e_cur < ee)` + local arrays to **pure scalar registers + SWAR nibble-`0xF` detection `(c & (c>>1) & (c>>2) & (c>>3)) & 0x1111u` + `simd_any` + `simd_prefix_exclusive_sum`**. Because `Qwen2.5-7B` Layer 0 `gate_proj` has `max_row_esc = 797` and `down_proj` has `3584/3584` rows escaped, this yielded **`2.06–2.36×` speedup** while preserving `0` bit diffs:
  - `q_proj [3584, 3584]`: `R4e` `0.310 → 0.220 ms` (**`1.37×` vs MLX `0.301 ms`**), `R3e` `0.216 ms` (**`1.39×`**)
  - `gate_proj [18944, 3584]`: `R4e` `0.825 → 0.349 ms` (**`1.42×` vs MLX `0.494 ms`**), `R3e` `0.377 ms` (**`1.31×`**)
  - `down_proj [3584, 18944]`: `R4e` `0.733 → 0.356 ms` (**`1.42×` vs MLX `0.505 ms`**), `R3e` `0.384 ms` (**`1.32×`**)
- Raised `RexKernelRunner.MAX_SLAB_BYTES` from `4 MiB` to **`8 MiB`** with **`128`-row alignment** (`max(128, (8 MiB // (k * 2)) & ~127)`): on `Qwen2.5-7B` `down_proj` (`3584×18944`), `ns=64` (`2.31 MiB`) caused `10` 1-ULP Steel/NAX split diffs vs full `w.T`, while `ns=128` (`4.62 MiB <= 8 MiB`) gives **`0 / 50,176` (`M=14`) and `0 / 458,752` (`M=128`)** — and halves `lm_head` slab launches (`264 → 132`). `slab-exact` remains labeled **bounded-slab (`<= 8 MiB`) hybrid prefill**.

### 6.2 `SmolLM2-1.7B-Instruct` (`3.423 GB` BF16, `exact_smollm17b_*.json`, `exp_smollm17b_*.json`)
| Mode | Size (b/w, saved) | `mx_active` / `mx_peak` | Exactness vs Stock MLX BF16 | Exploratory Decode (`loadavg=34.0`) |
|---|---:|---:|---|---:|
| `mlx` | `3.423 GB` (`16.00`) | `3,422.8 / 3,580.8 MB` | ref | `121.2 tok/s` (`long 118.5`) |
| `rex4` (`slab-exact`) | `2.571 GB` (`12.020`, `-24.87%`) | `2,572.4 / 2,646.6 MB` | **`0/688,128` (`M=14`), `0/1,523,712` (31 dec), `0/6,291,456` (`M=128`), greedy `32/32`, seeded `8/8`** | **`147.4 tok/s`** (`long 145.4`, `1.22–1.23×`) |
| `rex3` (`slab-exact`) | `2.405 GB` (`11.243`, `-29.73%`) | `2,407.3 / 2,484.7 MB` | **`0/688,128` (`M=14`), `0/1,523,712` (31 dec), `0/6,291,456` (`M=128`), greedy `32/32`, seeded `8/8`** | **`129.9 tok/s`** (`long 140.0`, `1.07–1.18×`) |

### 6.3 Gate 4 Capacity Demo — `Qwen2.5-7B-Instruct` under `12.5 GiB` (`13.42 GB`) Cap (`gate4_qwen7b.json`)
Each arm ran in its own fresh OS subprocess (`mlx==0.33.0`, `mx.set_memory_limit(12.5 GiB)`, `footprint -j`, `vm_stat`, contended `loadavg=33.9–50.8` — official speedup awaits quiet-machine paired runs `pairs >= 5`):

| Arm (Fidelity Class) | b/w (Saved) | OS `phys_footprint` load / run | Under `12.5 GiB`? (Headroom) | Swapout / Pageout | `M=14` + 31 dec (`6,842,880` logits) | Greedy / Seeded | Exp. Decode (`long`) |
|---|---:|---:|---|---:|---|---|---:|
| `mlx_bf16` (REF) | `16.00` (`0%`) | `15,269.9 / 15,442.0 MB` | **NO (`-1.88 GiB`)** | `0 / 0` | ref | ref | `21.79` (`20.29`) |
| **`prism_rex4` (LOSSLESS EXACT)** | `12.052` (`-24.68%`) | **`11,512.5 / 11,856.7 MB`** | **YES (`+1.46 GiB`)** | `0 / 0` | **`0` diffs (`max_abs=0.0`, `0` ULP)** | **`32/32` / `8/8`** | **`37.49`** (`29.77`) |
| **`prism_rex3` (LOSSLESS EXACT)** | `11.273` (`-29.54%`) | **`10,771.5 / 11,107.3 MB`** | **YES (`+2.16 GiB`)** | `0 / 0` | **`0` diffs (`max_abs=0.0`, `0` ULP)** | **`32/32` / `8/8`** | `10.09`* (`13.54`*) |
| `mlx_q8` (LOSSY Q8_G64) | `8.500` (`-46.87%`) | `9,501.8 / 8,666.2 MB` | YES (`+4.43 GiB`) | `0 / 0` | `6,554,994` diffs (`max_abs=16.19`, `cos=0.889`) | `false` / `true` | `59.61` (`58.39`) |
| `mlx_q4` (LOSSY Q4_G64) | `4.501` (`-71.87%`) | `5,694.3 / 5,006.0 MB` | YES (`+7.84 GiB`) | `0 / 0` | `6,807,721` diffs (`max_abs=38.03`, `cos=-0.694`) | `false` / `false` | `92.71` (`77.99`) |

*\*`prism_rex3` hit a host `loadavg=50.8` spike during `task-414` (`swapins=3,532` host-wide, `swapouts=0`); in the earlier `loadavg=14.1` run, `prism_rex3` hit `31.93 tok/s` long decode and `1.31–1.39×` vs MLX on single-layer `[3584, 3584]` / `[18944, 3584]` / `[3584, 18944]`.*

**Honest `M=128` multi-slab scope**:
- `BIT_IDENTICAL` verified: `M=1` all 5 models (`0` diffs), `M=14` prompt + `31` decode on `Qwen2.5-7B-Instruct` (`0/6,842,880` both `rex4` & `rex3`), `SmolLM2-1.7B-Instruct` (`M=14`, `31` dec, AND `M=128` `0/6,291,456` both `rex4` & `rex3`), `Qwen2.5-0.5B` (`M<=16`), `SmolLM2-135M` (`M<=128`), `Granite-Embed-125M` (`seq<=64`).
- `LOSSLESS_STORAGE_NON_IDENTICAL_EXECUTION`: `Qwen2.5-7B-Instruct M=128` (`16,418,570/19,464,192`, `max_abs=0.375`), `Qwen2.5-0.5B M=128` (`15,615,496/19,447,808`, `max_abs=0.406`), `Granite seq=128` — multi-slab `N`-split schedule change inside MLX's own GEMM.

## 7. Phase 3 Priorities 1 & 5 — Prefill Solved (M5 Max NAX `tensor_ops` + `layer-exact`) & Long Context (`2K/8K/32K`)
### 7.1 New Prefill Engines (`prefill_kernels.py`, `rex_core.py`, `living_llm.py`, `gate4_capacity.py`)
Metal `4.10` (`__METAL_VERSION__ == 410`) exposes `mpp::tensor_ops::matmul2d` directly inside `mx.fast.metal_kernel` on Apple M5 Max (`is_nax_available() == True`).
- **`level-b-fused`** (**ZERO DRAM scratch**, pure compressed Level-B for all `M`, `REX-4/REX-3 × ILV-512/128`):
  - `M = 1`: `exact_m1` (`L32_e4_fma` + SWAR `O(1)` escapes, **`0` bit diffs**).
  - `M = 2..16`: split-K NAX `16×32` (`BN=32`, 4 SGs splitting K across `8 KiB` `W_tg`, `O(1)` SWAR escapes) — beats stock MLX BF16 on 7B `M=14` layers (`q_proj 0.23 vs 0.66ms`, `gate_proj 0.52 vs 1.11ms`, `down_proj 0.76 vs 1.04ms`).
  - `M >= 17`: `BM=64, BN=64, BK=128, XK=32`, bank-conflict-free `+8` padding (`22.5 KiB` SRAM, 8 SGs / `16×32` per SG, `29%` speedup vs unpadded; `abs = 0.0000` on `q_proj` & `gate_proj`).
- **`layer-exact`** (transparently declared **Level-A `<= 192 MiB` transient scratch**):
  - Decodes full transformer projections (`<= 135.8 MB` on 7B) in 1 async kernel launch into native M5 Max NAX `mx.matmul` (giant `1.09 GB` `lm_head` chunked at `<= 192 MiB`, 6 chunks instead of 264). Skips `mx.eval()` sync for tiny `<= 8 MiB` single-slab matrices (`Granite-Embed-125M` dropped `6.9×`: `14.00 → 2.05 ms`!).

### 7.2 `Qwen2.5-7B-Instruct` Prefill Comparison (28L, untied `152,064`-dim `lm_head`, exploratory `loadavg=8–10`)
| Mode (Scratch) | `M=14` (full logits) | `M=128` (full logits) | `M=2048` (last logit) | Gate 4 `os_fp` run / `M=14` |
|---|---:|---:|---:|---|
| `slab-exact` (old `#54`, `<=8 MiB`) | `459.7 ms` | `517.3 ms` | — | `11,857 MB` (`d=0`) |
| `mlx_bf16` (REF, `15.23 GB`) | `35.6 ms` | `59.2 ms` | `534.1 ms` | `15,442 MB` (**OVER `12.5 GiB`**) |
| **`rex4_level_b_fused` (`0 B`!)** | **`49.7 ms` (`1.40×` MLX, `9.2×` faster!)** | **`88.1 ms` (`1.49×` MLX, `5.9×` faster!)** | `1,240.3 ms` (`2.32×`) | **`11,945.7 MB` (`+1.37 GiB`, `53.8ms`)** |
| **`rex3_level_b_fused` (`0 B`!)** | **`49.7 ms` (`1.40×` MLX, `9.2×` faster!)** | **`105.5 ms` (`1.78×` MLX, `4.9×` faster!)** | `1,640.9 ms` (`3.07×`) | **`11,205.1 MB` (`+2.06 GiB`, `52.8ms`)** |
| **`rex4_layer_exact` (`<=192 MiB`)** | **`122.1 ms` (`d=0 BIT_ID`!)** | **`145.0 ms` (`d=0 BIT_ID`!)** | **`687.6 ms` (`1.29×` MLX, `d=0 BIT_ID`!)** | **`12,421.0 MB` (`+0.93 GiB`, `d=0`)** |
| **`rex3_layer_exact` (`<=192 MiB`)** | **`132.2 ms` (`d=0 BIT_ID`!)** | **`151.2 ms` (`d=0 BIT_ID`!)** | **`728.2 ms` (`1.36×` MLX, `d=0 BIT_ID`!)** | **`11,880.8 MB` (`+1.44 GiB`, `d=0`)** |

**`Granite-Embed-125M` (`granite_check.json`, `0` bit diffs at `seq=1/16/64/128`!):**
- `slab-exact` (strict `<= 8 MiB` weight slab, **always** `mx.eval(out_y)` per matrix after `@verifier` #71 VETO #1): `mx_extra = 10.58 / 13.66 / 18.88 MB` (down from `241–270 MB` lazy expansion!), `seq=1`: `1.98ms` (`1.013×` MLX), `seq=16/64/128`: `20.30 / 18.38 / 20.75 ms` — **ALL `0` bit diffs, `cls_cos = 1.000000`!**
- `layer-exact` (Level-A transient scratch, skips `mx.eval` for `<=8 MiB` single-slab mats): `seq=16`: **`2.61ms`** (`1.95ms` MLX), `seq=64`: **`3.23ms`** (`2.56ms` MLX), `seq=128`: **`3.63ms`** (`2.99ms` MLX) — **ALL `0` bit diffs, `cls_cos = 1.000000`!**
- `level-b-fused` (`0 B` weight scratch, `mx_extra = 11.86 / 45.02 / 90.05 MB` activations): `seq=16` `3.77 ms`, `seq=64` `4.86 ms`, `seq=128` `5.15 ms` (`cls_cos = 0.999954–0.999964`).

### 7.3 Priority 5 — Long-Context `2K / 8K / 32K` (`bench_long_context.py`, `longctx_{qwen7b,smollm17b}.json`)
`layer-exact`, `chunk_size=2048`, `x[:, -1:, :]` sliced before `lm_head`, fresh subprocess per row (`0` swapouts, `0` pageouts):

| Model | `ctx` | Arm | Prefill ms (`t/s`) | Dec `t/s` | KV delta | `mx_act_pf` / `mx_pk` | OS `fp_pf` / `fp_pk` | Exact vs MLX |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `SmolLM2-1.7B` | `2048` | `mlx` / `rex4` / `rex3` | `139` / `171` / `182` | `62.4` / **`90.0`** / **`99.2`** | `428.7 MB` | `3.85/4.66` / `3.00/3.25` / `2.84/3.08 GB` | `4.82/7.02` / `3.44/6.01` / `3.28/5.84 GB` | **`d=0, gen=True`** |
| `SmolLM2-1.7B` | `8192` | `mlx` / `rex4` / `rex3` | `710` / `1084` / `2188`* | `47.0` / `46.5` / `28.7`* | `1636.7 MB` | `5.06/6.85` / `4.21/5.64` / `4.04/5.48 GB` | `8.30/16.10` / `7.08/15.15` / `6.91/14.98 GB` | **`d=0, gen=True`** |
| `Qwen2.5-7B` | `2048` | `mlx` / `rex4` / `rex3` | `1387` / **`1092`** / `1370` | `16.1` / **`31.5`** / `15.3` | `126.0 MB` | `15.36/15.61` / **`11.60/12.22`** / **`10.86/11.48 GB`** | `15.56/15.83` / **`12.57/12.74`** / **`11.69/11.86 GB`** | **`d=0, gen=True`** |
| `Qwen2.5-7B` | `8192` | `mlx` / `rex4` / `rex3` | `7865` / **`7199`** / **`6567`** | `13.5` / **`27.4`** / `16.0` | `478.3 MB` | `15.71/16.32` / **`11.95/12.92`** / **`11.21/12.18 GB`** | `16.27/16.50` / `13.50/13.62` / **`12.89/13.50 GB`** | **`d=0, gen=True`** |
| `Qwen2.5-7B` | `32768` | `mlx` / `rex4` / `rex3` | `40087` / `43171` / `41913` | `4.85` / **`11.60`** / **`12.83`** | `1887.6 MB` | `17.12/19.13` / `13.36/15.74` / **`12.62/15.00 GB`** | `19.09/19.32` / `15.34/15.92` / **`14.60/15.18 GB`** | **`d=0, gen=True`** |

*\*Exploratory single runs (`loadavg=8.9–22.1`); note `SmolLM2-1.7B` `8K` `os_fp_pk` (`15–16 GB` vs `mx_pk 5.5–6.9 GB`) reflects MLX caching freed KV concat copies during decode without `mx.clear_cache()`. Quiet-machine paired runs (`@verifier`) pending.*
