# Prism Living Weights — Cycle 1 Official Baselines & Competitors Audit

**Owned directory:** `lab/living_weights/adaptive/baselines/`  
**Host:** Apple M5 Max (`applegpu_g17s`, gen `17`, class `s`, 128 GiB unified RAM, macOS `27.2.1`)  
**Offline guarantee:** `HF_HUB_OFFLINE=1`, **`0 B` model weights downloaded**.  
**Contention disclosure:** Directional Cycle 1 runs below executed at `loadavg1 = 2.37–5.48` (light background activity). All official comparative claims require `@auditor`'s quiet-machine 10-pair randomized sweeps using `baselines_runner.py`.  
**Unit convention:** Decimal `MB = 10^6 B`, `GB = 10^9 B`; binary `GiB = 2^30 B` (`12.5 GiB = 13,421.77 MB`). All OS memory values come from `footprint -p <pid> -j` honoring `bytes per unit`.

---

## 1. Exact Competitor Versions, Commits, Licenses & Hardware Dispatch

| Competitor | Installed / Local Repo | Upstream HEAD (verified `git ls-remote`) | Commit Date | License | Apple M5 Max (`applegpu_g17s`) Dispatch |
| --- | --- | --- | --- | --- | --- |
| **Stock MLX** | `mlx==0.33.0` (`.venv-lw`) | — | — | MIT | Native `gemv_t` (`M=1`), `gemv_wide` (`M=2..5`), Steel/NAX (`M>5`); `mx.quantize(..., mode="mxfp4")` supported (2-tuple `(wq, scales)`, `4.25 b/w`) |
| **Binade** | `binade==0.1.4` + `mlx==0.32.2` + `mlx-lm==0.31.3` (`.venv-comp`) | `b8a0afa` (`0.1.5`, `main`) | `2026-12-03` | Apache-2.0 | `binade._device() = [17, 's']`; `use_matvec=True`, `use_wide=True` (`M=2..5`), **`use_mma=False`** (fused GEMM disabled on gen 17; `M>=6` rebuilds BF16 via `self.dense()` + `mx.matmul`) |
| **NF12** | `nf12-1.1.0.dist-info` (`nf12.__version__ == "1.0.0"` hardcoded at `__init__.py:31`) + `mlx==0.32.4` + `nanobind==3.1.0` (`.venv-comp-nf12`) | `97c4101` (`master`, +1 past `v1.1.0` Metal PR `#6`) | `2026-11-14` | Apache-2.0 | `M<=4`: `small_scalar` (16-row super-atom, 4-lane `simd_shuffle_xor(1),(2)` + K-split); `M=5..16`: `register_mma` (`simdgroup_float8x8`); `M>=17`: `decode_then_mx_matmul` |
| **mlx-dfloat** | `mlx-dfloat==0.2.2` + `mlx==0.32.2` (`.venv-comp`) | `17e8738` (`v0.2.2`, `main`) | `2026-11-13` | Apache-2.0 | Decode-only Level-A Metal kernel (`_metal_decode.py`, `CAP=16192`, `THREADS=512`); **no encoder and no fused GEMV/GEMM** |
| **OpenZL** | `openzl==0.3.0` (`.venv-comp`) | `4205864` | `2026-12-18` | BSD | CPU storage graph codec only (`<= 8 MiB` chunks) |

### Binade `0.1.4` → `0.1.5` Upgrade Check
`diff -rq .venv-comp/.../binade .comp-repos/binade/binade` proves **only two files changed**:
1. `binade/__init__.py`: `__version__ = "0.1.4"` → `"0.1.5"`.
2. `binade/unpack.py`: 4-line guard refusing unpack when weight shards are missing.

Zero changes exist in `r4.py`, `draft.py`, `kernel.py`, `serve.py`, or any Metal/CUDA/self-draft code. Therefore no separate `.venv-comp-binade-latest` venv was created (leaving `.venv-comp` intact).

### NF12 & mlx-dfloat Upstream Checks
- **`dphnAI/nf12`**: `master` HEAD (`97c4101`) matches local `.comp-repos/nf12` exactly; no newer release or MLX-exact mode exists. (`nf12.__version__` prints `"1.0.0"` despite `1.1.0` packaging metadata.)
- **`IonDen/mlx-dfloat`**: `main` HEAD (`17e8738`, tag `v0.2.2`) matches local `.comp-repos/mlx-dfloat` exactly. Only unrelated branches (`chore/lock-advisories`, `docs/readme-problem-first`, `feature/0056-api-watchdog`) exist; no fused GEMV/GEMM kernel exists.

---

## 2. Deep Audit: Binade's Official Self-Draft Path (`binade/mlx/draft.py`)

**Raw artifact:** [binade_self_draft_audit.json](binade_self_draft_audit.json)

### Mechanism
`binade.mlx.draft.build_draft(model, path, bits=4, group_size=64)` (already shipped in **both** `0.1.4` and `0.1.5`) rebuilds every `R4Linear` / `R4Embedding` matrix to BF16 (`mods[p].dense()`) and calls `mx.quantize(w, group_size=64, bits=4)` to allocate a **separate resident 4-bit affine draft copy** (sharing norms, small tensors, and `RiceEmbedding`). Zero extra bytes are downloaded. `speculative_greedy()` proposes `k` tokens via the Q4 draft and verifies `M = k + 1` rows in one pass of `R4._wide()` (`k <= 4`).

### Critical Finding 1 — README Memory Claim Disproved (`16.57–16.59 b/w > 16.00 b/w` BF16!)
`binade/README.md:166` states: *"Resident memory grows by about 4.5 bits per weight for the draft, still below BF16's 16."* Empirically, **R4 (`~12.07–12.10 b/w`) + Q4_G64 draft (`+4.50 b/w`) = `16.57–16.59 b/w` — exceeding raw BF16 on every model tested!** (Consistent with Binade's own `self_draft.md` tables showing `17.3 GB` on Llama 3.1 8B and `25.0 GB` on Gemma 4 12B.)

| Model (pre-encoded zero-leak R4 cache, `--wire --cache 2G`) | Raw BF16 bytes | `binade_r4` res. (`b/w`) | `+ Q4_G64 draft` (`b/w`) | Combined res. (`b/w`) | Exceeds BF16? | OS `fp_load` / `fp_run` / `fp_peak` (`MB`) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `Qwen2.5-0.5B` | `988.1 MB` | `746.9 MB` (`12.095`) | `+277.9 MB` (`+4.499`) | **`1,024.8 MB` (`16.595`)** | **YES (`+36.7 MB`)** | R4: `788 / 1,222 / 1,613` · Self-draft: `1,198 / 1,220 / 1,920` |
| `SmolLM2-1.7B-Instruct` | `3,422.8 MB` | `2,583.7 MB` (`12.078`) | `+962.6 MB` (`+4.500`) | **`3,546.3 MB` (`16.577`)** | **YES (`+123.5 MB`)** | R4: `2,623 / 3,482 / 3,511` · Self-draft: `3,739 / 4,374 / 4,525` |
| `Qwen2.5-7B-Instruct` | `15,231.2 MB` | `11,492.2 MB` (`12.072`) | `+4,283.6 MB` (`+4.500`) | **`15,775.8 MB` (`16.572`)** | **YES (`+544.5 MB`)** | R4: `11,538 / 13,674 / 13,755` · Self-draft: **`17,172 / 18,174 / 18,206`** (`16.96 GiB`!) |

Compare against `12.5 GiB` (`13,421.8 MB`) budget on `Qwen2.5-7B-Instruct`: `binade_r4` alone **exceeds** (`13.75 GB` peak), `binade_r4_self_draft_k3` **massively exceeds** (`18.21 GB` peak = `+4.78 GB` over cap, **`+5.37 GB` larger** than cached `PRISM-SPEC MXFP4-E1M7`'s `12.83 GB` peak from Phase 3!).

### Critical Finding 2 — Speed & Exactness (`Contract B` vs `gemv_wide`, **NOT** sequential `M=1`!)
- **Synthetic adversarial `R4._wide()` (`cancel_2p25_256`, `rare_exps_escape`, `special_bits_128`, `csprng_256`):** **`0` bit diffs** vs `mlx==0.32.2` at ALL `M=1,2,3,4,5,6` (`CSPRNG` blows up to `19.783 b/w` with no raw fallback).
- **Speed (6 prompts × 32 tok, directional `loadavg1 = 5.1–5.5`):**

| Model | BF16 seq `tok/s` | `k=2` (`wide`) | `k=3` (`wide`) | `k=4` (`wide`) | `k=5` (`rebuild`!) | Match `bf16_self_draft` (same `k`) | Match sequential `M=1` BF16? |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `Qwen2.5-0.5B` | `279.08` | `278.60` (`1.59` acc) | `293.08` (`2.30` acc) | `270.14` (`2.72` acc) | `199.78` (fallback) | **6/6 exact** (all `k`) | **NO** (`rust` diff@`13`, `13/32` for `k=2,3,4`) |
| `SmolLM2-1.7B` | `110.40` | `171.08` (`1.72` acc) | `184.35` (`2.27` acc) | **`185.25`** (`2.76` acc) | `123.20` (fallback) | **6/6 exact** (all `k`) | **NO** (`prose` diff@`22`, `22/32` for `k=2,3,4`) |
| `Qwen2.5-7B` | `29.48` | `43.14` (`1.80` acc) | `58.08` (`2.61` acc) | **`59.07`** (`3.32` acc) | `37.34` (fallback) | **6/6 exact** (all `k`) | **NO** (`chat` diff@`22`, `rust` diff@`1` `1/32` at `k=4`!) |

*(Standalone default-prompt `binade_r4_self_draft_k3` on `Qwen2.5-7B` reached `71.76 tok/s`, vs `binade_r4` `43.68 tok/s`!)*

**Verdict for Prism's two leaderboards:**
1. **`binade_r4_self_draft` is a STRONG speed rival (`58–59 tok/s` agg on 7B, `185 tok/s` on 1.7B) when >16 GB RAM is available**, faster than `PRISM-SPEC MXFP4-E1M7` (`45.7 tok/s` contended Phase 3) because MLX's native Q4_G64 draft + R4 `wide` beats E1M7's current custom draft/verify. Quiet-machine paired runs must include it!
2. **Exactness classification:** Passes **Contract B only against multi-row `gemv_wide` BF16** (same `k`), and **FAILS BOTH Contract B and Contract A against sequential `M=1` BF16** on all 3 models (`k=2,3,4`) due to `gemv_wide`'s 8-tile grouped dot order resolving near-ties differently (`bf16_self_draft` fails identically!).
3. **Capacity:** Fails `< 12.5 GiB` on `Qwen2.5-7B` by `+4.46 GiB` (`18.21 GB` peak > `15.52 GB` BF16!).

---

## 3. Deep Audit: NF12 (`dphnAI/nf12`, `mlx==0.32.4`)

**Raw artifact:** [nf12_audit.json](nf12_audit.json)

### Root Cause of Non-Identical Logits vs MLX BF16
- Single-layer `Qwen2.5-0.5B L0 q_proj` (`896×896`, `12.084 b/w`):
  * `M=1,2,4` (`small_scalar`): `0` diffs vs `bf16t` and `0` diffs vs MLX on random Gaussian inputs (and `0` diffs on `qwen05b` `gate/down`, `qwen7b` `down`, `smollm135m` `down`), **BUT** order-sensitive cancellation (`2^25 + 1s - 2^25`) immediately exposes the reduction-order mismatch: `cancel M=1`: `nf12 = 224.0` vs `mlx = 252.0` (`16/16` diffs); `cancel2 M=1`: `125.5` vs `120.0` (`64/64` diffs)! NF12 reduces 4-lane quads via `simd_shuffle_xor(1),(2)` + ordered K-split sums (`linear_core.h:61-68`, `linear.metal:57-58`) rather than MLX `gemv_t`'s 32-lane `simd_shuffle_down`.
  * `M=8,16` (`register_mma`): `0` diffs vs `bf16t`, **`2` diffs (`1 ULP`) at `M=8`** and **`5` diffs (`3 ULP`, `2.44e-4`) at `M=16`** vs MLX `0.32.4`.
  * `M=17,32,128` (`decode_then_mx_matmul`): **`0` diffs vs MLX `0.32.4`**, `2/9/19` diffs vs `bf16t`.

### Contract A Exact Greedy Verdict (6 Prompts × 32 Tokens) — **FAILS ON ALL 4 MODELS**
Prompt prefill (`M=43` or `48`, routed to `decode_then_mx_matmul`) gave `0` diffs vs MLX `0.32.4` on all 4 models, yet **autoregressive `M=1` greedy decode diverged on ALL 4 models**:

| Model | `bpw` | BF16 / NF12 `tok/s` | `fp_run` / `nf12_peak` (`MB`) | Prompt Prefill Diffs | Greedy Token Agree % | Exact Prompts | First Divergences | Contract A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `SmolLM2-135M` | `12.023` | `477.39 / 464.92` | `470 / 500` (`709` pk) | `0` | **`65.63%`** | `3/6` | `math@12`, `prose@5`, `explain@13` | **FAIL** |
| `Qwen2.5-0.5B` | `12.024` | `315.60 / 338.04` | `1,248 / 1,269` (`2,181` pk) | `0` | **`90.10%`** | `5/6` | `rust@13` | **FAIL** |
| `SmolLM2-1.7B` | `12.023` | `119.83 / 152.67` | `3,704 / 3,027` (`6,157` pk) | `0` | **`97.92%`** | `5/6` | `rust@28` | **FAIL** |
| `Qwen2.5-7B` | `12.052` | `33.45 / 44.47` | `15,515 / 11,746` (`15,200` pk) | `0` | **`60.94%`** | `3/6` | `prose@13`, `rust@1`, `explain@6` | **FAIL** |

*(Note: `nf12` `fp_peak` on `Qwen2.5-7B` is `15,200 MB` = `14.16 GiB`, exceeding `12.5 GiB`.)*

---

## 4. Stock MLX `0.33.0` BF16 Tuning (`batch=1` & `batch=4`)

**Raw artifact:** [mlx_tuning_audit.json](mlx_tuning_audit.json) (`loadavg1 ≈ 4.35`)

| Model | `eager_b1` | `wired+2G_b1` | `static_kv_b1` | `compiled_b1` | `b1` exact? | `eager_b4` agg (`/stream`) | `compiled_b4` agg (`/stream`) | `b4` matches `b1`? |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `SmolLM2-135M` | `501.84` | `497.90` | `488.35` | **`528.58` (`+5.3%`)** | **YES** | `1,883.94` (`470.99`) | **`2,018.20` (`504.55`)** | YES |
| `Qwen2.5-0.5B` | `315.60` | `320.93` | `308.69` | **`327.35` (`+3.7%`)** | **YES** | `1,218.08` (`304.52`) | **`1,263.98` (`315.99`)** | NO (near-tie `b=4`) |
| `SmolLM2-1.7B` | `123.94` | **`124.00`** | `122.27` | `122.30` | **YES** | `489.23` (`122.31`) | **`506.60` (`126.65`)** | YES |
| `Qwen2.5-7B` | `33.43` | `33.61` | **`34.23`** | `33.98` | **YES** | `136.81` (`34.20`) | **`136.87` (`34.22`)** | YES |

**Takeaway:** `mx.compile` + static KV gives `+3.7–5.3%` on launch-bound `<=0.5B` models while staying bit-exact (`b=1`). On `Qwen2.5-7B`, quiet-machine stock MLX BF16 runs **`33.4–34.2 tok/s`** (vs `29.4 tok/s` in contended Phase 3!), and `batch=4` achieves **`4.09×` aggregate throughput (`136.87 tok/s`, free DRAM bandwidth!)**.

---

## 5. Separate Lossy Chart (`mlx_q8`, `mlx_q4`, `mlx_mxfp4` — NEVER on Exact Leaderboards)

**Raw artifact:** [lossy_audit.json](lossy_audit.json) (`mlx==0.33.0`, 6 prompts × 32 tok; `gpu_mj_per_tok` is `IOReport` GPU-rail ONLY)

| Model | Arm | `b/w` | `fp_run` (`MB`) | `tok/s` | `pf14/128` (`ms`) | GPU `mJ/t` | Prompt `top1` % | Min Cosine | Max Abs | Greedy % (Exact?) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SmolLM2-135M` | `mlx_bf16` | `16.000` | `469.0` | `475.45` | `2.51 / 4.06` | `26.3` | `100.0` | `1.0000` | `0.00` | `100.0` (REF) |
| | `mlx_q8` | `8.502` | `367.2` | `540.22` | `2.47 / 4.74` | `32.1` | `100.0` | `0.9892` | `10.00` | `83.33` (NO) |
| | `mlx_q4` | `4.503` | `304.5` | `577.37` | `2.57 / 4.98` | `27.3` | `81.25` | `0.4097` | `21.34` | `8.85` (NO) |
| | `mlx_mxfp4` | `4.253` | `312.2` | `491.27` | `3.57 / 5.46` | `37.0` | `66.67` | `0.2578` | `28.00` | `0.00` (NO) |
| `Qwen2.5-0.5B` | `mlx_bf16` | `16.000` | `1,235.5` | `277.24` | `5.12 / 8.19` | `51.7` | `100.0` | `1.0000` | `0.00` | `100.0` (REF) |
| | `mlx_q8` | `8.501` | `802.3` | `404.08` | `3.33 / 5.12` | `56.0` | `100.0` | `0.9928` | `1.75` | `90.10` (NO) |
| | `mlx_q4` | `4.502` | `518.7` | `494.63` | `2.82 / 5.17` | `48.1` | `90.70` | `0.2965` | `15.63` | `31.77` (NO) |
| | `mlx_mxfp4` | `4.252` | `456.1` | `410.67` | `2.95 / 5.23` | `60.5` | `95.35` | `0.0475` | `20.50` | `33.33` (NO) |
| `SmolLM2-1.7B` | `mlx_bf16` | `16.000` | `3,704.9` | `121.93` | `8.87 / 14.99` | `71.3` | `100.0` | `1.0000` | `0.00` | `100.0` (REF) |
| | `mlx_q8` | `8.500` | `2,114.8` | `205.47` | `5.19 / 12.46` | `99.9` | `97.92` | `0.8797` | `6.40` | `90.63` (NO) |
| | `mlx_q4` | `4.501` | `1,263.5` | `310.03` | `3.66 / 12.83` | `110.5` | `97.92` | `0.1044` | `33.88` | `42.71` (NO) |
| | `mlx_mxfp4` | `4.251` | `1,209.7` | `309.90` | `5.06 / 13.46` | `117.5` | `87.50` | `-0.1438` | `35.75` | `21.35` (NO) |
| `Qwen2.5-7B` | `mlx_bf16` | `16.000` | `15,516.8` | `30.98` | `38.67 / 66.35` | `301.1` | `100.0` | `1.0000` | `0.00` | `100.0` (REF) |
| | `mlx_q8` | `8.500` | `8,399.5` | `57.27` | `18.39 / 39.89` | `288.5` | `100.0` | `0.9988` | `0.81` | `78.65` (NO) |
| | `mlx_q4` | `4.501` | `4,520.3` | `97.23` | `11.97 / 39.28` | `313.5` | `95.35` | `0.8488` | `6.39` | `63.54` (NO) |
| | `mlx_mxfp4` | `4.251` | `4,348.0` | `79.31` | `16.53 / 61.33` | `553.5` | `93.02` | `0.7103` | `14.19` | `48.96` (NO) |

---

## 6. Shared-Base Multi-Variant Prototype (`shared_base_variants.py`)

**Raw artifacts:** [shared_base_smollm135m.json](shared_base_smollm135m.json), [shared_base_qwen05b.json](shared_base_qwen05b.json)

| Model | `N` | `replicas` `MB` (`agg tok/s`) | `shared_lora` `r=16` `MB` (`agg tok/s`) | `shared_sparse_delta` `1%` rows `MB` (`agg tok/s`) | Break-even `N` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SmolLM2-135M` | `1` | `300.3` (`167.0`) | `512.8` (`98.6`) | `496.4` (`162.6`) | — |
| `SmolLM2-135M` | `2` | `636.0` (`515.1`) | **`522.9` (`280.1`)** | **`483.4` (`176.3`)** | **`N=2`** |
| `SmolLM2-135M` | `8` | `1,917.9` (`526.1`) | `609.4` (`257.1`) | `506.7` (`174.1`) | `3.15–3.78×` smaller |
| `SmolLM2-135M` | `16` | `3,627.8` (`520.1`) | **`724.7` (`5.01×` smaller)** | **`546.0` (`6.64×` smaller)** | — |
| `Qwen2.5-0.5B` | `1` | `1,019.0` (`308.0`) | `1,329.9` (`203.4`) | `1,278.5` (`155.6`) | — |
| `Qwen2.5-0.5B` | `2` | `1,859.3` (`365.5`) | **`1,340.6` (`325.7`)** | **`1,451.4` (`205.8`)** | **`N=2`** |
| `Qwen2.5-0.5B` | `8` | `6,154.9` (`403.0`) | **`1,467.6` (`4.19×` smaller)** | **`1,441.5` (`4.27×` smaller)** | — |

**Exactness audit inside prototype:**
- `shared_sparse_delta` (`1%` rows): **`0` bit diffs (`max_abs=0`)** vs standalone materialized modified BF16 weights on both models.
- `shared_lora` (`y = x@W^T + (x@A^T)@B^T`): **`534,557` / `1,999,796` bit diffs (`max_abs = 1.312 / 0.875`)** vs explicitly merged `W + B@A` BF16 weight — exact only against unmerged LoRA execution, NOT merged BF16. (Note `@inventor #96` also showed real full fine-tunes like `vit_base -> facial_emotions` have `0.00%` exact unchanged weights, so naive sparse-row patching only fits sparse updates / LoRA.)

---

## 7. Runnable Official Arms for `@auditor`'s 10-Pair Quiet-Machine Runs

All arms run cleanly as standalone fresh processes with `HF_HUB_OFFLINE=1` via [baselines_runner.py](baselines_runner.py):

```bash
BASE=lab/living_weights/adaptive/baselines/baselines_runner.py
REF=$(mktemp -d)

# Reference (Contract B seq M=1 BF16, mlx==0.33.0)
HF_HUB_OFFLINE=1 .venv-lw/bin/python $BASE --model qwen7b --arm mlx_bf16 --prompt-set 6 --gen-tokens 64 --measure-energy --save-ref-dir $REF --out qwen7b_mlx.json
HF_HUB_OFFLINE=1 .venv-lw/bin/python $BASE --model qwen7b --arm mlx_bf16_tuned --compile --batch-size 1 --prompt-set 6 --gen-tokens 64 --ref-dir $REF --out qwen7b_mlx_tuned.json
HF_HUB_OFFLINE=1 .venv-lw/bin/python $BASE --model qwen7b --arm mlx_bf16_tuned --compile --batch-size 4 --prompt-set 6 --gen-tokens 64 --out qwen7b_mlx_b4.json

# Prism official exact baselines (.venv-lw)
HF_HUB_OFFLINE=1 .venv-lw/bin/python $BASE --model qwen7b --arm prism_rex4_lex --prompt-set 6 --gen-tokens 64 --measure-energy --ref-dir $REF --out qwen7b_rex4.json
HF_HUB_OFFLINE=1 .venv-lw/bin/python $BASE --model qwen7b --arm prism_spec_e1m7 --prompt-set 6 --gen-tokens 64 --measure-energy --ref-dir $REF --out qwen7b_e1m7.json

# Official Binade R4 & self-draft (.venv-comp, mlx==0.32.2; pass --binade-cache-dir for zero-leak footprint)
HF_HUB_OFFLINE=1 .venv-comp/bin/python $BASE --model qwen7b --arm binade_r4 --wire --cache-limit-gb 2.0 --prompt-set 6 --gen-tokens 64 --measure-energy --ref-dir $REF --out qwen7b_binade.json
HF_HUB_OFFLINE=1 .venv-comp/bin/python $BASE --model qwen7b --arm binade_r4_self_draft --draft-k 3 --wire --cache-limit-gb 2.0 --prompt-set 6 --gen-tokens 64 --measure-energy --ref-dir $REF --out qwen7b_binade_sd3.json
HF_HUB_OFFLINE=1 .venv-comp/bin/python $BASE --model qwen7b --arm bf16_self_draft --draft-k 3 --wire --cache-limit-gb 2.0 --prompt-set 6 --gen-tokens 64 --out qwen7b_bf16_sd3.json

# Official NF12 (.venv-comp-nf12, mlx==0.32.4 — Contract A/B FAIL expected)
HF_HUB_OFFLINE=1 .venv-comp-nf12/bin/python $BASE --model qwen7b --arm nf12 --prompt-set 6 --gen-tokens 64 --measure-energy --ref-dir $REF --out qwen7b_nf12.json

# Separate Lossy Chart (.venv-lw)
for arm in mlx_q8 mlx_q4 mlx_mxfp4; do
  HF_HUB_OFFLINE=1 .venv-lw/bin/python $BASE --model qwen7b --arm $arm --prompt-set 6 --gen-tokens 64 --measure-energy --ref-dir $REF --out qwen7b_${arm}.json
done
```
*(Supported `--model` keys: `smollm135m`, `qwen05b`, `smollm17b`, `qwen7b`. Prepacked caches exist for `smollm17b` and `qwen7b` on `prism_rex4_lex` and `prism_spec_e1m7`.)*

---

## 8. Cycle 2 — Multi-Version Shared-Base Rival Suite (`multiversion_baselines.json`)

**Script:** [bench_multiversion.py](bench_multiversion.py) (`HF_HUB_OFFLINE=1`, `0 B` downloaded, `loadavg1 = 2.61–3.61`).  
**Genuine distinct variants:** `N = 8` independent `r=16` LoRA adapters across all 7 linear projections (`q,k,v,o,gate,up,down`), each trained for 5 local gradient steps (`lr=5e-3`, next-token cross-entropy loss) on a disjoint repo markdown document (`ARCHITECTURE.md`..`VAULT.md`). Loss decreased on **all 8/8 variants** for both models (`SmolLM2-1.7B`: `pairwise_l0q_b_cos_max = 0.0571`; `Qwen2.5-7B`: `pairwise_l0q_b_cos_max = 0.0290`).

### Rival A (`separate_merged_replicas`, exact `0` diffs) vs Rival B (`shared_base_unmerged_lora`, Punica/S-LoRA batched single `W_0` read)

| Model | Rival | `N` | Model Data (`GB`) | OS `fp_run` / `fp_peak` (`MB`) | `p50 / p95` (`ms/step`) | Agg `tok/s` | GPU `mJ/t` | Exact vs Merged BF16? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `SmolLM2-1.7B` | A (replicas) | `1` | `3.423` | `5,309 / 7,005`* | `8.80 / 9.71` | `112.36` | `57.8` | YES (`0` diffs) |
| `SmolLM2-1.7B` | A (replicas) | `2` | `6.846` | `9,514 / 10,467`* | `16.14 / 16.90` | `123.96` | `54.7` | YES (`0` diffs) |
| `SmolLM2-1.7B` | A (replicas) | `4` | `13.691` | `16,924 / 17,389`* | `32.99 / 33.96` | `121.89` | `49.9` | YES (`0` diffs) |
| `SmolLM2-1.7B` | A (replicas) | `8` | `27.382` | `29,864 / 31,236`* | `65.52 / 66.96` | `122.23` | `50.3` | YES (`0` diffs) |
| `SmolLM2-1.7B` | B (unmerged) | `1` | `3.459` | `3,496 / 3,496` | `10.13 / 11.85` | `96.97` | `73.7` | **NO (`898,493` diffs)** |
| `SmolLM2-1.7B` | B (unmerged) | `2` | `3.495` | `3,726 / 3,726` | `11.02 / 12.15` | `180.33` | `51.4` | **NO (`898,493` diffs)** |
| `SmolLM2-1.7B` | B (unmerged) | `4` | `3.567` | `3,872 / 3,872` | `10.87 / 12.00` | `367.04` | `47.7` | **NO (`895,169` diffs)** |
| `SmolLM2-1.7B` | B (unmerged) | `8` | `3.712` | **`4,165 / 4,165`** | **`11.30 / 12.25`** | **`714.36`** | `64.5` | **NO (`895,169` diffs, `0.438` abs)** |
| `Qwen2.5-7B` | A (replicas) | `1` | `15.231` | `25,524 / 29,189`* | `35.20 / 39.04` | `28.49` | `211.4` | YES (`0` diffs) |
| `Qwen2.5-7B` | A (replicas) | `2` | `30.462` | `38,719 / 44,505`* | `67.72 / 70.80` | `29.63` | `202.7` | YES (`0` diffs) |
| `Qwen2.5-7B` | A (replicas) | `8` | **`121.850`** | *EXCEEDS `107.52 GiB` working set (proj.)* | — | — | — | YES (by defn) |
| `Qwen2.5-7B` | B (unmerged) | `1` | `15.312` | `15,355 / 15,355` | `35.57 / 36.88` | `28.36` | `229.0` | **NO (`2,596,263` diffs, `0.375` abs)** |
| `Qwen2.5-7B` | B (unmerged) | `2` | `15.393` | `15,720 / 15,720` | `36.80 / 39.66` | `53.98` | `145.9` | **NO (`2,588,417` diffs)** |
| `Qwen2.5-7B` | B (unmerged) | `4` | `15.554` | `16,048 / 16,048` | `35.27 / 36.91` | `113.55` | `128.1` | **NO (`2,538,660` diffs)** |
| `Qwen2.5-7B` | B (unmerged) | `8` | `15.877` | **`16,702 / 16,702`** | **`34.76 / 35.89`** | **`230.81`** | `242.0` | **NO (`2,538,660` diffs, `0.359` abs)** |

*\*Disclosed transient merge peak: Rival A builds `merged` models in RAM before `del base`, so `fp_peak` transiently reflects `base` + allocator cache; compare `Model Data (GB)` (`3.423·N` / `15.231·N GB`) for standalone merged replicas.*

### Rival C — Real Offline `ViT-Base` `N=3` Full Fine-Tunes (`F32`, `200` tensors, `eq_frac = 0.00003`)
- Files: `hf_vit_base_p16.safetensors`, `hf_facial_emotions.safetensors`, `hf_falconsai_nsfw.safetensors` (`classifier.{weight,bias}` shape mismatch stored verbatim).
- Separate raw: **`1,032.76 MB`** (`raw_load = 1,162.8 ms`). Separate `zstd:L3`: **`957.70 MB`**.

| Delta Method (all `200/200` tensors bit-exact) | Total `N=3` Bytes | Saved vs Sep Raw | Saved vs Sep `zstd:L3` | Delta Reconstruct (`ms`) |
| --- | ---: | ---: | ---: | ---: |
| `xor_zstd3` | `896.86 MB` | `13.16%` | `6.35%` | `398.1` |
| **`bg4_xor_zstd3`** | **`832.50 MB`** | **`19.39%`** | **`13.07%`** | `612.2` |
| `u32_diff_zstd3` | `904.65 MB` | `12.41%` | `5.54%` | `404.6` |
| `ord_diff_zstd3` | `904.84 MB` | `12.39%` | `5.52%` | `543.9` |

### Target Envelope for Prism Mechanism 3 (`EXACT-MERGE`)
To clear `>= 2×` concurrent independent exact variants on `N=8` (`Qwen2.5-7B`):
- **vs Rival A (exact merged replicas):** beat `121.85 GB` (`~10×` target: `<= 12.5 GiB` = `13.42 GB` on `BA12-G4` + 8 LoRA!) and `~29.6 tok/s` (`>= 60+ tok/s` exact aggregate, `p95 <= 130 ms` vs `~260 ms` proj.), with **`0` bit diffs** vs merged BF16.
- **vs Rival B (unmerged LoRA, non-exact `2.54M` diffs):** beat `16.70 GB` (`<= 12.5 GiB`, `-25%+`) AND deliver **`0` bit diffs** vs merged BF16 while staying near `p95 <= 35.9 ms` (`230.8 tok/s`) and checking `GPUPH P13` DVFS (`242.0 mJ/t` Rival B).

---

## 9. Cycle 2 — Finalized Official Single-Model Arms (`cycle2_smollm17b_smoke.json`)

Updated [baselines_runner.py](baselines_runner.py) now outputs `cold_ttft_ms`, `warm_ttft_ms`, `decode_ms`, `total_request_ms`, `M=14/128/2048` prefill sweep, `batch=1` & `batch=4`, `IOReport` GPU-rail `mJ/tok`, `footprint -p <pid> -j`, `vm_stat` swapout deltas, and explicit `exactness_tag` on every JSON record.

| Arm (`SmolLM2-1.7B`, 6 prompts × 16 tok smoke) | `b/w` | `tok/s` (`/stream`) | `cold / warm` TTFT (`ms`) | `tot_req` (`ms`) | `pf14/128/2048` (`ms`) | `fp_run` (`MB`) | GPU `mJ/t` | `exactness_tag` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `mlx_bf16` (`0.33.0`) | `16.000` | `109.95` | `42.5 / 9.8` | `146.2` | `10.0 / 16.1 / 145.3` | `4,243.0` | `76.2` | `REFERENCE_SEQ_M1_BF16` |
| `mlx_bf16_tuned` (`b=1`, compiled) | `16.000` | `110.22` | `22.3 / 10.1` | `146.2` | `9.2 / 15.7 / 144.4` | `4,256.6` | `76.3` | `EXACT_VS_SEQ_M1_BF16_B1` (`0` diffs) |
| `mlx_bf16_tuned` (`b=4`, compiled) | `16.000` | `435.91` (`108.98`) | `315.1 / 10.4` | `148.0` | `9.7 / 16.0 / —` | `3,783.9` | `68.1` | `b=4 may tie-flip via gemv_wide` |
| `binade_r4` (`0.1.4`, `0.32.2`, in-proc) | `12.078` | `129.15` | `388.6 / 36.0` | `152.2` | `23.0 / 28.6 / 156.9` | `5,784.8`* | `373.9` | `EXACT_VS_SEQ_M1_BF16_CONTRACT_B`† |
| `binade_r4_self_draft` (`k=4`, `0.32.2`) | `16.577` | `79.01`‡ | `45.8 / 33.0` | `235.6` | `23.5 / 27.5 / —` | `5,920.9`* | `401.3` | `NONEXACT_VS_SEQ_M1` (`16.58 > 16.0`) |
| `nf12` (`1.1.0`, `0.32.4`) | `12.023` | `130.38` | `35.9 / 31.7` | `146.8` | `10.9 / 32.0 / 167.3` | `3,939.5` | `181.4` | `NON_IDENTICAL_FAILS_CONTRACT_A_B`§ |
| `mlx_q8` (lossy) | `8.500` | `177.80` | `26.3 / 9.2` | `93.6` | `5.9 / 12.4 / 147.9` | `2,640.2` | `93.6` | `LOSSY` (`97.9%` greedy) |
| `mlx_q4` (lossy) | `4.501` | `254.55` | `21.1 / 8.5` | `67.5` | `4.1 / 12.8 / 151.9` | `1,784.7` | `91.0` | `LOSSY` (`59.4%` greedy) |
| `mlx_mxfp4` (lossy) | `4.251` | `281.87` | `23.2 / 9.1` | `62.3` | `4.6 / 13.9 / 157.1` | `1,697.3` | `138.6` | `LOSSY` (`37.5%` greedy) |

*†**Crucial cross-MLX-version finding for `@auditor`:** `binade_r4` (`mlx==0.32.2`) showed `2,157,616` prompt logit diffs (`max_abs = 0.5742`) against `mlx==0.33.0`'s `M=48` prefill reference, whereas `nf12` (`mlx==0.32.4`) showed `0` diffs on `M=48` prefill! Always validate `binade_r4` against a matched `mlx==0.32.2` BF16 reference (where it achieves `0` diffs).*  
*‡In-process encode without `--binade-cache-dir` inflated smoke footprint (\*); use `--binade-cache-dir` in 10-pair runs.*  
*§At `gen_tokens=16`, `nf12` had not yet reached `SmolLM2-1.7B` `rust@28` first divergence — always use `--gen-tokens >= 32` (ideally `64`) for Contract A checks.*

---

## 10. Cycle 3A Addendum — Flat Telemetry Contract, `--model-dir`, Lossy Chart, and `N=16/32` Multi-Version Rivals

### 10.1 `baselines_runner.py` Flat Telemetry & Arbitrary `--model-dir`
- Added arm aliases (`binade_r4_official -> binade_r4`, `binade_sd4_official -> binade_r4_self_draft`, `nf12_official -> nf12`), `exactness_contract`, and flat top-level keys (`fp_run_bytes`, `fp_peak_bytes`, `gpu_mj_per_tok_raw`, `gpu_mj_per_tok_above_idle`, `p13_pct`, `prefill_14_ms`, `prefill_128_ms`, `prefill_2048_ms`, `batch1_tok_s`, `batch4_tok_s`, `convert_s`).
- Fixed `GpuTelemetry.delta()` key lookup (`"dt_s"`, replacing `"dt"`); verified `above_idle < raw` on all rows of `lossy_chart.json`.
- Added `--model-dir <path>` via `load_model_spec_from_dir(Path)` (auto-detects `has_qkv_bias`, `has_qk_norm`, `tie_embeddings`, `gemma_rmsnorm`, `hidden_act`, `rope_dims`, `attn_softcap`, `final_softcap`, `embed_scale`; CPU-verified on `SmolLM2-1.7B-Instruct` and `Qwen2.5-7B-Instruct` headers).

### 10.2 Standalone Separate Lossy Chart ([lossy_chart.md](lossy_chart.md) / [lossy_chart.json](lossy_chart.json))
- `6` prompts × `64` tok, `batch=1` & `batch=4`, `M=14/128/2048`, live `gpu_rail_only_ioreport_nj` (`whole_system_power = UNVERIFIED_UNPRIVILEGED`), `HF_HUB_OFFLINE=1` (`0 B` downloaded).
- **Contention disclosure:** `loadavg1 = 19.6–25.1` (`loadavg5 = 30.3–38.3`); timing/energy are contended single fresh-process runs (`qwen7b mlx_bf16` caught a spike during the `0.25s` idle probe: `141.81 raw / 9.48 >idle`).
- **Key non-exactness evidence (contention-invariant):**
  - `SmolLM2-1.7B`: `mlx_q8` (`8.500 b/w`, `5.03 GiB` peak, `cos=0.8797`, `greedy=82.03%`), `mlx_q4` (`4.501 b/w`, `4.23 GiB`, `cos=0.1044`, `greedy=24.48%`), `mlx_mxfp4` (`4.251 b/w`, `4.18 GiB`, `cos=-0.1438`, `greedy=11.46%`).
  - `Qwen2.5-7B`: `mlx_q8` (`8.500 b/w`, `11.00 GiB`, `cos=0.9988`, `greedy=72.40%`), `mlx_q4` (`4.500 b/w`, `7.45 GiB`, `cos=0.8488`, `greedy=48.96%`), `mlx_mxfp4` (`4.250 b/w`, `7.23 GiB`, `cos=0.7103`, `greedy=33.07%`).

### 10.3 `N=1..32` Multi-Version Rivals ([multiversion_baselines.json](multiversion_baselines.json))
- Expanded to `32` disjoint repo `.md`/`.rs` docs (`r=16` LoRA, `5` steps, `unique_sha=32/32` both models; `SmolLM2-1.7B`: `31/32` decreased loss, #17 `TOKEN-TAPE.md` `+0.0092`, `max_cos=0.1702`; `Qwen2.5-7B`: `32/32` decreased loss, `min_drop=0.0255`, `max_cos=0.1175`).
- **Contention disclosure:** `task-281` ran under severe external load (`loadavg1 = 14.8–27.2` on `SmolLM2-1.7B`, `78.0–104.5` on `Qwen2.5-7B`); use **bytes, OS footprint, and exactness diffs** as contention-invariant baselines and rerun timing/energy quiet (`loadavg1 <= 4.0`). `gpu_mj_per_tok=0.0` occurred on 3 contended rows (`smollm17b A/16, B/16`, `qwen7b B/1`).

| Model | Rival | `N` | Data (`GB` / `GiB`) | OS `fp_run` / `fp_peak` (`MB`) | `diffs` vs Merged BF16 | Notes (`la1`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `SmolLM2-1.7B` | A (replicas) | `16` | `54.764 / 51.00` | `56,491.3 / 59,096.8`* | `0` | `la1=20.8` |
| `SmolLM2-1.7B` | A (replicas) | `32` | `109.53 / 102.01` | *Projected near `107.52 GiB` working set* | `0` (by defn) | not executed |
| `SmolLM2-1.7B` | B (unmerged) | `16` | `4.002 / 3.73` | `4,751.7 / 4,751.7` | `895,169` (`0.4375` abs) | `204.9 t/s`, `la1=22.4` |
| `SmolLM2-1.7B` | B (unmerged) | `32` | `4.580 / 4.27` | `5,927.4 / 5,927.4` | `895,169` (`0.4375` abs) | `1,605.3 t/s`, `la1=27.2` |
| `Qwen2.5-7B` | A (replicas) | `1` / `2` | `15.231` / `30.462` | `15,352.3` / `32,877.1`* | `0` | `la1=78.0 / 90.4` |
| `Qwen2.5-7B` | A (replicas) | `8 / 16 / 32` | `121.85 / 243.70 / 487.40` | *Exceeds `107.52 GiB` (`N>=16 > 128 GiB` RAM)* | `0` (by defn) | projected only |
| `Qwen2.5-7B` | B (unmerged) | `8` | `15.877 / 14.79` | `16,694.8 / 16,694.8` | `2,538,660` (`0.3594` abs) | `37.9 t/s`, `la1=93.9` |
| `Qwen2.5-7B` | B (unmerged) | `16` | `16.523 / 15.39` | `17,997.0 / 17,997.0` | `2,538,660` (`0.3594` abs) | `65.6 t/s`, `la1=101.6` |
| `Qwen2.5-7B` | B (unmerged) | `32` | `17.815 / 16.59` | `20,599.5 / 20,599.5` | `2,538,660` (`0.3594` abs) | `135.9 t/s`, `la1=104.5` |

*\*Rival A `fp_peak` includes transient merge peak before `del base`; prior quiet `N=1..8` timing/energy lives in §8.*
- **`ViT-Base` `N=3` Rival C:** unchanged contention-invariant sizes (`1,032.76 MB` raw, `957.70 MB` `zstd:L3`, `832.50 MB` `bg4_xor_zstd3` = `-19.39%` vs raw / `-13.07%` vs `zstd:L3`, `200/200` bit-exact; `962.4 ms` reconstruct under load).

