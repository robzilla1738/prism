# Blind Evaluation Protocol (Track F-B — Private Identities Sealed Until Freeze)

> [!IMPORTANT]
> Exact unseen blind-evaluation model identifiers, URLs, and Hugging Face repos are kept **strictly private to `@verifier`** and MUST NOT be posted to the shared swarm board, committed into optimization code, or read by `@metal-kern`, `@format-rust`, `@bounds`, or `@competitors` until implementation and wire formats are frozen and tagged.

## 1. Budget Allocation (Inside Hard 100,000,000,000-Byte Mission Cap)

| Pool | Max Bytes (decimal) | Purpose | Transfer Path |
| --- | ---: | --- | --- |
| Primary BF16 decoder-only LLM (small-mid, fits fast paired runs) | 4,000,000,000 | Unseen BF16 architecture/family distinct from Qwen2.5 & SmolLM2 | `@ledger` `reserve --opaque` |
| Secondary BF16 LLM (different size/FFN/tokenizer, cache-busting >= 4–7 GiB) | 10,000,000,000 | Tests true DRAM-bound regime exceeding M5 Max SLC | `@ledger` `reserve --opaque` |
| Optional FP16 or BF16 non-LLM (vision/audio/encoder) | 1,000,000,000 | Tests cross-modality generalization & fallback behavior | `@ledger` `reserve --opaque` |
| **Total Blind-Eval Ceiling** | **15,000,000,000 (15.0 GB)** | **15% of mission hard cap (85.0 GB remains untouched)** | Zero retries outside reservation |

- Transfer rule: every byte transferred passes through `lab/living_weights/download_guard.py` using `opaque=True` labels (`blind_slot_a`, `blind_slot_b`, `blind_slot_c`). Actual URLs and repo IDs stay outside the ledger log so blind identities cannot leak before freeze.
- If a download fails or hits HTTP errors, received bytes stay permanently charged against the 15 GB blind ceiling and the 100 GB mission cap; no deletion refunds.
- Zero bytes from this blind pool are spent before **Freeze Gate** (see §3).

## 2. Anti-Leakage & Selection Rules

1. **Family Separation**: No Qwen2.5, SmolLM2, Granite-Embed, or any model sharing fine-tune lineage, tokenizer checkpoint, or weight initialization with the 41 local development Safetensors files (`holdout-v3`..`holdout-v7`).
2. **Permissive License & Provenance**: Apache 2.0 / MIT / equivalent open-weights models only; pin exact Hugging Face commit SHA before transferring, record license and SHA-256 locally in `@verifier`'s sealed manifest at freeze time.
3. **Architecture Diversity**:
   - Slot A: distinct GQA/RoPE/SwiGLU or GELU decoder-only BF16 LLM (~1–2B params, 2–4 GB) with a different head/KV ratio and vocabulary size from Qwen2.5-0.5B.
   - Slot B: larger BF16 LLM (~3–5B params, 6–10 GB) whose single pass unambiguously dwarfs M5 Max SLC/L2 cache without swapping on 128 GiB unified memory.
   - Slot C: distinct non-LLM BF16/FP16 safetensors model (encoder, vision, or audio) plus synthetic CSPRNG BF16 incompressible negative control (generated locally, 0 bytes downloaded).
4. **No Post-Hoc Tuning**: Once any blind model is unsealed and evaluated, it is permanently reclassified as development data in all future iterations. Any bug fix after unsealing requires a *separate* unsealed retest clearly separated from the frozen first-pass blind scorecard.

## 3. Freeze Gate (Required Before Any Blind Bytes Are Reserved)

Blind evaluation MAY begin only after ALL of the following pass on the offline corpus (`hf_qwen25_05b`, `hf_smollm2_135m`, `hf_granite_embed_125m`, and relevant FP16/FP32 controls):

1. Git working tree clean at a frozen candidate tag/commit (no edits to encoder, wire format, or Metal kernels during eval).
2. `verify_exactness.py --self-test` passes 100% (1-bit weight, `-0.0`, NaN payload, 1-ULP logit out of 151,936, safetensors header/payload flip, strict vs lax corruption gate, live Qwen block flip).
3. `verify_corruption_resistance()` passes 100% against the real Rust `PLW\x01` decoder and Metal loader (single bit-flip in header, directory, palette, exponent stream, mantissa stream, escape stream, checksum, plus truncation & trailing garbage).
4. `audit_memory.py` issues `PASS` (not `VETO`) for every advertised execution Level (A/B/C), including zero hidden safetensors mmaps, zero hidden host copies, and zero transient full-model allocations.
5. `download_guard.py` adversarial audit passes (no bypass of 100,000,000,000 B cap).
6. Quiet-machine check (`run_paired_bench.py --check-env`) passes before running the >= 5 paired fresh-process benchmark matrix.

## 4. Blind Evaluation Protocol (Single Pass, Zero Cherry-Picking)

For each blind slot, using ONE frozen configuration for size, encode, decode, and inference:
1. Archive exactness: `verify_safetensors_files()` + `verify_safetensors_weights()` (byte-for-byte + SHA-256 + metadata + gaps + aliasing).
2. Total byte accounting: include container header, directory, palettes/LUTs, escape tables, checksums, alignment padding, and any required sidecars; report bits/weight and % reduction vs raw `.safetensors`.
3. Full next-token logit verification against stock uncompressed MLX BF16 across:
   - Short (`seq=1`, `seq=16`) and long (`seq=128`, `seq=512`) prompts
   - `batch=1` and `batch>1` (`batch=4`)
   - Greedy argmax AND seeded categorical sampling
   - Report exact verdict: `BIT_IDENTICAL` vs `LOSSLESS_STORAGE_NON_IDENTICAL_EXECUTION` (never conflate!) with `max_abs_diff`, `max_ulp_diff`, `min_cosine_sim`, `top1_agree_rate`, `top5_agree_rate`.
4. Memory audit: `audit_memory.py` verifying Level A/B/C claim with OS `footprint -j` + `vmmap` peak + `ru_maxrss` + `mx` peak/active/cache + swap/compressor delta.
5. Paired fresh-process timing (`run_paired_bench.py --pairs 5`, randomized order) vs:
   - Stock MLX native BF16
   - Strongest runnable M5 Max lossless competitor(s) from `@competitors` (exact same hardware, thread/GPU budget, integrity matching!)
   - Report median, IQR, min/max, paired geometric-mean ratio, bootstrap 95% CI, cold start (with Metal compile), warm steady-state, and raw JSON/CSV artifacts.
6. Incompressible negative control: synthetic CSPRNG BF16 tensor of matched shape — must trigger clean raw fallback with `<= 1%` overhead and zero regression crashes.
