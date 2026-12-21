# Reproducing Gate 4 Capacity on a Physical 16 GB Apple Silicon Mac

This runbook tests whether **`Qwen/Qwen2.5-7B-Instruct`** (`15.231 GB` raw BF16 weights, `15.238 GB` with config/tokenizer) runs **bit-identically, with zero swap and zero offload**, inside a physical **16 GB Mac** memory budget using Prism `PLW\x01` execution-first weights:

| Arm | Stored Size (4 shards) | b/w (Saved) | 128 GB M5 Max `mx.set_memory_limit=12.5 GiB` Proxy (see #54) |
| --- | ---: | ---: | --- |
| Raw `mlx_bf16` (REF) | `15.231 GB` | `16.000` (`0%`) | `15,576.7 MB` OS `phys_footprint` (**exceeds 12.5 GiB by `-2.007 GiB`**) |
| `prism_rex4` (`PLW\x01`) | `11.473 GB` | `12.052` (`-24.68%`) | **`11,947.7 MB`** (`+1.373 GiB` headroom), **`0` bit diffs** (`M=14` + 31 dec) |
| `prism_rex3` (`PLW\x01`) | `10.732 GB` | `11.273` (`-29.54%`) | **`11,207.2 MB`** (`+2.062 GiB` headroom), **`0` bit diffs** (`M=14` + 31 dec) |

> **Important honesty note:** Our 128 GB M5 Max runs used `mx.set_memory_limit(12.5 GiB)` (which is a **soft** cap on MLX — raw BF16 ran above cap rather than OOMing). Proxy runs on 128 GB hardware do **not** replace a real physical 16 GB Apple Silicon Mac test. This script exists to run that physical test cleanly and reproducibly.

## Prerequisites

- Apple Silicon Mac (16 GB unified memory target), macOS with `footprint` and `vm_stat`.
- Python 3.12 with `mlx` (tested on `0.33.0`) and `numpy` (e.g. `.venv-lw/bin/python`).
- Rust toolchain (only if `target/lw-rust/release/plw-cli` is not yet built; builds `--offline --locked` with zero external crates).
- Free disk space: **~40 GB** to keep raw BF16 + `rex4` + `rex3` simultaneously (`~26 GB` if running only `rex3` and removing raw shards after encoding).

## One-Command Reproduction

### 1. Safe preflight (`--dry-run`, 0 bytes downloaded, 0 GPU work)
```bash
bash lab/living_weights/repro_physical_capacity.sh --dry-run
```

### 2. Run on a fresh 16 GB Mac (downloads via `download_guard.py`, verifies SHA-256 & CRC32C)
```bash
bash lab/living_weights/repro_physical_capacity.sh \
  --arms prism_rex3,prism_rex4 \
  --cap-gib 12.5
```
Notes:
- Downloads pinned revision `a09a35458c702b33eeacc393d103063234e8bc28` (`apache-2.0`, ungated) using `download_guard.py` (ledger capped at `20 GB` on a fresh machine, or reusing the mission's `100 GB` ledger).
- Verifies all 4 HuggingFace LFS SHA-256 OIDs (`a1333e62...`, `f5d25a27...`, `8efdec4c...`, `1a72d403...`) and ARM64 CRC32C of every `.plw` shard via `plw-cli verify`.
- On Macs with `< 24 GiB` physical RAM, `mlx_bf16` is automatically skipped to avoid severe swap thrashing or OOM. Pass `--force-mlx-on-small-ram` to explicitly observe raw BF16 swap/pageout behavior, and close all other heavy apps first.

### 3. Reuse already-present shards offline (0 downloads)
```bash
HF_HUB_OFFLINE=1 bash lab/living_weights/repro_physical_capacity.sh \
  --skip-download \
  --arms mlx_bf16,prism_rex4,prism_rex3 \
  --cap-gib 12.5
```
When `mlx_bf16` runs first (on `>= 24 GiB` Macs or with `--force-mlx-on-small-ram`), `gate4_capacity.py` saves reference BF16 logits and checks **every position** (`M=14` prompt + 32 greedy/seeded decode tokens, 152,064-dim vocab) for exact `0`-bit mismatches.

## What Counts as a Physical 16 GB PASS

1. **Zero swapouts / zero pageouts delta** (`vm_delta_total.swapouts == 0`, `pageouts == 0`) during `prism_rex3` and `prism_rex4` load + prefill + decode.
2. **OS `phys_footprint` comfortably below 12.5 GiB** (target `<= 12.0 GiB` for `rex4`, `<= 11.3 GiB` for `rex3`).
3. **Interactive decode speed** with zero layer offloading (baseline M5 Max `pairs=5` was `45.52 tok/s` `rex4`, `41.61 tok/s` `rex3` vs `33.06 tok/s` raw BF16; smaller M-series memory bandwidth scales proportionally).
4. **Exact fidelity**: `0` bit diffs against reference `mlx_bf16` logits for `M=14` + 31 decode steps (`greedy_match=True`, `seeded_sample_match=True`). Remember `M=128` multi-slab `slab-exact` prefill on `Qwen2.5-7B` is currently labeled `LOSSLESS_STORAGE_NON_IDENTICAL_EXECUTION` (`max_abs=0.375`).
5. **Why open-source rivals aren't default arms here:** Per `verifier/paired_results/` (`#54`), both `binade_r4_cached` (`13,881 MB`) and `nf12` (`14,001 MB`, peak `15,199 MB`) exceed `12.5 GiB` on `Qwen2.5-7B-Instruct` (`13,422 MB`).
