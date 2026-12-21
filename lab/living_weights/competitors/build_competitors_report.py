#!/usr/bin/env python3
"""Aggregate Track 1 + Track 2 JSON evidence into competitors_results.json and frontier_report.md."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_DIR = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/lab/living_weights/competitors")


def fmt_gb(b: float) -> str:
    return f"{b / 1e6:.2f} MB"


def build_literature_survey() -> list[dict[str, Any]]:
    return [
        {
            "name": "Binade",
            "source": "github.com/GuyShafir/binade (b8a0afa, 2026-12-03); PyPI binade==0.1.4",
            "license": "Apache-2.0",
            "classification": "Runnable on M5 Max (benchmarked)",
            "format": "Format 2 Rice on-disk (~10.78-10.82 bpw); R4 4-bit rank + escape runtime (~12.09-12.48 bpw); lossless BF16",
            "hardware": "Apple Silicon Metal/MLX (gen 15-16 full; gen 17 M5 Max: matvec+wide only, use_mma=False) & NVIDIA CUDA (MLX backend)",
            "notes": "Reproduces MLX 0.32.2 BF16 summation order (0 bit diffs / 0 ULP verified on M5 Max). CSPRNG 4096x4096 blows up to 27.51 bpw Rice / 19.60 bpw R4 (no raw fallback).",
        },
        {
            "name": "NyoomFloat12 (NF12)",
            "source": "github.com/dphnAI/nf12 (97c4101, 2026-11-14); NeurIPS 2026 (Liberman, Fang, Zhang, Dao, Fu)",
            "license": "Apache-2.0",
            "classification": "Runnable on M5 Max (benchmarked)",
            "format": "Fixed-length 12-bit BF16 (per-matrix power-of-2 exp_base + upper-4-bit strip) + 8x int16 verbatim escape table (~12.02 bpw); lossless BF16",
            "hardware": "NVIDIA CUDA (Ampere-Blackwell), AMD RDNA4 HIP, Apple Silicon Metal (PyTorch MPS & MLX)",
            "notes": "No LUT, zero warp divergence for M<=16; decode-then-GEMM for M>=32. NOT bit-identical to stock MLX BF16 (SmolLM2 M=16 drift max_abs=8.6094, top1=15/16). CSPRNG blows up to 28.00 bpw (no raw fallback). Paper claims 1.26-1.35x GEMV & 2.54-2.67x RL rollout throughput on CUDA.",
        },
        {
            "name": "mlx-dfloat",
            "source": "github.com/IonDen/mlx-dfloat (17e8738, 2026-11-13); PyPI mlx-dfloat==0.2.2",
            "license": "Apache-2.0",
            "classification": "Runnable on M5 Max (benchmarked)",
            "format": "DFloat11 (canonical Huffman exponents + hierarchical 256-entry LUT + 5-bit gaps); ~10.84-11.13 bpw lossless BF16",
            "hardware": "Apple Silicon Metal/MLX (decode-only Level-A; no encoder or fused GEMV/GEMM)",
            "notes": "Selftest 6/6 PASS on M5 Max. Verified bit-exact on real Qwen2.5-0.5B weights encoded by our DF11 packer (86.3 GB/s out on 14336x4096, Level-A dec+matmul 0.28x vs BF16).",
        },
        {
            "name": "ZipNN",
            "source": "arXiv:2411.05239 (Hershcovitch et al., 2024; paper CC BY 4.0); github.com/zipnn/zipnn; PyPI zipnn==0.5.4",
            "license": "CC BY 4.0 (paper) / Apache-2.0 (repo check: IBM zipnn)",
            "classification": "Runnable on M5 Max (benchmarked)",
            "format": "Byte-reordered exponent/float lossless storage codec (CPU/GPU storage & network transfer)",
            "hardware": "CPU x86_64/arm64 (benchmarked ST/MT on M5 Max) & optional CUDA plugins",
            "notes": "CRITICAL HAZARD: public byte compress() mutates caller buffer in-place (74.99% of BF16, 37.49% of FP32, 0.00% of FP16 bytes). Incompatible with torch==2.16.0 (removed torch.jit.script); requires torch<=2.10.x.",
        },
        {
            "name": "OpenZL",
            "source": "github.com/facebook/openzl (4205864, 2026-12-18); PyPI openzl==0.3.0",
            "license": "BSD License",
            "classification": "Runnable on M5 Max (benchmarked)",
            "format": "Graph-based structured lossless compressor with BFloat16Deconstruct, Float16Deconstruct, Float32Deconstruct nodes -> Zstd/Fse/Huffman",
            "hardware": "CPU (builds/runs natively on macOS arm64)",
            "notes": "No GPU execution kernel; CPU storage/loading competitor.",
        },
        {
            "name": "Zstandard (libzstd 1.6.0)",
            "source": "Homebrew zstd 1.6.0 / PyPI zstandard==0.26.0",
            "license": "BSD / GPLv2 dual",
            "classification": "Runnable on M5 Max (benchmarked)",
            "format": "General-purpose LZ77 + FSE/Huffman lossless byte compressor",
            "hardware": "CPU (ST & MT)",
            "notes": "Baseline general-purpose storage codec (levels 1, 3, 19; threads 1, 8, 16).",
        },
        {
            "name": "DFloat11",
            "source": "arXiv:2504.11651 (Zhang et al., 2025); github.com/LeanModels/DFloat11",
            "license": "Apache-2.0",
            "classification": "Hardware-incompatible (open comparison, CUDA-only)",
            "format": "Dynamic-length canonical Huffman on BF16 exponents (~10.8-11.1 bpw, ~70% size); hierarchical SRAM LUT + two-phase kernel",
            "hardware": "NVIDIA CUDA only (no Metal/Apple Silicon backend; Apple port tested via mlx-dfloat above)",
            "notes": "Rebuilds BF16 weights per transformer block before matmul (Level-A). Paper claims 1.9-46.2x over CPU offload and 5.7-14.9x longer context when VRAM-bound; Binade README measures 0.38x PyTorch BF16 at batch=1 on RTX PRO 6000.",
        },
        {
            "name": "ZipServ",
            "source": "arXiv:2603.17435 (ASPLOS '26; Fan et al., 2026); github.com/HPMLL/ZipServ_ASPLOS26",
            "license": "Apache-2.0",
            "classification": "Hardware-incompatible (open comparison, CUDA-only)",
            "format": "Fixed-length Tensor-Core-Aware Triple Bitmap Encoding (TCA-TBE), up to 30% size reduction; fused ZipGEMM decompresses into Tensor Core registers",
            "hardware": "NVIDIA CUDA Tensor Cores only (vLLM integration)",
            "notes": "Paper claims up to 2.21x kernel speedup vs cuBLAS and 1.22x avg (up to 1.66x) end-to-end vLLM throughput. Do NOT claim a win over ZipServ on M5 Max.",
        },
        {
            "name": "DietGPU",
            "source": "github.com/facebookresearch/dietgpu",
            "license": "MIT",
            "classification": "Hardware-incompatible (open comparison, CUDA-only)",
            "format": "GPU-parallel generalized ANS (rANS) entropy codec for floating-point/numeric arrays (storage/transport, non-fused)",
            "hardware": "NVIDIA CUDA only",
            "notes": "General GPU tensor compression; no fused GEMV/GEMM and no Metal backend.",
        },
        {
            "name": "NVIDIA nvCOMP",
            "source": "github.com/NVIDIA/nvcomp",
            "license": "NVIDIA SDK License Agreement (proprietary)",
            "classification": "Hardware-incompatible (open comparison, CUDA-only)",
            "format": "GPU LZ4/Snappy/Zstd/Deflate/Bitcomp/GDeflate/Cascaded (hardware Decompression Engine on Blackwell)",
            "hardware": "NVIDIA CUDA GPUs only",
            "notes": "General-purpose GPU decompression engine; no Metal backend.",
        },
        {
            "name": "HF Xet (xet-core)",
            "source": "github.com/huggingface/xet-core (PyPI hf-xet==1.8.2 installed in .venv-comp, unused offline)",
            "license": "Apache-2.0",
            "classification": "Storage/network protocol (not single-file GPU/CPU weight codec)",
            "format": "Content-defined chunking (Gearhash <=128 KiB) + BLAKE3 dedup into 64 MiB Xorbs + per-chunk LZ4 / BG4 byte grouping",
            "hardware": "CPU + cloud CAS (Hugging Face Hub distribution)",
            "notes": "Complementary distribution/dedup layer rather than in-RAM compressed execution; BG4+LZ4 concept overlaps byte-grouping.",
        },
        {
            "name": "Huff-LLM",
            "source": "arXiv:2502.00922 (Yubeaton et al., NYU, 2025)",
            "license": "Not formally released as standalone public repo with pinned OSS license",
            "classification": "Paper-only (literature comparison)",
            "format": "End-to-end lossless Huffman compression of targeted parameter subsets (~up to 32% memory reduction)",
            "hardware": "Custom ASIC / FPGA systolic array decoder architecture (not commodity GPU/Metal)",
            "notes": "Hardware-decoder co-design study; not runnable on M5 Max.",
        },
        {
            "name": "Tiled ANS (Approaching Shannon Bound)",
            "source": "arXiv:2606.15789 (Tan, Chen, Alonso, Wong, He, June 2026; ISCA)",
            "license": "Preprint; no widely indexed standalone public repo/license found",
            "classification": "Paper-only (literature comparison)",
            "format": "GEMM-tile-aligned on-the-fly ANS lossless weight decompression (BF16, INT4, AWQ, SQ8)",
            "hardware": "NVIDIA GPU / SGLang integration (literature only)",
            "notes": "Near-Shannon-bound lossless weight execution across float and quantized formats; no public Metal code.",
        },
        {
            "name": "LMC (Incremental Checkpoints)",
            "source": "arXiv:2505.09810 (Waddington & Constantinescu, IBM Research, May 2025)",
            "license": "CC BY-SA 4.0 (paper); no standalone public repo pinned",
            "classification": "Paper-only (literature comparison)",
            "format": "Language Model Compressor: byte-grouping + RLE + Huffman for training-time incremental tensor snapshots/deltas",
            "hardware": "CPU/storage checkpointing (literature only)",
            "notes": "Direct literature comparison for Prism Track E (`PLW\\x01` delta checkpoints).",
        },
    ]


def main() -> None:
    storage = json.loads((OUT_DIR / "storage_results.json").read_text())
    openzl_data = json.loads((OUT_DIR / "openzl_results.json").read_text())
    storage["openzl_matrix"] = openzl_data["rows"]
    storage["openzl_note"] = openzl_data["note"]
    bin_df = json.loads((OUT_DIR / "binade_dfloat_results.json").read_text())
    nf12 = json.loads((OUT_DIR / "nf12_results.json").read_text())
    survey = build_literature_survey()

    combined = {
        "schema": "prism.living_weights.competitors.v1",
        "track1_storage": storage,
        "track2_binade_and_dfloat": bin_df,
        "track2_nf12": nf12,
        "frontier_survey": survey,
    }
    (OUT_DIR / "competitors_results.json").write_text(json.dumps(combined, indent=2))

    # Build crisp Markdown report
    lines: list[str] = []
    lines.append("# Prism Living Weights — Frontier & Competitor Benchmark Report (Apple M5 Max)")
    lines.append("")
    lines.append("> **Zero model downloads (`HF_HUB_OFFLINE=1`).** All storage and Apple Silicon tests ran exclusively on local offline Safetensors files (`holdout-v3`..`holdout-v7`).")
    lines.append("> **Contention & version disclosure:** Host load was elevated during these runs (exact `loadavg` recorded per JSON); all throughput numbers are **exploratory/directional** pending a quiet-machine paired run via `verifier/run_paired_bench.py`. Sizes, byte-exactness, bit-diffs, and mutation hazards are deterministic.")
    lines.append("> **MLX versions:** `binade==0.1.4` pins `mlx==0.32.2` (`.venv-comp`); `nf12==1.1.0` uses `mlx==0.32.4` + `nanobind==3.1.0` (`.venv-comp-nf12`); Prism `.venv-lw` uses `mlx==0.33.0`.")
    lines.append("")

    lines.append("## 1. Executive Summary — The Real M5 Max Bar to Beat")
    lines.append("")
    lines.append("| Competitor | Role | Classification | Qwen2.5-0.5B bpw / Saved | Exact vs MLX BF16 | CSPRNG `4096×4096` bpw | M5 Max Speed (Directional) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")

    q_bin = next(m for m in bin_df["models"] if m["model"] == "Qwen2.5-0.5B")
    s_bin = next(m for m in bin_df["models"] if m["model"] == "SmolLM2-135M")
    q_nf = next(m for m in nf12["models"] if m["model"] == "Qwen2.5-0.5B")
    s_nf = next(m for m in nf12["models"] if m["model"] == "SmolLM2-135M")
    df_tiled = next(r for r in bin_df["mlx_dfloat_real_qwen"] if r["shape_label"] == "qwen_tiled_14336x4096")
    bin_tiled_m1 = next(r for r in bin_df["binade_shapes"] if r["shape_label"] == "qwen_tiled_14336x4096" and r["M"] == 1)
    bin_tiled_m32 = next(r for r in bin_df["binade_shapes"] if r["shape_label"] == "qwen_tiled_14336x4096" and r["M"] == 32)
    bin_emb_m1 = next(r for r in bin_df["binade_shapes"] if r["shape_label"] == "qwen_embed_151936x896" and r["M"] == 1)
    bin_csprng = next(r for r in bin_df["binade_shapes"] if r["shape_label"] == "csprng_control_4096x4096" and r["M"] == 1)
    nf_tiled_m1 = next(r for r in nf12["shape_bench_mlx"] if r["shape_label"] == "qwen_tiled_14336x4096" and r["M"] == 1)
    nf_tiled_m32 = next(r for r in nf12["shape_bench_mlx"] if r["shape_label"] == "qwen_tiled_14336x4096" and r["M"] == 32)
    nf_emb_m1 = next(r for r in nf12["shape_bench_mlx"] if r["shape_label"] == "qwen_embed_151936x896" and r["M"] == 1)
    nf_csprng = next(r for r in nf12["shape_bench_mlx"] if r["shape_label"] == "csprng_control_4096x4096" and r["M"] == 1)

    lines.append(f"| Stock MLX BF16 | Baseline | Runnable (ref) | `16.00` bpw (`0.0%`) | ref (0b) | `16.00` | Qwen `{q_bin['modes']['bf16']['decode_tps']}` tok/s (`0.32.2`) / `{q_nf['bf16_decode_tps']}` (`0.32.4`) |")
    lines.append(f"| **Binade R4** (`0.1.4`) | Lossless exec | **Runnable (M5 Max)** | `{q_bin['r4_runtime_bpw_2d']:.3f}` R4 (`-{q_bin['r4_runtime_saved_pct']:.2f}%`) / `{q_bin['rice_disk_bpw_2d']:.3f}` Rice disk | **YES (0 diffs / 0 ULP, 2.43M logits)** | **`{bin_csprng['r4_bpw']:.2f}` R4 / `{bin_csprng['rice_bpw']:.2f}` Rice** | `tiled M=1`: `{bin_tiled_m1['speedup_vs_mlx_bf16']:.2f}×`, `embed M=1`: `{bin_emb_m1['speedup_vs_mlx_bf16']:.2f}×`, `M=32`: `{bin_tiled_m32['speedup_vs_mlx_bf16']:.2f}×`, Qwen `{q_bin['modes']['binade_r4']['decode_tps']}` tok/s |")
    lines.append(f"| **NF12** (`dphnAI/nf12`) | Lossless exec | **Runnable (M5 Max)** | `{q_nf['bpw_2d']:.3f}` (`-{q_nf['saved_pct_total']:.2f}%`) | **NO** (`bf16t`-exact `M<=16` only; SmolLM2 `top1=15/16`, `max_abs=8.61`) | **`{nf_csprng['bpw']:.2f}` (1.75× blowup)** | Ring `418 MB`: `{nf12['ring_buffer_mlx']['speedup']:.2f}×`, `embed M=1`: `{nf_emb_m1['speedup_vs_mlx_bf16']:.2f}×`, `tiled M=32`: `{nf_tiled_m32['speedup_vs_mlx_bf16']:.2f}×`, Qwen `{q_nf['nf12_decode_tps']}` tok/s (`{q_nf['decode_speedup_vs_bf16']:.2f}×`) |")
    lines.append(f"| **mlx-dfloat** (`0.2.2`) | Lossless Level-A | **Runnable (M5 Max)** | `{df_tiled['bpw']:.3f}` tiled (`-{df_tiled['saved_pct']:.2f}%`) | weights bit-exact (`rt=True`); no fused GEMV | N/A | Metal decode `{df_tiled['metal_decode_out_gbps']:.1f} GB/s` out; Level-A `M=1` **`{df_tiled['level_a_vs_bf16_x']:.2f}×`** |")
    lines.append(f"| MLX 8-bit (`g=64`) | **LOSSY** practical | Runnable (M5 Max) | `{q_bin['lossy_q8_bpw_2d']:.2f}` (`-46.9%`) | **LOSSY** (Qwen `top1={q_bin['modes']['lossy_q8']['prompt_logits_vs_bf16']['top1_agree']}`, SmolLM2 `0/32` greedy) | ~`8.5` | Qwen `{q_bin['modes']['lossy_q8']['decode_tps']}` tok/s (`{q_bin['modes']['lossy_q8']['decode_tps']/q_bin['modes']['bf16']['decode_tps']:.2f}×`) |")
    lines.append(f"| MLX 4-bit (`g=64`) | **LOSSY** practical | Runnable (M5 Max) | `{q_bin['lossy_q4_bpw_2d']:.2f}` (`-71.9%`) | **LOSSY** (Qwen `top1={q_bin['modes']['lossy_q4']['prompt_logits_vs_bf16']['top1_agree']}`, greedy `{q_bin['modes']['lossy_q4']['greedy_agree_vs_bf16']}`) | ~`4.5` | Qwen `{q_bin['modes']['lossy_q4']['decode_tps']}` tok/s (`{q_bin['modes']['lossy_q4']['decode_tps']/q_bin['modes']['bf16']['decode_tps']:.2f}×`) |")
    lines.append("")

    # Track 1
    lines.append("## 2. Track 1 — Storage & CPU Loading Competitors (Offline)")
    lines.append("")
    lines.append("### 2.1 Audit & Reproduction of `~/Downloads/Prism-Phase9-ZipNN.zip` (10 `holdout-v4` Files, `3,087,892,502 B`)")
    lines.append("")
    lines.append("- **Exact environment finding:** `zipnn==0.5.4` **fails to import under `torch==2.16.0`** (`AttributeError: module 'torch.jit' has no attribute 'script'`). Pinning `torch==2.10.0` (matching Phase 9 `requirements.txt`) restores clean execution.")
    lines.append("- **Input-mutation hazard reproduced:** Passing a caller buffer directly to `ZipNN(input_format='byte', bytearray_dtype=...).compress(src)` **overwrites caller bytes in place**: **`74.99%`** mutated on BF16 (`hf_qwen25_05b`), **`37.49%`** on FP32, and **`0.00%`** on FP16.")
    lines.append("- **Integrity mismatch disclosed:** Phase 9 Prism (`v7:auto`) included CRC32C; ZipNN & Zstd did not. Below we report ZipNN (a) raw in-place mutating, (b) non-mutating user-facing (protective copy INCLUDED inside encode timer), and (c) integrity-matched (+ `zlib.crc32` on encode & decode — note CRC32 != hardware CRC32C, disclosed explicitly).")
    lines.append("")
    lines.append("| Configuration (10 `holdout-v4` files, `threads=1`) | Output Bytes | Saved % | Enc MB/s | Dec MB/s | Notes |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for key, label, note in [
        ("ref_prism_v7_auto", "Prism `v7:auto` (`PTN\\x01`, Phase 9 CSV)", "Includes CRC32C; peak RSS 10.88 GB"),
        ("ref_rust_zstd3", "Rust `zstd:3` (Phase 9 CSV)", "No checksum; peak RSS 10.88 GB"),
        ("ref_phase9_zipnn", "ZipNN `0.5.4` (Phase 9 CSV)", "Copy excluded from timer; no checksum"),
        ("zipnn_repro_inplace_T1", "ZipNN `0.5.4` **in-place mutating** (repro)", "Mutates 74.99% BF16 / 37.49% FP32 caller bytes!"),
        ("zipnn_repro_copy_T1", "ZipNN `0.5.4` **non-mutating (+copy)** (repro)", "Copy included in encode timer; no checksum"),
        ("zipnn_repro_copy_crc32_T1", "ZipNN `0.5.4` **+copy + CRC32** (repro)", "Integrity-matched (`zlib.crc32`, not CRC32C)"),
    ]:
        r = storage["phase9_repro"][key]
        lines.append(f"| {label} | `{r['out_bytes']:,}` | `{r['saved_pct']:.3f}%` | `{r['enc_mbs']:.1f}` | `{r['dec_mbs']:.1f}` | {note} |")
    lines.append("")

    # Per-file ST/MT highlights (BF16 + FP16 + FP32 extra)
    lines.append("### 2.2 Storage Matrix — Zstd 1.6.0 (ST/MT), ZipNN 0.5.4 (ST/MT), OpenZL 0.3.0 (Official Float Graphs)")
    lines.append("")
    if storage.get("openzl_note"):
        lines.append(f"- **OpenZL 0.3.0 note:** {storage['openzl_note']}")
        lines.append("- **Apples-to-apples framing note (verifier #47):** OpenZL uses **8 MiB frames (64× coarser random access)** with no CRC32C (only `8B`/span descriptor), whereas `PLW\\x01 dense` (`656,783,788 B`, `33.53%`) charges `128 KiB` tile directories (`~213 KiB`), `64B` alignment padding (`~245 KiB`), and per-tile + full-file hardware CRC32C.")
        lines.append("")
    lines.append("| File | Codec | Out Bytes | Saved % | Enc MB/s | Dec MB/s |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    focus_files = [
        "hf_qwen25_05b.safetensors",
        "hf_smollm2_135m.safetensors",
        "hf_granite_embed_125m.safetensors",
        "hf_mxbai_embed_large.safetensors",
        "hf_gte_small.safetensors",
        "hf_pythia_70m.safetensors",
        "hf_t5_base.safetensors",
        "hf_bart_base.safetensors",
        "hf_gpt2.safetensors",
    ]
    z_by = {(r["file"], r["codec"]): r for r in storage["zstd"]}
    zn_by = {(r["file"], r["codec"]): r for r in storage["zipnn_matrix"]}
    oz_by = {(r["file"], r["codec"]): r for r in storage["openzl_matrix"] if "out_bytes" in r}
    for fn in focus_files:
        for cc in ["zstd:L1:T1", "zstd:L1:T16", "zstd:L3:T1", "zstd:L3:T8", "zstd:L3:T16", "zstd:L19:T1", "zstd:L19:T16"]:
            r = z_by.get((fn, cc))
            if r:
                lines.append(f"| `{fn}` | `{cc}` | `{r['out_bytes']:,}` | `{r['saved_pct']:.3f}%` | `{r['enc_mbs']:.1f}` | `{r['dec_mbs']:.1f}` |")
        for cc in ["zipnn:inplace_mutating:T1", "zipnn:copy_nonmutating:T1", "zipnn:copy_nonmutating:T8", "zipnn:copy_nonmutating:T16", "zipnn:copy_plus_crc32:T16"]:
            r = zn_by.get((fn, cc))
            if r:
                lines.append(f"| `{fn}` | `{cc}` | `{r['out_bytes']:,}` | `{r['saved_pct']:.3f}%` | `{r['enc_mbs']:.1f}` | `{r['dec_mbs']:.1f}` |")
        for (f2, cc), r in oz_by.items():
            if f2 == fn:
                lines.append(f"| `{fn}` | `{cc}` | `{r['out_bytes']:,}` | `{r['saved_pct']:.3f}%` | `{r['enc_mbs']:.1f}` | `{r['dec_mbs']:.1f}` |")
    lines.append("")

    # Raw safetensors mmap summary
    lines.append("### 2.3 Raw Safetensors (mmap / `safe_open` / `os.pread` Warm Baseline)")
    lines.append("")
    lines.append("| File | Size (MB) | `safe_open` (ms) | Largest Tensor | Largest `pread` MB/s | Small Slice (ms) | Warm `read_bytes` MB/s |")
    lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in storage["raw_safetensors"]:
        lines.append(f"| `{r['file']}` | `{r['raw_bytes']/1e6:.1f}` | `{r['safe_open_ms']:.3f}` | `{r['largest_tensor']}` (`{r['largest_bytes']/1e6:.1f}` MB) | `{r['largest_pread_mbs']:.1f}` | `{r['small_slice_ms']:.4f}` | `{r['warm_read_bytes_mbs']:.1f}` |")
    lines.append("")

    # Track 2 detailed
    lines.append("## 3. Track 2 — Apple Silicon Compressed-Inference Competitors (M5 Max `applegpu_g17s`)")
    lines.append("")
    lines.append("### 3.1 `binade==0.1.4` (`mlx==0.32.2`)")
    lines.append(f"- Detected arch: `binade._device() = {bin_df['env']['binade_device']}`. Dispatch flags: `use_matvec = {bin_df['env']['binade_use_matvec_g17']}`, `use_wide = {bin_df['env']['binade_use_wide_M4_g17']}`, **`use_mma = {bin_df['env']['binade_use_mma_M32_g17']}`** (fused GEMM disabled on gen 17 M5 Max -> rebuild+matmul for `M>=8`!).")
    lines.append("- **Exactness surprise:** Even though Binade's README only claims M3/M4 verified for GEMM, ALL shapes (including `CSPRNG 4096×4096`), **all 2,430,976 Qwen2.5-0.5B logits**, and **all 786,432 SmolLM2-135M logits** matched stock MLX `0.32.2` BF16 with **`0` bit diffs / `0` ULP**!")
    lines.append(f"- **Granite-Embed-125M**: Rice `{bin_df['granite_embed_125m_binade']['rice_bpw']:.4f}` bpw, R4 `{bin_df['granite_embed_125m_binade']['r4_bpw']:.4f}` bpw (`rt_exact={bin_df['granite_embed_125m_binade']['rice_rt_exact']}`).")
    lines.append(f"- **SmolLM2-135M**: Rice `{s_bin['rice_disk_bpw_2d']:.4f}` bpw (`-{s_bin['rice_disk_saved_pct']:.2f}%`), R4 `{s_bin['r4_runtime_bpw_2d']:.4f}` bpw (`-{s_bin['r4_runtime_saved_pct']:.2f}%`; higher due to `576 % 128 = 64` row padding!).")
    lines.append("")
    lines.append("| Shape | M | Route | Rice bpw | R4 bpw | Bit Diffs vs MLX | MLX µs | Binade µs | Speedup |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in bin_df["binade_shapes"]:
        lines.append(f"| `{r['shape_label']}` | `{r['M']}` | `{r['route']}` | `{r['rice_bpw']:.3f}` | `{r['r4_bpw']:.3f}` | `{r['vs_mlx_bf16']['bit_diffs']}` | `{r['mlx_bf16_us']:.1f}` | `{r['binade_r4_us']:.1f}` | `{r['speedup_vs_mlx_bf16']:.2f}×` |")
    lines.append("")

    lines.append("### 3.2 `dphnAI/nf12` (`nf12==1.1.0` repo, `mlx==0.32.4`, `nanobind==3.1.0`, `torch==2.10.0`)")
    lines.append("- Built natively with `xcrun metal` + `cmake/Metal.cmake` (both `nf12_metallib`, `libnf12_mps.dylib`, and MLX `_mlx_ext` compiled cleanly).")
    lines.append("- **NOTE on ULP metric:** `nf12_results.json` originally ran before the monotonic BF16 ULP patch (`abs(r_u - c_u)` inflates `+0.0` vs `-0.0` by `32768`); SmolLM2-135M was re-verified with monotonic signed-magnitude ULP (`max_ulp=32559` confirmed genuine sign-flip outlier drift, NOT `-0.0` inflation — `embed` is `0` diffs, drift starts at L0 `max_abs=0.25`, amplifies through **L11 activation outliers `max_abs=832.0`**, producing final logit `max_abs=8.6094` vs ref max `28.25`, flipping `top1` on `15/16`!).")
    lines.append("- **NOTE on memory:** `nf12_results.json` and `binade_dfloat_results.json` held raw BF16 alongside compressed weights during comparative validation; compare standalone weight byte counts (`total_bytes`) rather than `peak_mlx_bytes_confounded`.")
    lines.append(f"- **Ring `48×(4864×896) = 418.4 MB`**: BF16 `{nf12['ring_buffer_mlx']['bf16_sweep_ms']:.3f}` ms vs NF12 **`{nf12['ring_buffer_mlx']['nf12_sweep_ms']:.3f}` ms (`{nf12['ring_buffer_mlx']['speedup']:.2f}×`)**.")
    lines.append(f"- **SmolLM2-135M**: `{s_nf['bpw_2d']:.4f}` bpw (`-{s_nf['saved_pct_total']:.2f}%`), `top1={s_nf['prompt_logits_vs_mlx_bf16']['top1_agree']}/{s_nf['prompt_logits_vs_mlx_bf16']['top1_total']}`, `max_abs={s_nf['prompt_logits_vs_mlx_bf16']['max_abs_diff']:.4f}`, `{s_nf['nf12_decode_tps']}` vs `{s_nf['bf16_decode_tps']}` tok/s (`{s_nf['decode_speedup_vs_bf16']:.2f}×`).")
    lines.append("")
    lines.append("| Shape (MLX) | M | bpw | Escapes | `== bf16t` | MLX µs | NF12 µs | vs MLX |")
    lines.append("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in nf12["shape_bench_mlx"]:
        lines.append(f"| `{r['shape_label']}` | `{r['M']}` | `{r['bpw']:.3f}` | `{r['escapes']}` | `{r['nf12_eq_bf16t_bit_exact']}` | `{r['mlx_bf16_us']:.1f}` | `{r['nf12_us']:.1f}` | `{r['speedup_vs_mlx_bf16']:.2f}×` |")
    lines.append("")
    lines.append("| Shape (PyTorch MPS) | M | bpw | `== bf16t` | Torch BF16 µs | NF12 µs | vs Torch |")
    lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in nf12["shape_bench_mps"]:
        lines.append(f"| `{r['shape_label']}` | `{r['M']}` | `{r['bpw']:.3f}` | `{r['nf12_eq_bf16t']}` | `{r['torch_bf16_us']:.1f}` | `{r['nf12_us']:.1f}` | `{r['speedup_vs_torch_bf16']:.2f}×` |")
    lines.append("")

    lines.append("### 3.3 `mlx-dfloat==0.2.2` (DFloat11 Level-A Decode-Only)")
    lines.append(f"- Packaged Qwen3-4B layer0 canary `selftest()`: **`{bin_df['mlx_dfloat_canary']['selftest']['ok']}`** (`6/6` checks across `staged`, `direct`, `reference`).")
    lines.append("- Note: `mlx-dfloat` ships **no encoder and no fused GEMV/GEMM**. We wrote a faithful canonical Huffman + hierarchical 256-entry LUT + 5-bit gap encoder verified bit-exact by `mlx_dfloat.decode.check(res)` on real Qwen2.5-0.5B weights:")
    lines.append("")
    lines.append("| Shape | DF11 bpw | Saved % | Bit-Exact | Metal Decode µs | Out GB/s | Level-A dec+matmul µs | MLX BF16 µs | vs BF16 |")
    lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in bin_df["mlx_dfloat_real_qwen"]:
        lines.append(f"| `{r['shape_label']}` | `{r['bpw']:.3f}` | `{r['saved_pct']:.2f}%` | `{r['roundtrip_bit_exact']}` | `{r['metal_decode_us']:.1f}` | `{r['metal_decode_out_gbps']:.1f}` | `{r['level_a_dec_matmul_M1_us']:.1f}` | `{r['mlx_bf16_M1_us']:.1f}` | **`{r['level_a_vs_bf16_x']:.2f}×`** |")
    lines.append("")

    lines.append("## 4. Recent Frontier Survey (Primary Sources & Hardware Classification)")
    lines.append("")
    lines.append("> **Strict honesty rule:** Never claim a win on M5 Max over any rival classified as **Hardware-incompatible** or **Paper-only**.")
    lines.append("")
    lines.append("| System | Classification | Source / License | Format & Hardware | Key Verified Notes |")
    lines.append("| --- | --- | --- | --- | --- |")
    for s in survey:
        lines.append(f"| **{s['name']}** | {s['classification']} | {s['source']} (`{s['license']}`) | {s['format']} — {s['hardware']} | {s['notes']} |")
    lines.append("")

    (OUT_DIR / "frontier_report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR / 'competitors_results.json'} and {OUT_DIR / 'frontier_report.md'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
