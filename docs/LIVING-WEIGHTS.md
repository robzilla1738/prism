# Prism Living Weights: moonshot directive

Copy everything below the line into a coding agent, or a team of them, with access to `robzilla1738/prism`. The targets are research ambitions. The repository's measurements are the starting point, and nothing in this document counts as evidence.

---

## The mission

Make it normal for a neural network's weights to never exist uncompressed anywhere: not in a training checkpoint, not on a hub, not on disk, not in RAM, not in GPU memory. From the first checkpoint to the last inference, the only full-width copy of any weight is the one a kernel is consuming right now, and nothing the user cares about gets slower.

Prism has been a general-purpose compressor chasing Zstandard. That chase is paused. You are building the storage and memory layer for model weights, and the general codec is now an engine underneath it.

Aim for the version of this that changes how models are stored and run, and treat every assumption in current practice as a hypothesis: that weights must be inflated to be used, that decoding must cost throughput, that mantissa bits are noise, that a checkpoint is a standalone file, that a fine-tune is a separate model, that lossless and quantized are different worlds. The only things you may not bend are information theory, bit-exactness, and honesty about what you measured.

## Why this target

On sealed holdouts, model weights are the one place Prism wins on every axis. Everywhere else the median file is a tie with `zstd:3`. Twelve phases of general-purpose work bought tenths of a percent; the tensor path bought double digits on unseen models.

The value of a saved byte rises through a model's life. Disk is cheap, bandwidth costs more, RAM costs more again, and accelerator memory is the scarcest resource in computing right now. A smaller download is a convenience. A model that runs, bit-identical, on hardware it otherwise would not fit is a result people will repeat to each other. Aim at the expensive end.

## What you are starting from

Verify each of these before relying on it.

In the repository:

- `crates/prism-lzx/src/v7/tensor.rs` is a pure safe-Rust lossless codec for `bf16`, `fp16`, `fp32`, `fp64`, `.safetensors` and `.npy`. It splits each dtype into byte planes so the exponent sits alone, then codes each plane independently as constant, raw, tANS, 8-lane Huffman or palette. It works in fixed chunks (512 KiB for 16-bit, 256 KiB for 32- and 64-bit) with a streaming per-chunk callback.
- Sealed `holdout-v6`, six unseen models, 2.63 GiB: 18% smaller than `zstd:3`, about 3× its encode speed and 2.5× its decode speed, on an Apple M5 Max. Output is bit-identical across seven server CPU generations in project CI.
- `holdout-v7` is sealed and contains seven models. Do not read it until a frozen candidate exists.
- There is no GPU code, no per-tensor random access API, no inference-runtime integration, and no comparison against any tensor-specific compressor. Peak memory on large tensors is several times the raw size. These are the gaps.
- The workspace has no external crates and the tensor module forbids `unsafe`.

Outside the repository, from recollection that you must replace with primary sources:

- Quantization is the incumbent. A 4-bit model is already compressed for life and computed on directly, at roughly a quarter of the size, with a quality cost most users accept. Any lossless story has to say what it offers the person who would otherwise quantize.
- Lossless tensor compression has prior art. Read and reproduce at least: ZipNN, DFloat11, Huff-LLM, Meta's OpenZL, Meta's DietGPU, NVIDIA nvCOMP, and Hugging Face's Xet chunk deduplication. DFloat11 in particular is reported to keep 16-bit weights compressed in GPU memory at about 70% of original size with identical outputs. Assume the obvious version of this idea has been done and find out exactly where it stops.
- The known lossless ceiling comes from exponent bits. Trained-weight mantissas look close to random under simple models. Nobody has shown they are random under every model.

Read the accelerator vendors' current documentation before writing any GPU code. Do not write GPU kernels from memory.

## The life of a model, and the target at each stage

Treat these as one system with one format. A win at one stage that forces inflation at the next is not a win.

1. **Training.** Checkpoints are enormous, written constantly, and never quantized. Target: writing a compressed checkpoint finishes sooner than writing the raw one to the same storage, because fewer bytes reach the disk. Include optimizer state, which has different statistics from weights. Explore coding each checkpoint against the previous one.
2. **Publishing and transfer.** Target: a fine-tune, a merge or a new revision costs only what is new relative to its parent. Measure what a lossless delta against the base model actually saves, for full fine-tunes, adapters merged into weights, and successive checkpoints. Make transfers resumable and addressable per tensor.
3. **At rest.** Target: within 1% of the best empirical entropy bound you can establish for each dtype, at decode speeds above what storage can deliver.
4. **Loading.** Target: time from cold process start to first token is shorter than loading the raw file from the same disk. Memory-map the compressed file and decode on demand.
5. **Residing in memory.** Target: resident weight memory is the compressed size plus a bounded working set no larger than the largest single layer. This holds in RAM and in accelerator memory.
6. **Executing.** Target: decode is fused into the consuming kernel so a layer's full-width form lives only in cache or in a transient buffer. Throughput at batch size 1 is at least 97% of the uncompressed baseline. Then test the stronger hypothesis: where inference is limited by memory bandwidth, reading fewer bytes and decoding them in cache can be faster than reading the raw weights. Prove or kill that with measurements.
7. **Evolving.** Target: fine-tuning, merging, quantizing and converting read from and write to the compressed form without ever holding the whole model inflated.
8. **Families and archives.** Target: storing a base model plus N descendants costs close to the base plus the true information in each descendant.

## Go past the known ceiling

These are open questions. A real answer to any one of them is a publishable result, including a rigorous negative.

- **Is there structure in the mantissas?** Measure entropy under progressively richer models: per row and column, conditioned on the exponent, conditioned on neighbouring weights, across layers of the same type, across attention heads, against the base model, against the previous checkpoint. Establish a bound, then publish the gap between the bound and what the codec achieves.
- **Can quantized models be compressed further, losslessly?** Quantized formats are what people actually run. If 4-bit indices carry measurably fewer than 4 bits of entropy, a lossless layer over GGUF and MLX files reaches far more users than one over 16-bit weights. Measure this early.
- **Can anything be computed without decoding?** Entropy-coded bits cannot be multiplied. Fixed-width codes can. Where a tensor's values come from a small set, a kernel can operate on the codes through a lookup table and stay exact. Find every case where execution on the coded form is exact, and build it.
- **What is the right block structure for hardware?** Independently decodable fixed-size blocks, interleaved streams sized for SIMD and GPU lanes, alignment that matches kernel tile sizes, an index that makes any tensor slice addressable in constant time. Design the format for the decoder that will run inside a matmul, then check the ratio cost.
- **Does the decode order match the compute order?** If a kernel consumes weights in a known order, the stream can be laid out in that order and decoded with no intermediate buffer at all.

Anything that changes the model's outputs, such as compression-aware training or new quantization schemes, is a separate track. Label it as lossy every time it appears and never mix its numbers with lossless claims.

## Workstreams

Run these in parallel where you can. Each one owns its measurements and its failures.

- **Bounds.** Entropy measurement across dtypes, architectures and sizes. Owns the question "how much is theoretically there?"
- **Format.** A versioned successor to `PTN\x01` with per-tensor and per-block random access, checksums, alignment, memory-mapping, parallel decode, bounded-memory encode and a frozen specification with conformance vectors. Keep `PTN\x01` readable.
- **CPU runtime.** A safetensors-compatible lazy loader first, then compressed-in-memory inference in at least one widely used runtime. The pure safe-Rust decoder stays as the reference every optimized path is tested against.
- **Accelerator runtime.** Decode on the GPU, then decode fused with the consuming kernel. Metal is available on the project's benchmark machine. CUDA work needs hardware the project may not have; if it is missing, say so and stop that track instead of simulating results. Accelerator code lives in its own crate behind a feature flag so the core keeps its no-`unsafe`, no-dependency guarantee.
- **Training.** Checkpoint and optimizer-state compression, checkpoint-to-checkpoint deltas, integration with a real training loop.
- **Families.** Deltas against base models, deduplication across descendants, per-tensor addressable transfer.
- **Competitors.** Build every rival from its own instructions at its best settings, on the same hardware. Owns the question "where exactly do they stop?"
- **Red team.** Tries to break every claim: leakage, unfair baselines, cherry-picked models, hidden inflation, timing that excludes real costs. Has a veto over any published number.

## Order of proof

Each gate has a kill condition. Passing a gate means the next one is worth its cost. Failing one means write up why and redirect.

- **Gate 0, the truth.** On at least 50 widely used models across dtypes, sizes and architectures, pinned by revision hash: Prism against every competitor above, plus the entropy bounds and the quantized-index measurement. If a rival already beats Prism on ratio and speed with no path to close the gap, say so plainly and move the effort to the stages they do not cover.
- **Gate 1, lazy loading.** Time to first token and peak memory from a compressed file against raw safetensors on the same disk.
- **Gate 2, compressed in RAM.** CPU inference with weights resident only in compressed form. Report tokens per second, peak memory, and bit-identical logits.
- **Gate 3, compressed in accelerator memory.** The same on a GPU, then with decode fused into the kernel.
- **Gate 4, the whole life.** One model taken from training checkpoint through publication, loading, inference and a fine-tune without one full inflation, with every stage measured.

## Evidence rules

The standards in [`MOONSHOT.md`](MOONSHOT.md) sections 7 and 8 apply in full. In addition:

- Correctness means bit-identical weights after round trip and bit-identical logits against the uncompressed model on the same hardware and kernel. Anything less is reported as lossy.
- Pin every model by repository, revision hash, file hash and licence. Split the corpus by model family, dtype and release date. Seal a holdout of models before tuning and evaluate it once with a frozen candidate. A holdout that has been inspected becomes development data permanently.
- Never identify a model by name, hash or memorized content. No per-model tuning, no shared dictionaries that are not counted in the size, no base model assumed present unless the comparison says so and every competitor gets the same.
- Time everything the user would wait for: index reads, table builds, first-touch decode, allocation, transfer to the accelerator. Report peak memory from the operating system, not from the allocator.
- Report batch size 1 and large batches separately, short and long contexts separately, and every model where Prism loses.
- Project-run results are project-run results. Only a repeat by someone outside the project counts as independent.
- Record every experiment in [`RESEARCH-JOURNAL.md`](RESEARCH-JOURNAL.md) and every failure in [`FAILED-EXPERIMENTS.md`](FAILED-EXPERIMENTS.md) with the hypothesis, the predicted gain and the result that falsified it.

## Boundaries

- Work only on this directive. Vault, Drive, Search, the archive format and the general-purpose benchmark receive bug fixes only.
- Do not release, announce, publish packages, open issues on other projects or contact anyone outside the project without the owner's approval.
- Respect model licences. Do not redistribute weights; publish manifests and hashes.
- Never weaken an integrity check, a resource limit or a competitor to improve a number.
- Do not add hand-written cryptography.

## Keep going

Work in bounded experiments with durable checkpoints, and continue while a useful step remains. Commit small and tested. When you are stopped by a session limit or a real blocker, leave the last verified commit, the exact command to resume, the open hypotheses and the unresolved failures. Do not describe work as continuing after you have stopped, and do not report a result you did not measure.

At every checkpoint, deliver five things: the strongest one-sentence headline the evidence supports, the strongest counterexample to it, a linked scorecard, one command that reproduces the headline from a clean checkout, and the experiment most likely to overturn it.
