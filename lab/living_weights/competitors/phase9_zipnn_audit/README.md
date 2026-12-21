# Prism vs ZipNN vs Zstandard on 10 complete Safetensors files

This exploratory retest uses the 10 ML inputs from Prism holdout-v4, now public benchmark data. It is not a fresh holdout. No model contents are included. The pinned URLs, original licenses, byte lengths and SHA-256 hashes are in tensors.tsv.

## Protocol

Apple M5 Max, macOS, single-thread settings, 1 warmup + 3 timed repeats. Input already in RAM. Throughput in decimal MB/s is the total original bytes divided by the sum of per-file median wall times. Out-of-band setup and verification are untimed. The two harnesses ran sequentially on a shared machine, with different language bindings, allocation patterns, and integrity guarantees. Use timings as directional. No GPU, model execution, network or disk loading times are measured.

- ZipNN 0.5.4, Python 3.14.11, public byte API in AUTO mode, threads=1. It receives the dominant floating-point dtype from each header before timing. The full original file is compressed in one call, including metadata and minor integer tensors. This tests file storage, not the layer-wise plugin. Source files are only read. An initial attempt compared the output against an input buffer modified during encoding. A separate 1 MiB check confirmed that decoded bytes matched the original SHA-256 and the passed buffer changed. This script uses a fresh disposable buffer per call (copy excluded from timing), verifies against untouched original bytes on every round and checks the input hash against the manifest. Round 0 is warmup.
- Prism v7:auto and Zstandard 3, Rust inmem_bench_p9 from phase9-checkpoint (8928447), libraries recorded in prism.log. The two codecs run in shuffled order. The harness compares every decompression with the original, checks stable sizes, and reports per-file median and IQR. Prism includes CRC32C. No extra checksum was added to ZipNN or Zstd.
- The bulk of 8 files uses FP32, one uses BF16 and one FP16. This is a comparison of those files with these settings only. No ranking of fastest implementations is implied.

## Recompute from included CSVs

Run `python3 summary.py` from this directory. Each aggregate line gives codec, compressed bytes, percent saved vs original, encode MB/s, decode MB/s.

## Repeat locally

With the original Phase 9 build and inputs available in a local Prism checkout, set REPO to the absolute checkout path, create an isolated Python 3.14 environment in .venv and install requirements.txt, then run `bash run.sh` from a fresh copy of this directory. This overwrites the CSV outputs in that copy. Use a compatible macOS arm64 system for these package versions. If starting from a clean checkout of 8928447, use the project's lab/realworld/v7_bench/build_inmem.sh --mt with its build dependencies and set PRISM_BENCH to the resulting absolute executable path. Set DATA_DIR to a directory containing the original files from tensors.tsv with the listed filenames. The included code never downloads models. See https://github.com/robzilla1738/prism/tree/8928447/lab/realworld/v7_bench and https://github.com/zipnn/zipnn.
