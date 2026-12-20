# Prism PZS v7 — `lzbench` Integration Adapter

Submission-ready adapter exposing Prism's single-stream `PZS\x07` codec
(with embedded Castagnoli CRC32C verification enabled by default) to
[`lzbench`](https://github.com/inikep/lzbench). **Not published externally.**

## 1. Build `libprism_ffi`

From the Prism repository root:

```bash
cargo build --release --offline -p prism-ffi
```

Artifacts:
- `target/release/libprism_ffi.a` (static link recommended for `lzbench`)
- `crates/prism-ffi/include/prism.h`

## 2. Copy Adapter Into `lzbench`

Copy these files into `<lzbench>/prism_v7/`:
- `bindings/lzbench/prism_v7_lzbench.h`
- `bindings/lzbench/prism_v7_lzbench.c`
- `crates/prism-ffi/include/prism.h`

Register the codec in `<lzbench>/_lzbench/compressors.cpp`:

```cpp
#include "prism_v7/prism_v7_lzbench.h"

// Inside comp_desc[] (levels 1..22; 3 = fast auto, 8 = dense, 9 = ultra):
{ "prism_v7", "7.0.0", 1, 9, 0,
  prism_v7_lzbench_compress, prism_v7_lzbench_decompress,
  prism_v7_lzbench_max_compressed_size, NULL, NULL, 0, 0, 0, 0 },
```

Link `libprism_ffi.a` in `<lzbench>/Makefile` (plus `-lpthread -ldl -lm` on Linux):

```makefile
OBJS += prism_v7/prism_v7_lzbench.o
LDFLAGS += /path/to/prism/target/release/libprism_ffi.a
```

## 3. Fair Benchmarking Notes

- `prism_v7` is **single-threaded**, **zero-dictionary**, and **computes/verifies CRC32C on every frame** (note when comparing against codecs that disable checksums).
- Suggested comparison command:
  ```bash
  ./lzbench -eprism_v7,3,8,9/zstd,3,19,22/brotli,5,11/lz4,1 <corpus_file>
  ```
- Remember to record CPU model, OS, `rustc --version`, `git rev-parse HEAD`, and competitor versions alongside raw output.
