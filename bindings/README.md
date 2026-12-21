# Prism Adoption & Interoperability Bindings

All bindings talk to `libprism_ffi` (`crates/prism-ffi/`), which has **zero external Rust crate dependencies** and exposes both the `.pzm` archive C ABI and the single-stream `PZS\x07` C ABI (`PRISM_V7_ABI_VERSION == 1`).

| Directory | Contents | Build / Test |
|---|---|---|
| [`c/`](c/) | `prism.h` (lockstep copy of `crates/prism-ffi/include/prism.h`) + `v7_smoke.c` | `cc -std=c99 -Wall -Wextra -Werror -Ibindings/c bindings/c/v7_smoke.c -Ltarget/release -lprism_ffi -Wl,-rpath,$PWD/target/release` |
| [`python/`](python/) | Zero-dependency `ctypes` wrapper (`prism_py.py`) for one-shot + streaming PZS v7 | `python3 bindings/python/prism_py.py` |
| [`go/`](go/) | `cgo` wrapper (`prism.go`, `prism_test.go`, `go.mod`) | `cd bindings/go && go test -v ./...` |
| [`lzbench/`](lzbench/) | Submission-ready `lzbench` adapter + instructions (not published externally) | See [`lzbench/README.md`](lzbench/README.md) |
| [`wasm/`](wasm/) | `wasm32-unknown-unknown` target check & `prism-lzx` portability audit | See [`wasm/README.md`](wasm/README.md) |

Build the shared and static libraries first:

```bash
cargo build --release --offline -p prism-ffi
```

Set `PRISM_FFI_LIB` when running Python against a custom target directory (e.g. `target/release/libprism_ffi.dylib` or `<custom-target>/release/libprism_ffi.dylib`).
