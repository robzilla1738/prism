# `prism-ffi`

C ABI (`libprism_ffi`) for embedding Prism (`.pzm`) archives in
C, C++, Python, .NET, Go, or any language with a C FFI.

The [C header](include/prism.h) covers [v1 archives through format 1.2](../../SPEC.md)
**and** the single-stream [`PZS\x07` C ABI](src/v7.rs) (`PRISM_V7_ABI_VERSION = 1`,
see also [`bindings/`](../../bindings/README.md)). Use `prism_pack_path` to
create a `.pzm` archive and `prism_open_file` or `prism_open_memory` to read
one. The Python example uses the same ABI. `prism_ffi_version()` reports the
Cargo package version (`1.1.0`). The ABI has no functions for Vault snapshots
or legacy `PZS\x01–v6` streams.

- Zero external (non-workspace) dependencies (depends only on `prism-isa`,
  `prism-vm`, `prism-archive`, and `prism-lzx`).
- `#![deny(unsafe_op_in_unsafe_fn)]`: all `unsafe` code is confined to thin FFI
  boundary validation wrappers.
- Status-returning functions catch unwinding Rust panics via `std::panic::catch_unwind` and
  report diagnostics through the thread-local `prism_last_error()` buffer.

## Build

```bash
cargo build --release --offline -p prism-ffi
```

The build writes libraries under `target/release/`. The C header lives in the source tree.

- `libprism_ffi.so` on Linux or `libprism_ffi.dylib` on macOS (`cdylib`)
- `libprism_ffi.a` (static library, `staticlib`)
- Header: `crates/prism-ffi/include/prism.h` (C99 & C++ compatible)

## C usage

Compile and run the included C99 smoke test:

```bash
cc -std=c99 -Wall -Wextra -Werror \
  -Icrates/prism-ffi/include \
  crates/prism-ffi/tests/c_smoke.c \
  -Ltarget/release -lprism_ffi \
  -Wl,-rpath,$PWD/target/release \
  -o /tmp/prism_c_smoke && /tmp/prism_c_smoke
```

## Python usage

Run the zero-dependency `ctypes` wrapper demo against `samples/demo_showcase.pzm`:

```bash
python3 crates/prism-ffi/examples/prism_py.py
```

Set `PRISM_FFI_LIB=/path/to/libprism_ffi.so` to override library discovery.

## Memory ownership rules

- **`PrismArchive *`**: created by `prism_open_file` or `prism_open_memory`;
  always release with `prism_close(handle)`. Passing `NULL` is a safe no-op.
  `prism_open_memory` copies the caller's byte slice into the handle so the
  input buffer can be freed immediately after open returns.
- **`PrismBuffer`**: populated by `prism_inspect_json`, `prism_extract_file`,
  `prism_extract_by_path`, and `prism_read_range`. Always release with
  `prism_buf_free(&buf)`, which frees the backing allocation and zeroes the
  struct (`{ NULL, 0, 0 }`). Passing `NULL` or the same zeroed struct is safe.
  Never free a copy of a buffer that has already been released.
  Empty outputs are normalized to `{ NULL, 0, 0 }`. Buffer bytes are NOT
  guaranteed to be NUL-terminated.
- **`prism_ffi_version()`**: returns a static NUL-terminated UTF-8 string; do
  not free.
- **`prism_last_error()`**: returns a thread-local NUL-terminated UTF-8 string
  valid until the next `prism_*` call on the same thread; do not free.

## ABI stability notes

- `PrismLimits` uses nine consecutive `uint64_t` fields (72 bytes total, zero
  implicit padding). Initialize via `prism_default_limits(&limits)` before
  tightening fields.
- `PrismBuffer` contains `{ uint8_t *data; size_t len; size_t cap; }`.
- Status codes (`int32_t`): `PRISM_OK` (0), `PRISM_ERR_ARG` (1),
  `PRISM_ERR_IO` (2), `PRISM_ERR_CORRUPT` (3), `PRISM_ERR_AUTH` (4),
  `PRISM_ERR_LIMIT` (5), `PRISM_ERR_RANGE_UNSUPPORTED` (6),
  `PRISM_ERR_NOT_FOUND` (7), `PRISM_ERR_PANIC` (8).
- Range modes (`uint32_t`): `PRISM_RANGE_PARTIAL` (1),
  `PRISM_RANGE_FULL_RECONSTRUCTION` (2).
- Pack profiles (`uint32_t`): `PRISM_PROFILE_FAST` (0),
  `PRISM_PROFILE_BALANCED` (1), `PRISM_PROFILE_DENSE` (2),
  `PRISM_PROFILE_SEEKABLE` (3).
- Exported symbol names all use the `prism_` prefix.
