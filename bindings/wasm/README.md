# Prism PZS v7 — WebAssembly (`wasm32-unknown-unknown`) Portability Notes

## Local Toolchain Check (2026-12-20)

- Installed toolchain: `1.100.0-aarch64-apple-darwin` (via `~/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin`; `rustup` binary not on PATH).
- Installed `rustlib` target(s): `aarch64-apple-darwin` **only**.
- `wasm32-unknown-unknown` stdlib is **not installed** in this environment, so a real `cargo build --target wasm32-unknown-unknown` was **not** executed here.

## Portability Audit of `prism-lzx` (Pure Rust, Zero External Crates)

| Check | Status | Details |
|---|---|---|
| External crates | Clean | `crates/prism-lzx/Cargo.toml` has zero dependencies |
| `std::fs` / `std::net` / `std::process` / `std::time` | Clean | 0 occurrences in `crates/prism-lzx/src/` |
| `target_arch` SIMD guards | Clean | `aarch64` / `x86_64` paths are gated with `#[cfg(target_arch = ...)]` and portable scalar fallbacks (`checksum.rs`, `fast.rs`) |
| `std::thread::scope` | **Single-thread only on WASM** | 6 sites: `v7/bwt_cm.rs:1057,2798`, `v7/router.rs:252,336`, `dec.rs:241`, `enc.rs:103` |

### Action Needed Before Shipping `PZS\x07` Inside `prism-wasm`

1. Install the target on a build host with `rustup`:
   ```bash
   rustup target add wasm32-unknown-unknown
   cargo check --release --offline -p prism-lzx --target wasm32-unknown-unknown
   ```
2. On `wasm32-unknown-unknown`, `std::thread::scope` compiles against `std` but **panics at runtime if `spawn` is called**. Ensure WASM callers use single-threaded entry points (`compress`, `decompress_limited`) or gate `thread::scope` behind `#[cfg(not(target_arch = "wasm32"))]` (requested via `@core-arch` / `@v7-web-bwt` when ready).
3. Existing `.pzm` archive WASM decoder lives in [`crates/prism-wasm/`](../../crates/prism-wasm/) (tested via `MATRIX_WASM=1 node web/test_matrix.mjs` on unencrypted `.pzm` formats 1.0–1.2, formula tags `0..=7`; no `Spliced` or `PZS` stream support). Extending `prism-wasm` to decode `PZS\x07` frames follows the same `SESSION` arena pattern using `prism_lzx::v7::decompress_limited`.
