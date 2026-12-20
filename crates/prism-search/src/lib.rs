#![forbid(unsafe_code)]

//! Prism Search: general-purpose, lossless, natively searchable compressed information platform.
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, zero external crate dependencies.

pub mod compute;
pub mod docs_format;
pub mod fm_index;
pub mod grammar_search;
pub mod retrieval;
pub mod vault_search;
