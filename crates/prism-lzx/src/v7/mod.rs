//! Prism PZS v7 (`PZS\x07`) next-generation single-stream codec engine.
//!
//! Preserves PZS v1–v6 untouched behind explicit version magic `b"PZS\x07"`.
//! Pure Rust, zero external crates.

pub mod audio;
pub mod bcj;
pub mod bwt_cm;
pub mod checksum;
pub mod cm_max;
pub mod col_entropy;
pub mod dense;
pub mod entropy;
pub mod fast;
pub mod frame;
pub mod grammar;
pub mod match_finder;
pub mod numeric_vec;
pub mod query;
pub mod raster_v2;
pub mod records;
pub mod router;
pub mod table_v2;
pub mod tensor;
pub mod text_v2;

pub use checksum::{crc32c, crc32c_portable, Crc32cHasher};
pub use entropy::{
    decode_ans_stream, decode_ans_stream_ctx, encode_ans_stream, encode_ans_stream_ctx,
};
#[allow(unused_imports)]
pub use frame::{
    decompress_into, decompress_limited, FrameFlags, TransformId, V7Decoder, V7Encoder, V7Options,
    MAGIC,
};
#[allow(unused_imports)]
pub use router::{compress, compress_mt, compress_with_mode, decompress, decompress_mt, Mode, RouteDecision};
