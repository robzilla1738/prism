/*
 * prism.h - Stable minimal C99 / C++ ABI header for libprism_ffi (Prism .pzm).
 *
 * ABI stability notes:
 *   - All structs use fixed-width integer types (or size_t for slice lengths)
 *     and explicit field ordering with zero hidden padding on LP64/LLP64.
 *   - PrismLimits has size 72 bytes (9 x uint64_t).
 *   - PrismBuffer has size 3 x sizeof(void*) (24 bytes on 64-bit targets).
 *   - Opaque PrismArchive handles are owned by the library and released with
 *     prism_close().
 *   - Buffers populated by prism_* calls are owned by the caller and MUST be
 *     released with prism_buf_free(). They are NOT guaranteed to be NUL-terminated.
 *   - Every function catches Rust panics internally; panics never unwind across
 *     the extern "C" boundary (returning PRISM_ERR_PANIC instead).
 *   - Strings passed in must be valid NUL-terminated UTF-8.
 */

#ifndef PRISM_H
#define PRISM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by prism_* functions (int32_t). */
typedef enum PrismStatus {
    PRISM_OK = 0,
    PRISM_ERR_ARG = 1,
    PRISM_ERR_IO = 2,
    PRISM_ERR_CORRUPT = 3,
    PRISM_ERR_AUTH = 4,
    PRISM_ERR_LIMIT = 5,
    PRISM_ERR_RANGE_UNSUPPORTED = 6,
    PRISM_ERR_NOT_FOUND = 7,
    PRISM_ERR_PANIC = 8
} PrismStatus;

/* Range-read execution mode reported via out_mode in prism_read_range(). */
typedef enum PrismRangeMode {
    PRISM_RANGE_PARTIAL = 1,
    PRISM_RANGE_FULL_RECONSTRUCTION = 2
} PrismRangeMode;

/* Compression profile selector for prism_pack_path(). */
typedef enum PrismPackProfile {
    PRISM_PROFILE_FAST = 0,
    PRISM_PROFILE_BALANCED = 1,
    PRISM_PROFILE_DENSE = 2,
    PRISM_PROFILE_SEEKABLE = 3
} PrismPackProfile;

/* Opaque handle for an opened .pzm archive (file- or memory-backed). */
typedef struct PrismArchive PrismArchive;

/*
 * Owned byte buffer allocated by libprism_ffi.
 *
 * Always free with prism_buf_free(&buf), which frees the backing allocation
 * and resets { data, len, cap } to { NULL, 0, 0 }. Empty outputs are normalized
 * to { NULL, 0, 0 }. Data bytes span [data, data + len) and are not NUL-terminated.
 */
typedef struct PrismBuffer {
    uint8_t *data;
    size_t len;
    size_t cap;
} PrismBuffer;

/*
 * Explicit bounded-resource limits enforced when opening and reading archives.
 *
 * ABI layout: 9 consecutive uint64_t fields = 72 bytes, zero padding.
 * Call prism_default_limits(&limits) to initialize safe defaults before
 * tightening individual fields.
 */
typedef struct PrismLimits {
    uint64_t max_index_frame_bytes;
    uint64_t max_index_raw_bytes;
    uint64_t max_files;
    uint64_t max_path_bytes;
    uint64_t max_symlink_target_bytes;
    uint64_t max_cluster_comp_bytes;
    uint64_t max_cluster_uncomp_bytes;
    uint64_t max_parity_stripe_bytes;
    uint64_t max_total_uncompressed_bytes;
} PrismLimits;

#if defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(PrismLimits) == 72, "PrismLimits must be 72 bytes");
static_assert(sizeof(PrismBuffer) == 3 * sizeof(void *), "PrismBuffer layout mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(PrismLimits) == 72, "PrismLimits must be 72 bytes");
_Static_assert(sizeof(PrismBuffer) == 3 * sizeof(void *), "PrismBuffer layout mismatch");
#endif

/*
 * Return a static, NUL-terminated UTF-8 version string (e.g. "1.1.0").
 * Never returns NULL. Caller must NOT free the returned pointer.
 */
const char *prism_ffi_version(void);

/*
 * Return a thread-local, NUL-terminated UTF-8 error message from the last
 * failing call on the calling thread (empty string after PRISM_OK).
 *
 * Never returns NULL. Valid until the next prism_* call on the same thread.
 * Caller must NOT free the returned pointer.
 */
const char *prism_last_error(void);

/*
 * Populate *out_limits with Prism's default ResourceLimits values.
 * Returns PRISM_ERR_ARG if out_limits is NULL.
 */
int32_t prism_default_limits(PrismLimits *out_limits);

/*
 * Open a .pzm archive from disk using bounded-RAM streaming cluster access.
 *
 * passphrase_or_null: optional NUL-terminated UTF-8 passphrase (NULL if unencrypted).
 * limits_or_null: optional resource limits (NULL for defaults).
 * out_handle: receives newly allocated handle on PRISM_OK (NULL on error).
 */
int32_t prism_open_file(
    const char *path,
    const char *passphrase_or_null,
    const PrismLimits *limits_or_null,
    PrismArchive **out_handle
);

/*
 * Open a .pzm archive from an in-memory buffer.
 *
 * The library copies [data, data + len) into the returned handle, so the caller
 * may free or reuse `data` immediately after this call returns.
 */
int32_t prism_open_memory(
    const uint8_t *data,
    size_t len,
    const char *passphrase_or_null,
    const PrismLimits *limits_or_null,
    PrismArchive **out_handle
);

/* Close and release an archive handle. Passing NULL is a safe no-op. */
void prism_close(PrismArchive *handle);

/* Write the number of file entries in `handle` into `*out_count`. */
int32_t prism_file_count(const PrismArchive *handle, size_t *out_count);

/*
 * Return archive inspection metadata as UTF-8 JSON with full RFC 8259
 * control-character escaping. Free *out_buf with prism_buf_free().
 */
int32_t prism_inspect_json(PrismArchive *handle, PrismBuffer *out_buf);

/*
 * Extract and SHA-256-verify entry `index`.
 * Free *out_buf with prism_buf_free().
 */
int32_t prism_extract_file(
    PrismArchive *handle,
    size_t index,
    PrismBuffer *out_buf
);

/*
 * Extract and SHA-256-verify the entry matching `path` (O(1) lookup).
 * Returns PRISM_ERR_NOT_FOUND if no entry has that path.
 * Free *out_buf with prism_buf_free().
 */
int32_t prism_extract_by_path(
    PrismArchive *handle,
    const char *path,
    PrismBuffer *out_buf
);

/*
 * Read byte range [start, start + len) from entry `index` (clamped at EOF).
 *
 * For DirectChunks entries, only overlapping clusters are decoded and
 * *out_mode (if non-NULL) is set to PRISM_RANGE_PARTIAL (1).
 * For non-DirectChunks entries (e.g. peeled containers):
 *   - strict != 0 returns PRISM_ERR_RANGE_UNSUPPORTED (6);
 *   - strict == 0 reconstructs the full file, slices the range, and sets
 *     *out_mode (if non-NULL) to PRISM_RANGE_FULL_RECONSTRUCTION (2).
 *
 * Free *out_buf with prism_buf_free().
 */
int32_t prism_read_range(
    PrismArchive *handle,
    size_t index,
    uint64_t start,
    uint64_t len,
    int32_t strict,
    PrismBuffer *out_buf,
    uint32_t *out_mode
);

/* Extract and SHA-256-verify every entry in `handle`. */
int32_t prism_verify_all(PrismArchive *handle);

/*
 * Pack a file or directory at `input_path` into a .pzm archive at `output_path`.
 *
 * profile: PRISM_PROFILE_FAST (0), BALANCED (1), DENSE (2), SEEKABLE (3).
 * passphrase_or_null: optional UTF-8 passphrase for ChaCha20-Poly1305 AEAD.
 * parity: non-zero embeds a striped XOR parity recovery block.
 */
int32_t prism_pack_path(
    const char *input_path,
    const char *output_path,
    uint32_t profile,
    const char *passphrase_or_null,
    int32_t parity
);

/*
 * Free a PrismBuffer returned by libprism_ffi and zero its fields.
 * Passing NULL or an already-freed buffer is a safe no-op.
 */
void prism_buf_free(PrismBuffer *buf);

/* ===========================================================================
 * Single-Stream PZS v7 Stable C ABI (PRISM_V7_ABI_VERSION == 1)
 * =========================================================================== */

#define PRISM_V7_ABI_VERSION 1

/* Opaque streaming encoder/decoder handles for PZS v7 frames. */
typedef struct PrismV7Encoder PrismV7Encoder;
typedef struct PrismV7Decoder PrismV7Decoder;

/* Static NUL-terminated UTF-8 format version ("7.0.0"). Do NOT free. */
const char *prism_v7_version(void);

/* Numeric ABI revision for prism_v7_* symbols (currently PRISM_V7_ABI_VERSION). */
uint32_t prism_v7_abi_version(void);

/* Safe upper bound in bytes for compressing `input_len` bytes via prism_v7_compress(). */
size_t prism_v7_compress_bound(size_t input_len);

/*
 * Read the declared uncompressed size from a PZS v7 frame header into *out_len.
 * Returns PRISM_OK if present, PRISM_ERR_NOT_FOUND for unknown-size streaming
 * frames, or PRISM_ERR_CORRUPT on invalid headers.
 */
int32_t prism_v7_decompress_bound(
    const uint8_t *input,
    size_t input_len,
    size_t *out_len
);

/*
 * Compress [input, input + input_len) at `level` (1..=22) into [out, out + out_cap).
 * Writes the encoded byte count to *out_len on PRISM_OK; returns PRISM_ERR_LIMIT
 * if out_cap is too small.
 */
int32_t prism_v7_compress(
    const uint8_t *input,
    size_t input_len,
    uint32_t level,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len
);

/*
 * Decompress a PZS v7 frame [input, input + input_len) into [out, out + out_cap).
 * Strictly bounds output to out_cap and verifies the embedded CRC32C footer.
 */
int32_t prism_v7_decompress(
    const uint8_t *input,
    size_t input_len,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len
);

/* Create a streaming PZS v7 encoder for `level` (1..=22). */
int32_t prism_v7_encoder_new(uint32_t level, PrismV7Encoder **out_handle);

/* Push input bytes; any emitted compressed bytes go to *out_buf (free via prism_buf_free). */
int32_t prism_v7_encoder_push(
    PrismV7Encoder *handle,
    const uint8_t *data,
    size_t len,
    PrismBuffer *out_buf
);

/* Flush buffered input and emit the final block + CRC32C footer into *out_buf. */
int32_t prism_v7_encoder_finish(PrismV7Encoder *handle, PrismBuffer *out_buf);

/* Free a streaming encoder handle. Passing NULL is a safe no-op. */
void prism_v7_encoder_free(PrismV7Encoder *handle);

/*
 * Create a streaming PZS v7 decoder accepting arbitrarily chunked input.
 * Passing max_output == 0 selects the default 1 GiB limit.
 */
int32_t prism_v7_decoder_new(size_t max_output, PrismV7Decoder **out_handle);

/* Push compressed bytes; any decoded output goes to *out_buf (free via prism_buf_free). */
int32_t prism_v7_decoder_push(
    PrismV7Decoder *handle,
    const uint8_t *data,
    size_t len,
    PrismBuffer *out_buf
);

/* Verify stream completion (last block + CRC32C, no trailing bytes). */
int32_t prism_v7_decoder_finish(PrismV7Decoder *handle, PrismBuffer *out_buf);

/* Free a streaming decoder handle. Passing NULL is a safe no-op. */
void prism_v7_decoder_free(PrismV7Decoder *handle);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PRISM_H */
