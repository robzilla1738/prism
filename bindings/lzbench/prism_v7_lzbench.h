#ifndef PRISM_V7_LZBENCH_H
#define PRISM_V7_LZBENCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * lzbench codec adapter signatures for Prism PZS v7 (single-stream, CRC32C on).
 * Return value follows lzbench convention: byte count on success, 0 on error.
 */
int64_t prism_v7_lzbench_compress(
    char *inbuf,
    size_t insize,
    char *outbuf,
    size_t outsize,
    size_t level,
    size_t param,
    char *workmem
);

int64_t prism_v7_lzbench_decompress(
    char *inbuf,
    size_t insize,
    char *outbuf,
    size_t outsize,
    size_t level,
    size_t param,
    char *workmem
);

int64_t prism_v7_lzbench_max_compressed_size(size_t insize);

#ifdef __cplusplus
}
#endif

#endif /* PRISM_V7_LZBENCH_H */
