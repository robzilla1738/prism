#include "prism_v7_lzbench.h"
#include "prism.h"

#include <stdint.h>

int64_t prism_v7_lzbench_compress(
    char *inbuf,
    size_t insize,
    char *outbuf,
    size_t outsize,
    size_t level,
    size_t param,
    char *workmem
) {
    (void)param;
    (void)workmem;
    if (level < 1 || level > 22) {
        return 0;
    }
    size_t out_len = 0;
    int32_t rc = prism_v7_compress(
        (const uint8_t *)inbuf,
        insize,
        (uint32_t)level,
        (uint8_t *)outbuf,
        outsize,
        &out_len
    );
    if (rc != PRISM_OK || out_len > (size_t)INT64_MAX) {
        return 0;
    }
    return (int64_t)out_len;
}

int64_t prism_v7_lzbench_decompress(
    char *inbuf,
    size_t insize,
    char *outbuf,
    size_t outsize,
    size_t level,
    size_t param,
    char *workmem
) {
    (void)level;
    (void)param;
    (void)workmem;
    size_t out_len = 0;
    int32_t rc = prism_v7_decompress(
        (const uint8_t *)inbuf,
        insize,
        (uint8_t *)outbuf,
        outsize,
        &out_len
    );
    if (rc != PRISM_OK || out_len > (size_t)INT64_MAX) {
        return 0;
    }
    return (int64_t)out_len;
}

int64_t prism_v7_lzbench_max_compressed_size(size_t insize) {
    size_t bound = prism_v7_compress_bound(insize);
    return bound <= (size_t)INT64_MAX ? (int64_t)bound : 0;
}
