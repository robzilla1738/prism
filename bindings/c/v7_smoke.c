#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prism.h"

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s (last_error=\"%s\")\n",          \
                    __FILE__, __LINE__, (msg), prism_last_error());            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

int main(void) {
    CHECK(prism_v7_abi_version() == PRISM_V7_ABI_VERSION, "abi version matches header");
    const char *ver = prism_v7_version();
    CHECK(ver != NULL && strcmp(ver, "7.0.0") == 0, "prism_v7_version == 7.0.0");

    /* Build deterministic 700 KiB compressible payload spanning multiple blocks. */
    const size_t raw_len = 700000;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    CHECK(raw != NULL, "alloc raw");
    if (!raw) {
        return 1;
    }
    const char *line = "{\"sensor\":\"temp\",\"station\":42,\"value\":21.75,\"ok\":true}\n";
    size_t line_len = strlen(line);
    for (size_t off = 0; off < raw_len; off++) {
        raw[off] = (uint8_t)line[off % line_len];
    }

    /* 1. One-shot compress / bound / decompress roundtrip. */
    size_t bound = prism_v7_compress_bound(raw_len);
    CHECK(bound > raw_len, "compress_bound > raw_len");
    uint8_t *comp = (uint8_t *)malloc(bound);
    size_t comp_len = 0;
    CHECK(comp != NULL, "alloc comp");
    CHECK(prism_v7_compress(raw, raw_len, 3, comp, bound, &comp_len) == PRISM_OK,
          "prism_v7_compress level 3");
    CHECK(comp_len > 0 && comp_len < raw_len / 4, "good compression ratio");

    size_t dec_len_hdr = 0;
    CHECK(prism_v7_decompress_bound(comp, comp_len, &dec_len_hdr) == PRISM_OK,
          "prism_v7_decompress_bound succeeds");
    CHECK(dec_len_hdr == raw_len, "decompress_bound equals raw_len");

    uint8_t *out = (uint8_t *)malloc(dec_len_hdr);
    size_t out_len = 0;
    CHECK(out != NULL, "alloc out");
    CHECK(prism_v7_decompress(comp, comp_len, out, dec_len_hdr, &out_len) == PRISM_OK,
          "prism_v7_decompress succeeds");
    CHECK(out_len == raw_len && memcmp(out, raw, raw_len) == 0,
          "one-shot roundtrip byte-exact");

    /* 2. Boundary & corruption checks. */
    uint8_t tiny[8];
    CHECK(prism_v7_decompress(comp, comp_len, tiny, sizeof(tiny), &out_len) == PRISM_ERR_LIMIT,
          "small out_cap rejected with PRISM_ERR_LIMIT");
    comp[comp_len - 1] ^= 0x5A;
    CHECK(prism_v7_decompress(comp, comp_len, out, dec_len_hdr, &out_len) == PRISM_ERR_CORRUPT,
          "corrupted CRC32C rejected");
    CHECK(prism_v7_compress(raw, raw_len, 0, comp, bound, &comp_len) == PRISM_ERR_ARG,
          "level 0 rejected");
    CHECK(prism_v7_compress(NULL, 16, 3, comp, bound, &comp_len) == PRISM_ERR_ARG,
          "NULL input with non-zero length rejected");
    CHECK(prism_v7_compress(NULL, 0, 3, comp, bound, &comp_len) == PRISM_OK,
          "empty NULL input allowed");
    CHECK(prism_v7_decompress(comp, comp_len, out, dec_len_hdr, &out_len) == PRISM_OK && out_len == 0,
          "empty roundtrip == 0 bytes");

    /* 3. Streaming encoder -> arbitrarily chunked streaming decoder roundtrip. */
    PrismV7Encoder *enc = NULL;
    CHECK(prism_v7_encoder_new(3, &enc) == PRISM_OK && enc != NULL, "encoder_new");
    uint8_t *wire = (uint8_t *)malloc(bound * 2);
    size_t wire_len = 0;
    size_t step = 19997;
    for (size_t off = 0; off < raw_len; off += step) {
        size_t take = (off + step <= raw_len) ? step : (raw_len - off);
        PrismBuffer pb = { NULL, 0, 0 };
        CHECK(prism_v7_encoder_push(enc, raw + off, take, &pb) == PRISM_OK, "encoder_push");
        if (pb.len > 0) {
            memcpy(wire + wire_len, pb.data, pb.len);
            wire_len += pb.len;
        }
        prism_buf_free(&pb);
    }
    PrismBuffer tail = { NULL, 0, 0 };
    CHECK(prism_v7_encoder_finish(enc, &tail) == PRISM_OK, "encoder_finish");
    if (tail.len > 0) {
        memcpy(wire + wire_len, tail.data, tail.len);
        wire_len += tail.len;
    }
    prism_buf_free(&tail);
    prism_v7_encoder_free(enc);

    size_t stream_bound = 0;
    CHECK(prism_v7_decompress_bound(wire, wire_len, &stream_bound) == PRISM_ERR_NOT_FOUND,
          "streaming frame omits content_size");

    PrismV7Decoder *dec = NULL;
    CHECK(prism_v7_decoder_new(0, &dec) == PRISM_OK && dec != NULL, "decoder_new");
    uint8_t *stream_out = (uint8_t *)malloc(raw_len);
    size_t stream_out_len = 0;
    size_t dstep = 137;
    for (size_t off = 0; off < wire_len; off += dstep) {
        size_t take = (off + dstep <= wire_len) ? dstep : (wire_len - off);
        PrismBuffer db = { NULL, 0, 0 };
        CHECK(prism_v7_decoder_push(dec, wire + off, take, &db) == PRISM_OK, "decoder_push");
        if (db.len > 0) {
            CHECK(stream_out_len + db.len <= raw_len, "stream output bounded");
            memcpy(stream_out + stream_out_len, db.data, db.len);
            stream_out_len += db.len;
        }
        prism_buf_free(&db);
    }
    PrismBuffer dtail = { NULL, 0, 0 };
    CHECK(prism_v7_decoder_finish(dec, &dtail) == PRISM_OK, "decoder_finish");
    if (dtail.len > 0) {
        memcpy(stream_out + stream_out_len, dtail.data, dtail.len);
        stream_out_len += dtail.len;
    }
    prism_buf_free(&dtail);
    prism_v7_decoder_free(dec);

    CHECK(stream_out_len == raw_len && memcmp(stream_out, raw, raw_len) == 0,
          "streaming roundtrip byte-exact");

    /* NULL frees are safe no-ops. */
    prism_v7_encoder_free(NULL);
    prism_v7_decoder_free(NULL);

    free(stream_out);
    free(wire);
    free(out);
    free(comp);
    free(raw);

    if (g_failures == 0) {
        printf("PZS v7 C ABI smoke test PASSED (raw=%zu B, wire=%zu B, ver=%s)\n",
               raw_len, wire_len, ver);
        return 0;
    }
    fprintf(stderr, "PZS v7 C ABI smoke test FAILED (%d failures)\n", g_failures);
    return 1;
}
