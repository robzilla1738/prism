#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

static uint8_t *read_whole_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz > 0 ? (size_t)sz : 1);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t got = (sz > 0) ? fread(buf, 1, (size_t)sz, fp) : 0;
    fclose(fp);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_len = got;
    return buf;
}

static int parse_first_file_path(const PrismBuffer *json, char *out, size_t out_cap) {
    if (!json->data || json->len == 0 || out_cap == 0) {
        return -1;
    }
    char *copy = (char *)malloc(json->len + 1);
    if (!copy) {
        return -1;
    }
    memcpy(copy, json->data, json->len);
    copy[json->len] = '\0';

    const char *files_key = strstr(copy, "\"files\":[");
    if (!files_key) {
        free(copy);
        return -1;
    }
    const char *path_key = strstr(files_key, "\"path\":\"");
    if (!path_key) {
        free(copy);
        return -1;
    }
    const char *p = path_key + strlen("\"path\":\"");
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < out_cap) {
        if (*p == '\\' && *(p + 1)) {
            p++;
        }
        out[n++] = *p++;
    }
    out[n] = '\0';
    free(copy);
    return (n > 0) ? 0 : -1;
}

static int write_file_bytes(const char *path, const uint8_t *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return -1;
    }
    size_t wrote = (len > 0) ? fwrite(data, 1, len, fp) : 0;
    fclose(fp);
    return (wrote == len) ? 0 : -1;
}

int main(void) {
    /* 1. Version & default limits */
    const char *ver = prism_ffi_version();
    CHECK(ver != NULL && strlen(ver) > 0, "prism_ffi_version non-empty");
    printf("prism_ffi_version: %s\n", ver);

    PrismLimits limits;
    memset(&limits, 0, sizeof(limits));
    CHECK(prism_default_limits(&limits) == PRISM_OK, "prism_default_limits");
    CHECK(limits.max_files > 0 && limits.max_cluster_uncomp_bytes > 0,
          "default limits populated");

    /* 2. NULL pointer safety & buf_free hygiene */
    PrismArchive *h = NULL;
    PrismBuffer buf = { NULL, 0, 0 };
    size_t count = 0;
    uint32_t mode = 0;

    CHECK(prism_default_limits(NULL) == PRISM_ERR_ARG, "default_limits NULL");
    CHECK(strlen(prism_last_error()) > 0, "last_error set on failure");
    CHECK(prism_open_file(NULL, NULL, NULL, &h) == PRISM_ERR_ARG, "open_file NULL path");
    CHECK(prism_open_file("x.pzm", NULL, NULL, NULL) == PRISM_ERR_ARG, "open_file NULL out");
    CHECK(prism_open_memory(NULL, 16, NULL, NULL, &h) == PRISM_ERR_ARG, "open_memory NULL data");
    CHECK(prism_open_memory((const uint8_t *)"abc", 3, NULL, NULL, NULL) == PRISM_ERR_ARG,
          "open_memory NULL out");
    CHECK(prism_file_count(NULL, &count) == PRISM_ERR_ARG, "file_count NULL handle");
    CHECK(prism_inspect_json(NULL, &buf) == PRISM_ERR_ARG, "inspect_json NULL");
    CHECK(prism_extract_file(NULL, 0, &buf) == PRISM_ERR_ARG, "extract_file NULL");
    CHECK(prism_extract_by_path(NULL, "a", &buf) == PRISM_ERR_ARG, "extract_by_path NULL");
    CHECK(prism_read_range(NULL, 0, 0, 4, 0, &buf, &mode) == PRISM_ERR_ARG, "read_range NULL");
    CHECK(prism_verify_all(NULL) == PRISM_ERR_ARG, "verify_all NULL");
    CHECK(prism_pack_path(NULL, "o.pzm", PRISM_PROFILE_FAST, NULL, 0) == PRISM_ERR_ARG,
          "pack_path NULL input");
    CHECK(prism_pack_path("in", "o.pzm", 99, NULL, 0) == PRISM_ERR_ARG,
          "pack_path bad profile");
    prism_close(NULL);
    prism_buf_free(NULL);
    prism_buf_free(&buf);

    /* 3. Missing file -> PRISM_ERR_IO */
    CHECK(prism_open_file("/tmp/prism_definitely_missing_xyz.pzm", NULL, NULL, &h) == PRISM_ERR_IO,
          "open_file missing returns PRISM_ERR_IO");

    /* 4. Open samples/demo_showcase.pzm from disk */
    const char *sample = "samples/demo_showcase.pzm";
    CHECK(prism_open_file(sample, NULL, NULL, &h) == PRISM_OK && h != NULL,
          "open demo_showcase.pzm");
    if (h != NULL) {
        CHECK(prism_file_count(h, &count) == PRISM_OK && count == 12,
              "demo_showcase file_count == 12");
        printf("demo_showcase entries: %zu\n", count);

        CHECK(prism_verify_all(h) == PRISM_OK, "demo_showcase verify_all");

        PrismBuffer json = { NULL, 0, 0 };
        CHECK(prism_inspect_json(h, &json) == PRISM_OK && json.data != NULL && json.len > 0,
              "demo_showcase inspect_json");
        printf("demo_showcase json bytes: %zu\n", json.len);

        char first_path[512];
        first_path[0] = '\0';
        CHECK(parse_first_file_path(&json, first_path, sizeof(first_path)) == 0,
              "parse first entry path from JSON");
        prism_buf_free(&json);
        CHECK(json.data == NULL && json.len == 0 && json.cap == 0, "buf_free zeroes struct");
        prism_buf_free(&json); /* idempotent second free */

        PrismBuffer by_idx = { NULL, 0, 0 };
        PrismBuffer by_path = { NULL, 0, 0 };
        CHECK(prism_extract_file(h, 0, &by_idx) == PRISM_OK, "extract_file(0)");
        CHECK(prism_extract_by_path(h, first_path, &by_path) == PRISM_OK,
              "extract_by_path(first_path)");
        CHECK(by_idx.len == by_path.len &&
                  (by_idx.len == 0 || memcmp(by_idx.data, by_path.data, by_idx.len) == 0),
              "extract by index and path match byte-for-byte");
        printf("demo_showcase[0] '%s': %zu bytes matched\n", first_path, by_idx.len);

        CHECK(prism_extract_by_path(h, "__no_such_entry__.bin", &buf) == PRISM_ERR_NOT_FOUND,
              "extract_by_path missing returns PRISM_ERR_NOT_FOUND");

        /* Range read check across demo_showcase entries */
        size_t partial_count = 0;
        size_t full_count = 0;
        for (size_t i = 0; i < count; i++) {
            PrismBuffer rbuf = { NULL, 0, 0 };
            uint32_t rmode = 0;
            int32_t rc = prism_read_range(h, i, 0, 16, 1, &rbuf, &rmode);
            if (rc == PRISM_OK) {
                CHECK(rmode == PRISM_RANGE_PARTIAL, "strict ok implies partial mode");
                partial_count++;
                prism_buf_free(&rbuf);
            } else {
                CHECK(rc == PRISM_ERR_RANGE_UNSUPPORTED,
                      "strict rejection returns PRISM_ERR_RANGE_UNSUPPORTED");
                rc = prism_read_range(h, i, 0, 16, 0, &rbuf, &rmode);
                CHECK(rc == PRISM_OK && rmode == PRISM_RANGE_FULL_RECONSTRUCTION,
                      "non-strict fallback sets full-reconstruction mode");
                full_count++;
                prism_buf_free(&rbuf);
            }
        }
        printf("demo_showcase range modes: partial=%zu full_reconstruction=%zu\n",
               partial_count, full_count);
        CHECK(partial_count > 0 && full_count > 0, "demo_showcase exercises both range modes");

        prism_buf_free(&by_idx);
        prism_buf_free(&by_path);

        /* Open demo_showcase from memory as well */
        size_t raw_len = 0;
        uint8_t *raw = read_whole_file(sample, &raw_len);
        CHECK(raw != NULL && raw_len > 0, "read demo_showcase raw bytes");
        if (raw) {
            PrismArchive *mh = NULL;
            CHECK(prism_open_memory(raw, raw_len, NULL, NULL, &mh) == PRISM_OK && mh != NULL,
                  "open_memory demo_showcase");
            if (mh) {
                CHECK(prism_verify_all(mh) == PRISM_OK, "open_memory verify_all");
                prism_close(mh);
            }

            /* Limit rejection on memory open */
            PrismLimits tight = limits;
            tight.max_files = 0;
            PrismArchive *lh = NULL;
            CHECK(prism_open_memory(raw, raw_len, NULL, &tight, &lh) == PRISM_ERR_LIMIT,
                  "open_memory limit rejection");
            CHECK(lh == NULL, "out_handle stays NULL on limit error");
            free(raw);
        }

        /* Limit rejection on file open */
        PrismLimits tight = limits;
        tight.max_files = 0;
        PrismArchive *lh = NULL;
        CHECK(prism_open_file(sample, NULL, &tight, &lh) == PRISM_ERR_LIMIT,
              "open_file limit rejection");
        CHECK(lh == NULL, "out_handle stays NULL on file limit error");

        prism_close(h);
        h = NULL;
    }

    /* 5. Pack / open / verify encrypted seekable roundtrip + wrong password */
    char tmpl[] = "/tmp/prism_c_smoke_XXXXXX";
    char *tmpdir = mkdtemp(tmpl);
    CHECK(tmpdir != NULL, "mkdtemp");
    if (tmpdir) {
        char srcdir[512];
        char infile[512];
        char pzmfile[512];
        snprintf(srcdir, sizeof(srcdir), "%s/in", tmpdir);
        snprintf(infile, sizeof(infile), "%s/in/payload.txt", tmpdir);
        snprintf(pzmfile, sizeof(pzmfile), "%s/enc.pzm", tmpdir);
        CHECK(mkdir(srcdir, 0700) == 0, "mkdir input dir");

        const char *msg = "Prism C ABI encrypted seekable roundtrip test payload.\n";
        size_t msg_len = strlen(msg);
        uint8_t *big = (uint8_t *)malloc(msg_len * 32);
        CHECK(big != NULL, "alloc payload");
        if (big) {
            for (size_t i = 0; i < 32; i++) {
                memcpy(big + i * msg_len, msg, msg_len);
            }
            CHECK(write_file_bytes(infile, big, msg_len * 32) == 0, "write input file");

            const char *pass = "prism-c99-secret";
            CHECK(prism_pack_path(srcdir, pzmfile, PRISM_PROFILE_SEEKABLE, pass, 1) == PRISM_OK,
                  "pack encrypted seekable with parity");

            PrismArchive *eh = NULL;
            CHECK(prism_open_file(pzmfile, NULL, NULL, &eh) == PRISM_ERR_AUTH,
                  "encrypted open without password -> PRISM_ERR_AUTH");
            CHECK(prism_open_file(pzmfile, "wrong-password", NULL, &eh) == PRISM_ERR_AUTH,
                  "encrypted open wrong password -> PRISM_ERR_AUTH");
            CHECK(prism_open_file(pzmfile, pass, NULL, &eh) == PRISM_OK && eh != NULL,
                  "encrypted open right password -> PRISM_OK");

            if (eh) {
                CHECK(prism_verify_all(eh) == PRISM_OK, "encrypted verify_all");
                PrismBuffer slice_buf = { NULL, 0, 0 };
                uint32_t rmode = 0;
                CHECK(prism_read_range(eh, 0, 10, 24, 1, &slice_buf, &rmode) == PRISM_OK,
                      "seekable strict partial range read");
                CHECK(rmode == PRISM_RANGE_PARTIAL, "seekable mode is PRISM_RANGE_PARTIAL");
                CHECK(slice_buf.len == 24 && memcmp(slice_buf.data, big + 10, 24) == 0,
                      "partial range bytes match");
                prism_buf_free(&slice_buf);
                prism_close(eh);
            }
            free(big);
        }

        unlink(pzmfile);
        unlink(infile);
        rmdir(srcdir);
        rmdir(tmpdir);
    }

    if (g_failures == 0) {
        printf("C smoke test PASSED (0 failures)\n");
        return 0;
    }
    fprintf(stderr, "C smoke test FAILED (%d failures)\n", g_failures);
    return 1;
}
