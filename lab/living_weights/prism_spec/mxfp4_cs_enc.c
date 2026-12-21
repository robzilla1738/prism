// Fast ARM64 C encoder/decoder for PRISM-SPEC MXFP4-CS Stream 2 (inline u8 escapes).
// Stream 1 (s1_q, s1_s) comes verbatim from MLX mx.quantize(..., group_size=32, bits=4, mode="mxfp4").
// Build: clang -O3 -shared -fPIC -arch arm64 mxfp4_cs_enc.c -o libmxfp4_cs.dylib

#include <stdint.h>
#include <stddef.h>
#include <string.h>

static uint16_t ceil_f32_to_bf16_mag15(float thr_f) {
    uint32_t u32;
    memcpy(&u32, &thr_f, 4);
    uint16_t m15 = (uint16_t)((u32 >> 16) & 0x7FFFu);
    if ((u32 & 0xFFFFu) != 0u) m15++;
    return m15 > 0x7FFFu ? 0x7FFFu : m15;
}

static uint16_t strict_gt_f32_to_bf16_mag15(float thr_f) {
    // Smallest BF16 mag15 strictly greater than thr_f (for odd q=1,3,5,7 under round-to-nearest-even).
    uint32_t u32;
    memcpy(&u32, &thr_f, 4);
    uint16_t m15 = (uint16_t)((u32 >> 16) & 0x7FFFu);
    return (m15 + 1u) > 0x7FFFu ? 0x7FFFu : (uint16_t)(m15 + 1u);
}

// Build exact 256x8 lo_tbl matching MLX mxfp4 round-to-nearest-even boundaries.
void build_mlx_mxfp4_lo_tbl(uint16_t out_tbl[256 * 8]) {
    const float mids[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    memset(out_tbl, 0, 256 * 8 * sizeof(uint16_t));
    for (int s = 0; s < 256; s++) {
        if (s < 3 || s >= 251) {
            for (int q = 1; q < 8; q++) out_tbl[s * 8 + q] = 0x7FFFu;
            continue;
        }
        uint32_t su = ((uint32_t)s) << 23;
        float sc;
        memcpy(&sc, &su, 4);
        for (int q = 1; q < 8; q++) {
            float thr = mids[q - 1] * sc;
            // Even q (2,4,6) includes exact midpoint; odd q (1,3,5,7) excludes exact midpoint.
            out_tbl[s * 8 + q] = (q & 1) ? strict_gt_f32_to_bf16_mag15(thr)
                                         : ceil_f32_to_bf16_mag15(thr);
        }
    }
}

static inline void put_bits(uint8_t* dst, uint64_t* bit_pos, uint32_t val, int nbits) {
    uint64_t p = *bit_pos;
    uint64_t byte_i = p >> 3;
    int off = (int)(p & 7u);
    uint64_t v = ((uint64_t)val) << off;
    dst[byte_i] |= (uint8_t)(v & 0xFFu);
    if (off + nbits > 8)  dst[byte_i + 1] |= (uint8_t)((v >> 8) & 0xFFu);
    if (off + nbits > 16) dst[byte_i + 2] |= (uint8_t)((v >> 16) & 0xFFu);
    *bit_pos = p + (uint64_t)nbits;
}

static inline uint32_t get_bits(const uint8_t* src, uint64_t* bit_pos, int nbits) {
    uint64_t p = *bit_pos;
    uint64_t byte_i = p >> 3;
    int off = (int)(p & 7u);
    uint32_t v = ((uint32_t)src[byte_i]) >> off;
    if (off + nbits > 8)  v |= ((uint32_t)src[byte_i + 1]) << (8 - off);
    if (off + nbits > 16) v |= ((uint32_t)src[byte_i + 2]) << (16 - off);
    *bit_pos = p + (uint64_t)nbits;
    return v & ((1u << nbits) - 1u);
}

// Encode Stream 2 (lo6 + block-byte-aligned hi_buf w/ inline u8 esc + u32 chunk_hi_off + u8 blk_hi_len).
// K must be a multiple of 32; chunk_blks = 16 (512 weights/chunk, handles partial tail chunk cleanly).
// Returns total bytes written into hi_buf (caller allocates max 64 bytes per 32-weight block).
uint64_t encode_mxfp4_cs_stream2(
    const uint16_t* raw_u16,   // [N * K]
    const uint32_t* s1_q,      // [N * (K/8)] (MLX mxfp4 packed nibbles)
    const uint8_t* s1_s,       // [N * (K/32)] (MLX mxfp4 E8M0 scales)
    const uint16_t* lo_tbl,    // [256 * 8]
    int64_t N,
    int64_t K,
    uint8_t* out_lo6,          // [N * (K/32) * 24]
    uint8_t* out_blk_hi_len,   // [N * (K/32)] (0..64 bytes per block)
    uint32_t* out_chunk_off,   // [N * ceil((K/32)/16) + 1]
    uint8_t* out_hi_buf        // max [N * (K/32) * 64]
) {
    int64_t blks_per_row = K >> 5;
    int64_t total_blks = N * blks_per_row;
    int64_t chunks_per_row = (blks_per_row + 15) >> 4;
    uint64_t hi_byte_pos = 0;
    int64_t chunk_idx = 0;

    for (int64_t r = 0; r < N; r++) {
        for (int64_t b_row = 0; b_row < blks_per_row; b_row++) {
            if ((b_row & 15) == 0) {
                out_chunk_off[chunk_idx++] = (uint32_t)hi_byte_pos;
            }
            int64_t blk = r * blks_per_row + b_row;
            int S = (int)s1_s[blk];
            const uint16_t* w = raw_u16 + (blk << 5);
            const uint32_t* qp = s1_q + (blk << 2);
            uint8_t* l6p = out_lo6 + blk * 24;

            uint8_t tmp_hi[64];
            memset(tmp_hi, 0, sizeof(tmp_hi));
            uint64_t bp = 0;
            uint8_t lo6_vals[32];

            for (int i = 0; i < 32; i++) {
                uint32_t nib = (qp[i >> 3] >> ((i & 7) << 2)) & 0xFu;
                int q = (int)(nib & 7u);
                uint16_t u = w[i];
                int mag15 = (int)(u & 0x7FFFu);
                int exp = (int)((u >> 7) & 0xFFu);
                int mant = (int)(u & 0x7Fu);

                if (q == 0) {
                    lo6_vals[i] = (uint8_t)(mant & 0x3F);
                    put_bits(tmp_hi, &bp, (uint32_t)((mant >> 6) & 1), 1);
                    int d = (S - 3) - exp;
                    if (d < 0 || d >= 6) {
                        put_bits(tmp_hi, &bp, 0x3Fu, 6);
                        put_bits(tmp_hi, &bp, (uint32_t)exp, 8);
                    } else {
                        put_bits(tmp_hi, &bp, (uint32_t)((1u << d) - 1u), d + 1);
                    }
                } else {
                    int lo = (int)lo_tbl[S * 8 + q];
                    int rem = mag15 - lo;
                    int max_rem = (q == 1) ? 190 : (q == 2) ? 96 : (q == 4 || q == 6) ? 65 : (q == 7) ? 31 : 62;
                    // Safety invariant: check rem fits exact range (never corrupt data!).
                    if (rem < 0 || rem > max_rem) {
                        // Signal impossible-via-fast-path by returning UINT64_MAX.
                        return UINT64_MAX;
                    }
                    if (q == 3 || q == 5 || q == 7) {
                        lo6_vals[i] = (uint8_t)rem;
                    } else if (q == 4 || q == 6) {
                        if (rem < 63) {
                            lo6_vals[i] = (uint8_t)rem;
                        } else {
                            lo6_vals[i] = 63u;
                            put_bits(tmp_hi, &bp, (uint32_t)(rem - 63), 2);
                        }
                    } else if (q == 2) {
                        lo6_vals[i] = (uint8_t)(rem & 0x3F);
                        put_bits(tmp_hi, &bp, (uint32_t)(rem >> 6), 1);
                    } else {
                        // q == 1: 0..190
                        lo6_vals[i] = (uint8_t)(rem & 0x3F);
                        if (rem < 64) {
                            put_bits(tmp_hi, &bp, 0u, 1);
                        } else if (rem < 128) {
                            put_bits(tmp_hi, &bp, 1u, 2); // LSB-first: '10'
                        } else {
                            put_bits(tmp_hi, &bp, 3u, 2); // LSB-first: '11'
                        }
                    }
                }
            }
            // Pack 32 x 6-bit lo6_vals into exactly 24 bytes (8 groups of 4 -> 3 bytes).
            for (int g = 0; g < 8; g++) {
                uint32_t v = ((uint32_t)lo6_vals[g * 4 + 0])
                           | ((uint32_t)lo6_vals[g * 4 + 1] << 6)
                           | ((uint32_t)lo6_vals[g * 4 + 2] << 12)
                           | ((uint32_t)lo6_vals[g * 4 + 3] << 18);
                l6p[g * 3 + 0] = (uint8_t)(v & 0xFFu);
                l6p[g * 3 + 1] = (uint8_t)((v >> 8) & 0xFFu);
                l6p[g * 3 + 2] = (uint8_t)((v >> 16) & 0xFFu);
            }
            uint8_t hbytes = (uint8_t)((bp + 7u) >> 3);
            out_blk_hi_len[blk] = hbytes;
            if (hbytes > 0) {
                memcpy(out_hi_buf + hi_byte_pos, tmp_hi, hbytes);
                hi_byte_pos += hbytes;
            }
        }
    }
    (void)total_blks; (void)chunks_per_row;
    out_chunk_off[chunk_idx] = (uint32_t)hi_byte_pos;
    return hi_byte_pos;
}

// Fast CPU bit-exact decoder (for unit tests and reference verification).
void decode_mxfp4_cs_cpu(
    const uint32_t* s1_q,
    const uint8_t* s1_s,
    const uint8_t* lo6,
    const uint8_t* blk_hi_len,
    const uint32_t* chunk_off,
    const uint8_t* hi_buf,
    const uint16_t* lo_tbl,
    int64_t N,
    int64_t K,
    uint16_t* out_u16
) {
    int64_t blks_per_row = K >> 5;
    int64_t chunk_idx = 0;
    uint64_t hi_pos = 0;
    for (int64_t r = 0; r < N; r++) {
        for (int64_t b_row = 0; b_row < blks_per_row; b_row++) {
            if ((b_row & 15) == 0) hi_pos = chunk_off[chunk_idx++];
            int64_t blk = r * blks_per_row + b_row;
            int S = (int)s1_s[blk];
            const uint32_t* qp = s1_q + (blk << 2);
            const uint8_t* l6p = lo6 + blk * 24;
            const uint8_t* hp = hi_buf + hi_pos;
            hi_pos += blk_hi_len[blk];
            uint64_t bp = 0;
            uint16_t* out = out_u16 + (blk << 5);
            for (int g = 0; g < 8; g++) {
                uint32_t v = ((uint32_t)l6p[g * 3 + 0])
                           | ((uint32_t)l6p[g * 3 + 1] << 8)
                           | ((uint32_t)l6p[g * 3 + 2] << 16);
                for (int j = 0; j < 4; j++) {
                    int i = g * 4 + j;
                    uint32_t nib = (qp[i >> 3] >> ((i & 7) << 2)) & 0xFu;
                    uint16_t sgn = (uint16_t)((nib >> 3) << 15);
                    int q = (int)(nib & 7u);
                    uint32_t l6 = (v >> (j * 6)) & 0x3Fu;
                    if (q == 0) {
                        uint32_t m6 = get_bits(hp, &bp, 1);
                        int d = 0;
                        while (d < 6) {
                            if (get_bits(hp, &bp, 1) == 0u) break;
                            d++;
                        }
                        uint32_t exp = (d == 6) ? get_bits(hp, &bp, 8) : (uint32_t)(S - 3 - d);
                        out[i] = (uint16_t)(sgn | (exp << 7) | (m6 << 6) | l6);
                    } else if (q == 3 || q == 5 || q == 7) {
                        out[i] = (uint16_t)(sgn | (lo_tbl[S * 8 + q] + l6));
                    } else if (q == 4 || q == 6) {
                        uint32_t rem = (l6 < 63u) ? l6 : (63u + get_bits(hp, &bp, 2));
                        out[i] = (uint16_t)(sgn | (lo_tbl[S * 8 + q] + rem));
                    } else if (q == 2) {
                        uint32_t hi = get_bits(hp, &bp, 1);
                        out[i] = (uint16_t)(sgn | (lo_tbl[S * 8 + q] + l6 + (hi << 6)));
                    } else {
                        uint32_t hi = 0;
                        if (get_bits(hp, &bp, 1) != 0u) {
                            hi = get_bits(hp, &bp, 1) ? 2u : 1u;
                        }
                        out[i] = (uint16_t)(sgn | (lo_tbl[S * 8 + q] + l6 + (hi << 6)));
                    }
                }
            }
        }
    }
}
