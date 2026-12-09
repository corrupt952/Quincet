/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"
#include "test_harness.h"

#include <stdlib.h>
#include <string.h>

static void verify_roundtrip(const int16_t *src, size_t n) {
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
    ASSERT_TRUE(buf != NULL);

    int16_t *dst = (int16_t *)malloc((n > 0 ? n : 1) * sizeof(int16_t));
    ASSERT_TRUE(dst != NULL);
    memset(dst, 0x5A, (n > 0 ? n : 1) * sizeof(int16_t));

    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int16_t));

    free(buf);
    free(dst);
}

TEST(empty_and_single) {
    int16_t dummy = 0;
    verify_roundtrip(&dummy, 0);

    int16_t single_zero[1] = {0};
    verify_roundtrip(single_zero, 1);
}

TEST(extremes_short_lengths) {
    int16_t extremes[8] = {0, 1, -1, 32767, -32768, 0, 0, -12345};
    for (size_t n = 1; n <= 8; n++) {
        verify_roundtrip(extremes, n);
    }
}

TEST(all_zeros_64k) {
    const size_t n = 256 * 256;
    int16_t *zeros = (int16_t *)calloc(n, sizeof(int16_t));
    ASSERT_TRUE(zeros != NULL);
    verify_roundtrip(zeros, n);
    free(zeros);
}

TEST(sparse_wavelet_64k) {
    const size_t n = 256 * 256;
    int16_t *sparse = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(sparse != NULL);

    uint32_t rng = 123456789u;
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        uint32_t r = (rng >> 16) & 0xFFFFu;
        if (r < 55000) {
            sparse[i] = 0;
        } else if (r < 62000) {
            sparse[i] = (r & 1) ? 1 : -1;
        } else if (r < 64500) {
            int16_t v = (int16_t)((r & 7) + 2);
            sparse[i] = (r & 8) ? v : -v;
        } else {
            int16_t v = (int16_t)((r & 127) + 10);
            sparse[i] = (r & 128) ? v : -v;
        }
    }

    verify_roundtrip(sparse, n);
    free(sparse);
}

TEST(hbd_i32_roundtrip) {
    const size_t n = 4096;
    int32_t *src = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *dst = (int32_t *)malloc(n * sizeof(int32_t));
    ASSERT_TRUE(src != NULL && dst != NULL);

    src[0] = 0;
    src[1] = 65535;
    src[2] = -65535;
    src[3] = 131071;
    src[4] = -131072;
    uint32_t rng = 424242u;
    for (size_t i = 5; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        src[i] = ((rng & 3u) == 0) ? 0 : (int32_t)((rng >> 16) - 32768);
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int32_t));

    free(buf);
    free(src);
    free(dst);
}

TEST(hbd_i32_out_of_range_rejected) {
    int32_t valid[2] = {8388607, -8388608};
    int32_t decoded[2] = {0, 0};
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(valid, 2, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, decoded, 2), RWT_OK);
    ASSERT_MEM_EQ(valid, decoded, sizeof(valid));
    free(buf);

    int32_t too_large[1] = {8388608};
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(too_large, 1, &buf, &sz), RWT_ERR_UNSUPPORTED);
    ASSERT_TRUE(buf == NULL);

    int32_t too_small[1] = {-8388609};
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(too_small, 1, &buf, &sz), RWT_ERR_UNSUPPORTED);
    ASSERT_TRUE(buf == NULL);
}

TEST(corrupt_and_truncated_rejected) {
    const size_t n = 128; /* < 256 -> guaranteed mode 0x00 (Huff4+H) */
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    int16_t *dst = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src != NULL && dst != NULL);

    for (size_t i = 0; i < n; i++) {
        src[i] = (int16_t)((i % 7 == 0) ? (int16_t)(i - 64) : 0);
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, 4, dst, n), RWT_ERR_CORRUPT);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz / 2, dst, n), RWT_ERR_CORRUPT);

    /* Unsupported stream mode bytes must be rejected */
    ASSERT_EQ(buf[0], 0x00);
    buf[0] = 0x02;
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_ERR_CORRUPT);
    buf[0] = 0xFF;
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_ERR_CORRUPT);
    buf[0] = 0x00;

    /* Invalid Huffman code length (> 11) must be rejected */
    uint8_t num_nz = buf[9];
    ASSERT_TRUE(num_nz >= 2u);
    uint8_t orig_len0 = buf[11];
    buf[11] = 12u;
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_ERR_CORRUPT);

    /* Invalid Kraft sum must be rejected */
    buf[11] = (orig_len0 == 1u) ? 2u : (uint8_t)(orig_len0 - 1u);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_ERR_CORRUPT);
    buf[11] = orig_len0;

    /* Duplicate symbol in table must be rejected */
    uint8_t orig_sym1 = buf[12];
    buf[12] = buf[10];
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_ERR_CORRUPT);
    buf[12] = orig_sym1;

    /* Truncated lane must be rejected */
    size_t lane_bytes_off = 10u + (size_t)num_nz * 2u;
    ASSERT_TRUE(lane_bytes_off + 16u <= sz);
    uint32_t lb0 = (uint32_t)buf[lane_bytes_off] |
                   ((uint32_t)buf[lane_bytes_off + 1] << 8) |
                   ((uint32_t)buf[lane_bytes_off + 2] << 16) |
                   ((uint32_t)buf[lane_bytes_off + 3] << 24);
    ASSERT_TRUE(lb0 > 0u);
    uint32_t lb0_trunc = lb0 - 1u;
    buf[lane_bytes_off + 0] = (uint8_t)(lb0_trunc & 0xFFu);
    buf[lane_bytes_off + 1] = (uint8_t)((lb0_trunc >> 8) & 0xFFu);
    buf[lane_bytes_off + 2] = (uint8_t)((lb0_trunc >> 16) & 0xFFu);
    buf[lane_bytes_off + 3] = (uint8_t)((lb0_trunc >> 24) & 0xFFu);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_ERR_CORRUPT);

    free(buf);
    free(src);
    free(dst);
}

TEST(block_qr_dense_and_escape) {
    /* Varying local-scale blocks so Block Q-R wins over global static Huffman */
    const size_t n = 4096;
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    int16_t *dst = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src != NULL && dst != NULL);

    uint32_t rng = 0x13579BDFu;
    for (size_t blk = 0; blk < n; blk += 64) {
        int shift = (int)((blk / 64) & 7u) + 1; /* local scale 2..256 */
        int16_t mask = (int16_t)((1 << shift) - 1);
        for (size_t i = 0; i < 64; i++) {
            rng = rng * 1664525u + 1013904223u;
            int16_t mag = (int16_t)((rng >> 16) & (uint32_t)mask);
            src[blk + i] = (rng & 0x8000u) ? (int16_t)-mag : mag;
        }
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(buf[0], 0x01);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int16_t));
    free(buf);

    /* Inject extreme values to trigger Q_MAX = 15 escapes in Dense-QR */
    src[0] = 32767;
    src[1] = -32768;
    src[64 + 3] = -32768;
    src[128 + 2] = 32767;
    src[128 + 3] = -32768;
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(buf[0], 0x01);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int16_t));
    free(buf);

    free(src);
    free(dst);
}

TEST(block_qr_allzero_sparse_and_tails) {
    const size_t lengths[2] = {300, 1000};
    for (int t = 0; t < 2; t++) {
        size_t n = lengths[t];
        int16_t *src = (int16_t *)calloc(n, sizeof(int16_t));
        int16_t *dst = (int16_t *)malloc(n * sizeof(int16_t));
        ASSERT_TRUE(src != NULL && dst != NULL);

        /* Mix All-Zero blocks, Sparse blocks (with escape), and Dense blocks */
        uint32_t rng = 0x2468ACE0u + (uint32_t)t;
        for (size_t blk = 0; blk < n; blk += 64) {
            size_t bn = (n - blk < 64) ? (n - blk) : 64;
            size_t bidx = blk / 64;
            if (bidx % 3 == 0) {
                /* All-Zero */
            } else if (bidx % 3 == 1) {
                /* Sparse (3 non-zeros, including an extreme escape) */
                if (bn > 0) src[blk + 0] = 1;
                if (bn > 5) src[blk + 5] = -32768;
                if (bn > 17) src[blk + 17] = 32767;
                if (bn > 2 && bn < 64) src[blk + bn - 1] = -7;
            } else {
                /* Dense with varying scale */
                int shift = (int)((bidx * 3) & 7u) + 2;
                int16_t mask = (int16_t)((1 << shift) - 1);
                for (size_t i = 0; i < bn; i++) {
                    rng = rng * 1664525u + 1013904223u;
                    int16_t mag = (int16_t)((rng >> 16) & (uint32_t)mask);
                    src[blk + i] = (rng & 0x8000u) ? (int16_t)-mag : mag;
                }
            }
        }

        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
        ASSERT_EQ(buf[0], 0x01);
        ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_OK);
        ASSERT_MEM_EQ(src, dst, n * sizeof(int16_t));

        free(buf);
        free(src);
        free(dst);
    }
}

TEST(block_qr_corrupt_and_truncated_rejected) {
    int16_t dst[64];

    /* 1. Too short (< 25 bytes) */
    uint8_t short_buf[24];
    memset(short_buf, 0, sizeof(short_buf));
    short_buf[0] = 0x01;
    ASSERT_EQ(rwt_entropy_decode_coeffs(short_buf, sizeof(short_buf), dst, 16), RWT_ERR_CORRUPT);

    /* 2. orig_count mismatch */
    uint8_t hdr[32];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 0x01;
    hdr[1] = 16; /* orig_count = 16 */
    hdr[5] = 1;  /* hdr_r_bytes = 1 (mode 0 = All-Zero) */
    ASSERT_EQ(rwt_entropy_decode_coeffs(hdr, 26, dst, 16), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs(hdr, 26, dst, 15), RWT_ERR_CORRUPT);

    /* 3. Reserved block mode == 3 */
    hdr[25] = 0x03;
    ASSERT_EQ(rwt_entropy_decode_coeffs(hdr, 26, dst, 16), RWT_ERR_CORRUPT);

    /* 4. Truncated hdr_r (claims Dense-QR k=4 for 16 coeffs, only 1 byte provided) */
    hdr[25] = (uint8_t)(2u | (4u << 2));
    ASSERT_EQ(rwt_entropy_decode_coeffs(hdr, 26, dst, 16), RWT_ERR_CORRUPT);

    /* 5. All-zero q_lane bytes triggering escape bit check ((acc >> 15) & 1 == 0) */
    uint8_t esc_bad[48];
    memset(esc_bad, 0, sizeof(esc_bad));
    esc_bad[0] = 0x01;
    esc_bad[1] = 4;  /* orig_count = 4 */
    esc_bad[5] = 1;  /* hdr_r_bytes = 1 */
    esc_bad[9] = 4;  /* q_lane_bytes[0] = 4 (all zero -> invalid escape) */
    esc_bad[13] = 4;
    esc_bad[17] = 4;
    esc_bad[21] = 4;
    esc_bad[25] = 0x02; /* Dense-QR, k = 0 */
    ASSERT_EQ(rwt_entropy_decode_coeffs(esc_bad, 25 + 1 + 16, dst, 4), RWT_ERR_CORRUPT);

    /* 6. Truncated q_lane (0 bytes for Dense-QR) */
    uint8_t trunc_q[32];
    memset(trunc_q, 0, sizeof(trunc_q));
    trunc_q[0] = 0x01;
    trunc_q[1] = 4;
    trunc_q[5] = 1;
    trunc_q[25] = 0x02; /* Dense-QR, k = 0 */
    ASSERT_EQ(rwt_entropy_decode_coeffs(trunc_q, 26, dst, 4), RWT_ERR_CORRUPT);

    /* 7. Out-of-range smask on tail block (count = 10, gmask = 0x02 -> group 1, smask = 0x04 -> index 10 >= 10) */
    uint8_t oob_sparse[32];
    memset(oob_sparse, 0, sizeof(oob_sparse));
    oob_sparse[0] = 0x01;
    oob_sparse[1] = 10; /* orig_count = 10 */
    oob_sparse[5] = 4;  /* hdr_r_bytes = 4 */
    oob_sparse[9] = 4;  /* q_lane_bytes[0] = 4 */
    /* bits: mode=1 (2b), k=0 (4b), gmask=0x02 (8b), smask[1]=0x04 (8b) = 22 bits */
    uint32_t bits = 1u | (0u << 2) | (0x02u << 6) | (0x04u << 14);
    oob_sparse[25] = (uint8_t)(bits & 0xFFu);
    oob_sparse[26] = (uint8_t)((bits >> 8) & 0xFFu);
    oob_sparse[27] = (uint8_t)((bits >> 16) & 0xFFu);
    oob_sparse[28] = 0;
    oob_sparse[29] = 0xFF; /* valid q_lane bits */
    ASSERT_EQ(rwt_entropy_decode_coeffs(oob_sparse, 25 + 4 + 4, dst, 10), RWT_ERR_CORRUPT);
}

TEST(single_symbol_and_fastpaths_i16) {
    const size_t n = 1027; /* > 512 and non-multiple of 4 */
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src != NULL);

    /* num_nonzero == 1, eb == 0 (all -4 -> z=7) */
    for (size_t i = 0; i < n; i++) src[i] = -4;
    verify_roundtrip(src, n);

    /* num_nonzero == 1, eb == 2 (z in 8..11 -> {4, -5, 5, -6}) */
    const int16_t sym8_vals[4] = {4, -5, 5, -6};
    for (size_t i = 0; i < n; i++) src[i] = sym8_vals[i & 3u];
    verify_roundtrip(src, n);

    /* num_nonzero == 1, eb == 14 (z in 49152..65535 -> extremes) */
    for (size_t i = 0; i < n; i++) src[i] = (i & 1u) ? 32767 : -32768;
    verify_roundtrip(src, n);

    /* 0-eb fast path: all values in [-4..3] (z in 0..7) */
    const int16_t small8[8] = {0, -1, 1, -2, 2, -3, 3, -4};
    for (size_t i = 0; i < n; i++) src[i] = small8[(i * 5u + 1u) & 7u];
    verify_roundtrip(src, n);

    /* Prefix-sum extra-bit fast path: all non-zero spanning all HybridUint bins */
    uint32_t rng = 987654321u;
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        int16_t v = (int16_t)(rng >> 16);
        src[i] = (v == 0) ? 1 : v;
    }
    verify_roundtrip(src, n);

    free(src);
}

TEST(hbd_i32_edge_cases_and_mode) {
    const size_t n = 1029;
    int32_t *src = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *dst = (int32_t *)malloc(n * sizeof(int32_t));
    ASSERT_TRUE(src != NULL && dst != NULL);

    /* Consecutive max-width 24-bit values (tot = 88 > 56 fallback) + small values */
    for (size_t i = 0; i < n; i++) {
        if ((i & 7u) < 4u) {
            src[i] = (i & 1u) ? 8388607 : -8388608;
        } else {
            src[i] = (int32_t)((int)(i & 7u) - 5);
        }
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(buf[0], 0x00);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int32_t));

    /* Reject bad mode byte on i32 */
    buf[0] = 0x01;
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, dst, n), RWT_ERR_CORRUPT);
    free(buf);

    /* Single-symbol i32 (eb == 22) */
    for (size_t i = 0; i < n; i++) src[i] = (i & 1u) ? 8388607 : -8388608;
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int32_t));
    free(buf);

    /* All zeros i32 (> ZRUN_MAX = 32767) */
    const size_t big_n = 70000;
    int32_t *zsrc = (int32_t *)calloc(big_n, sizeof(int32_t));
    int32_t *zdst = (int32_t *)malloc(big_n * sizeof(int32_t));
    ASSERT_TRUE(zsrc != NULL && zdst != NULL);
    memset(zdst, 0x5A, big_n * sizeof(int32_t));
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(zsrc, big_n, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, zdst, big_n), RWT_OK);
    ASSERT_MEM_EQ(zsrc, zdst, big_n * sizeof(int32_t));
    free(buf);
    free(zsrc);
    free(zdst);

    free(src);
    free(dst);
}

TEST(extra_buf_truncation_rejected) {
    /* 1. num_nonzero == 1 with eb > 0 and extra_len = 0 */
    int16_t single_eb[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    int16_t dst16[128];
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(single_eb, 8, &buf, &sz), RWT_OK);
    ASSERT_EQ(buf[0], 0x00);
    /* Zero out extra_len (bytes 5..8) */
    buf[5] = 0; buf[6] = 0; buf[7] = 0; buf[8] = 0;
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst16, 8), RWT_ERR_CORRUPT);
    free(buf);

    /* 2. Multi-symbol i16 mode 0x00 with extra_len truncated */
    int16_t multi16[128];
    for (size_t i = 0; i < 128; i++) {
        multi16[i] = (int16_t)((i & 1u) ? (int16_t)(1000 + (int)i) : (int16_t)(-1000 - (int)i));
    }
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(multi16, 128, &buf, &sz), RWT_OK);
    ASSERT_EQ(buf[0], 0x00);
    uint32_t ex = (uint32_t)buf[5] | ((uint32_t)buf[6] << 8) | ((uint32_t)buf[7] << 16) | ((uint32_t)buf[8] << 24);
    ASSERT_TRUE(ex > 4u);
    uint32_t ex_trunc = ex - 2u;
    buf[5] = (uint8_t)(ex_trunc & 0xFFu);
    buf[6] = (uint8_t)((ex_trunc >> 8) & 0xFFu);
    buf[7] = (uint8_t)((ex_trunc >> 16) & 0xFFu);
    buf[8] = (uint8_t)((ex_trunc >> 24) & 0xFFu);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz - 2u, dst16, 128), RWT_ERR_CORRUPT);
    free(buf);

    /* 3. Multi-symbol i32 with extra_len truncated */
    int32_t multi32[128];
    int32_t dst32[128];
    for (size_t i = 0; i < 128; i++) {
        multi32[i] = (i & 1u) ? (100000 + (int32_t)i) : (-100000 - (int32_t)i);
    }
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(multi32, 128, &buf, &sz), RWT_OK);
    ex = (uint32_t)buf[5] | ((uint32_t)buf[6] << 8) | ((uint32_t)buf[7] << 16) | ((uint32_t)buf[8] << 24);
    ASSERT_TRUE(ex > 4u);
    ex_trunc = ex - 2u;
    buf[5] = (uint8_t)(ex_trunc & 0xFFu);
    buf[6] = (uint8_t)((ex_trunc >> 8) & 0xFFu);
    buf[7] = (uint8_t)((ex_trunc >> 16) & 0xFFu);
    buf[8] = (uint8_t)((ex_trunc >> 24) & 0xFFu);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz - 2u, dst32, 128), RWT_ERR_CORRUPT);
    free(buf);
}

TEST(count_exceeds_max_rejected) {
    int16_t dummy16 = 0;
    int32_t dummy32 = 0;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(&dummy16, (size_t)0x20000000u, &buf, &sz), RWT_ERR_UNSUPPORTED);
    ASSERT_TRUE(buf == NULL);
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(&dummy32, (size_t)0x20000000u, &buf, &sz), RWT_ERR_UNSUPPORTED);
    ASSERT_TRUE(buf == NULL);
}

TEST(normalize_near_uniform_full_alphabet) {
    /* Hit all 48 i16 symbols (0..33 values + 34..47 zero-runs) with near-uniform token counts */
    const size_t cap = 65536;
    int16_t *src16 = (int16_t *)calloc(cap, sizeof(int16_t));
    ASSERT_TRUE(src16 != NULL);
    size_t p = 0;
    for (int rep = 0; rep < 2; rep++) {
        for (int s = 0; s < 34; s++) {
            uint16_t z = (s < 8) ? (uint16_t)s : (uint16_t)((1u << (3 + (s - 8) / 2)) | (((uint32_t)((s - 8) & 1)) << (2 + (s - 8) / 2)));
            src16[p++] = (int16_t)((z >> 1) ^ (uint16_t)(-(int16_t)(z & 1u)));
            if (s == 0) src16[p++] = 1; /* separator so single zero doesn't merge */
        }
        for (int r = 1; r <= 14; r++) {
            size_t run = (size_t)1u << r;
            if (p + run + 1 <= cap) {
                p += run; /* zeros already calloc'd */
                src16[p++] = 2;
            }
        }
    }
    verify_roundtrip(src16, p);
    free(src16);

    /* Hit 64 i32 symbols (0..49 values up to bl=23 + 52..65 zero-runs) */
    int32_t *src32 = (int32_t *)calloc(cap, sizeof(int32_t));
    int32_t *dst32 = (int32_t *)malloc(cap * sizeof(int32_t));
    ASSERT_TRUE(src32 != NULL && dst32 != NULL);
    p = 0;
    for (int rep = 0; rep < 2; rep++) {
        for (int s = 0; s < 50; s++) {
            uint32_t z = (s < 8) ? (uint32_t)s : ((1u << (3 + (s - 8) / 2)) | (((uint32_t)((s - 8) & 1)) << (2 + (s - 8) / 2)));
            src32[p++] = (int32_t)((z >> 1) ^ (0u - (z & 1u)));
            if (s == 0) src32[p++] = 1;
        }
        for (int r = 1; r <= 14; r++) {
            size_t run = (size_t)1u << r;
            if (p + run + 1 <= cap) {
                p += run;
                src32[p++] = 2;
            }
        }
    }
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(src32, p, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, dst32, p), RWT_OK);
    ASSERT_MEM_EQ(src32, dst32, p * sizeof(int32_t));
    free(buf);
    free(src32);
    free(dst32);
}

TEST(block_qr_single_huge_outlier) {
    /* 63 small values + 1 huge outlier (32767) per 64-coeff block */
    const size_t n = 1024;
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    int16_t *dst = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src != NULL && dst != NULL);

    for (size_t blk = 0; blk < n; blk += 64) {
        for (size_t i = 0; i < 63; i++) {
            src[blk + i] = (int16_t)((int)(i % 3u) - 1); /* -1, 0, 1 */
        }
        src[blk + 63] = (blk & 64u) ? -32768 : 32767;
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int16_t));

    free(buf);
    free(src);
    free(dst);
}

TEST(huff_fibonacci_deep_tree_kraft_repair) {
    /* Skewed Fibonacci-like frequencies across 18 distinct symbols to force raw Huffman depth > 11 */
    const uint32_t fib[18] = {
        1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584
    };
    const int16_t vals[18] = {
        -16384, 8192, -4096, 2048, -1024, 512, -256, 128, -64,
        32, -16, 8, -4, 3, -3, 2, -2, 1
    };
    size_t n = 0;
    for (int i = 0; i < 18; i++) n += fib[i];
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    int16_t *dst = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src != NULL && dst != NULL);
    size_t pos = 0;
    for (int i = 0; i < 18; i++) {
        for (uint32_t k = 0; k < fib[i]; k++) src[pos++] = vals[i];
    }
    for (size_t i = 0; i < n; i++) {
        size_t j = (i * 2654435761u) % n;
        int16_t tmp = src[i]; src[i] = src[j]; src[j] = tmp;
    }

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs(src, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, sz, dst, n), RWT_OK);
    ASSERT_MEM_EQ(src, dst, n * sizeof(int16_t));

    int32_t *src32 = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *dst32 = (int32_t *)malloc(n * sizeof(int32_t));
    ASSERT_TRUE(src32 != NULL && dst32 != NULL);
    for (size_t i = 0; i < n; i++) src32[i] = (int32_t)src[i];
    free(buf); buf = NULL; sz = 0;
    ASSERT_EQ(rwt_entropy_encode_coeffs_i32(src32, n, &buf, &sz), RWT_OK);
    ASSERT_EQ(buf[0], 0x00u);
    ASSERT_EQ(rwt_entropy_decode_coeffs_i32(buf, sz, dst32, n), RWT_OK);
    ASSERT_MEM_EQ(src32, dst32, n * sizeof(int32_t));

    free(buf);
    free(src);
    free(dst);
    free(src32);
    free(dst32);
}

TEST(block_qr_trailing_bytes_and_nonzero_padding_rejected) {
    int16_t dst[64];

    /* Baseline valid Block Q-R: count=16, all-zero block (bmode=0 -> 2 zero bits, 6 zero pad bits) */
    uint8_t buf[40];
    memset(buf, 0, sizeof(buf));
    buf[0] = 0x01;
    buf[1] = 16; /* orig_count = 16 */
    buf[5] = 1;  /* hdr_r_bytes = 1 */
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, 26, dst, 16), RWT_OK);

    /* 1. Trailing garbage byte after payload (25 + 1 != 27) */
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, 27, dst, 16), RWT_ERR_CORRUPT);

    /* 2. Non-zero trailing padding bit in hdr_r_data (bit 2 set) */
    buf[25] = 0x04u;
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, 26, dst, 16), RWT_ERR_CORRUPT);
    buf[25] = 0x00u;

    /* 3. Unconsumed extra byte inside hdr_r_bytes (hdr_r_bytes = 2 for 2-bit bmode=0) */
    buf[5] = 2;
    ASSERT_EQ(rwt_entropy_decode_coeffs(buf, 27, dst, 16), RWT_ERR_CORRUPT);
    buf[5] = 1;

    /* 4. Valid Dense-QR k=0 for 4 zeros: each q_lane gets 1 bit '1' + 7 zero pad bits */
    uint8_t dense[36];
    memset(dense, 0, sizeof(dense));
    dense[0] = 0x01;
    dense[1] = 4;  /* orig_count = 4 */
    dense[5] = 1;  /* hdr_r_bytes = 1 (bmode=2, k=0 -> 6 bits: 0x02) */
    dense[9] = 1;  /* q_lane_bytes[0] = 1 */
    dense[13] = 1; /* q_lane_bytes[1] = 1 */
    dense[17] = 1; /* q_lane_bytes[2] = 1 */
    dense[21] = 1; /* q_lane_bytes[3] = 1 */
    dense[25] = 0x02u;
    dense[26] = 0x01u;
    dense[27] = 0x01u;
    dense[28] = 0x01u;
    dense[29] = 0x01u;
    ASSERT_EQ(rwt_entropy_decode_coeffs(dense, 30, dst, 4), RWT_OK);

    /* 4a. Trailing garbage byte after dense stream */
    ASSERT_EQ(rwt_entropy_decode_coeffs(dense, 31, dst, 4), RWT_ERR_CORRUPT);

    /* 4b. Non-zero trailing padding bit in q_lane_data[0] */
    dense[26] = 0x03u;
    ASSERT_EQ(rwt_entropy_decode_coeffs(dense, 30, dst, 4), RWT_ERR_CORRUPT);
    dense[26] = 0x01u;

    /* 4c. Non-zero trailing padding bit in q_lane_data[3] */
    dense[29] = 0x81u;
    ASSERT_EQ(rwt_entropy_decode_coeffs(dense, 30, dst, 4), RWT_ERR_CORRUPT);
    dense[29] = 0x01u;

    /* 4d. Unconsumed extra byte inside q_lane_bytes[0] */
    dense[9] = 2;
    dense[26] = 0x01u;
    dense[27] = 0x00u; /* unconsumed byte in lane 0 */
    dense[28] = 0x01u;
    dense[29] = 0x01u;
    dense[30] = 0x01u;
    ASSERT_EQ(rwt_entropy_decode_coeffs(dense, 31, dst, 4), RWT_ERR_CORRUPT);
}

int main(void) {
    TEST_SUITE_BEGIN("entropy");
    RUN_TEST(empty_and_single);
    RUN_TEST(extremes_short_lengths);
    RUN_TEST(all_zeros_64k);
    RUN_TEST(sparse_wavelet_64k);
    RUN_TEST(hbd_i32_roundtrip);
    RUN_TEST(hbd_i32_out_of_range_rejected);
    RUN_TEST(corrupt_and_truncated_rejected);
    RUN_TEST(block_qr_dense_and_escape);
    RUN_TEST(block_qr_allzero_sparse_and_tails);
    RUN_TEST(block_qr_corrupt_and_truncated_rejected);
    RUN_TEST(block_qr_trailing_bytes_and_nonzero_padding_rejected);
    RUN_TEST(single_symbol_and_fastpaths_i16);
    RUN_TEST(hbd_i32_edge_cases_and_mode);
    RUN_TEST(extra_buf_truncation_rejected);
    RUN_TEST(count_exceeds_max_rejected);
    RUN_TEST(normalize_near_uniform_full_alphabet);
    RUN_TEST(block_qr_single_huge_outlier);
    RUN_TEST(huff_fibonacci_deep_tree_kraft_repair);
    return TEST_SUITE_END();
}
