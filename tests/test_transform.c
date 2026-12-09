/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"
#include "test_harness.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void check_ycocg_exact(uint32_t w, uint32_t h, uint8_t ch) {
    size_t npix = (size_t)w * h;
    uint8_t *src = (uint8_t *)calloc(npix, ch);
    uint8_t *dst = (uint8_t *)malloc(npix * ch);
    int16_t *y = (int16_t *)malloc(npix * sizeof(int16_t));
    int16_t *co = (int16_t *)malloc(npix * sizeof(int16_t));
    int16_t *cg = (int16_t *)malloc(npix * sizeof(int16_t));
    int16_t *a = (ch == 4) ? (int16_t *)malloc(npix * sizeof(int16_t)) : NULL;
    ASSERT_TRUE(src && dst && y && co && cg && (ch != 4 || a));

    uint32_t rng = 42u + w * 13u + h * 7u;
    for (size_t i = 0; i < npix * ch; i++) {
        rng = rng * 1664525u + 1013904223u;
        src[i] = (uint8_t)(rng >> 24);
    }

    rwt_rgb_to_ycocg_r(src, w, h, w * ch, ch, y, co, cg, a);
    rwt_ycocg_r_to_rgb(y, co, cg, a, w, h, w * ch, ch, dst);

    ASSERT_MEM_EQ(src, dst, npix * ch);

    free(src);
    free(dst);
    free(y);
    free(co);
    free(cg);
    free(a);
}

static void check_wavelet53_exact(uint32_t w, uint32_t h, uint8_t levels) {
    size_t n = (size_t)w * h;
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    int16_t *buf = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src && buf);

    uint32_t rng = 987654321u ^ (w * 31u + h * 17u);
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        src[i] = (int16_t)(((int32_t)(rng >> 24)) - 128);
    }
    memcpy(buf, src, n * sizeof(int16_t));

    ASSERT_EQ(rwt_wavelet_forward_2d(buf, w, h, levels, RWT_WAVELET_53), RWT_OK);
    ASSERT_EQ(rwt_wavelet_inverse_2d(buf, w, h, levels, RWT_WAVELET_53), RWT_OK);

    ASSERT_MEM_EQ(buf, src, n * sizeof(int16_t));

    free(src);
    free(buf);
}

TEST(ycocg_r_rgb_and_rgba_exact) {
    check_ycocg_exact(1, 1, 3);
    check_ycocg_exact(17, 19, 3);
    check_ycocg_exact(256, 256, 3);
    check_ycocg_exact(127, 93, 4);
}

TEST(wavelet53_odd_and_power2_exact) {
    uint32_t sizes[][2] = {{1, 1}, {2, 2}, {3, 5}, {17, 31}, {64, 64}, {255, 199}, {256, 256}};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        check_wavelet53_exact(sizes[i][0], sizes[i][1], 3);
    }
    check_wavelet53_exact(256, 256, 5);
    check_wavelet53_exact(64, 64, 9);
}

TEST(wavelet53_i32_levels_above_8_exact) {
    const uint32_t w = 64, h = 64;
    size_t n = (size_t)w * h;
    int32_t *src = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *buf = (int32_t *)malloc(n * sizeof(int32_t));
    ASSERT_TRUE(src && buf);

    uint32_t rng = 0x51525354u;
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        src[i] = (int32_t)((rng >> 16) - 32768);
    }
    memcpy(buf, src, n * sizeof(int32_t));

    ASSERT_EQ(rwt_wavelet_forward_2d_i32(buf, w, h, 9, RWT_WAVELET_53), RWT_OK);
    ASSERT_EQ(rwt_wavelet_inverse_2d_i32(buf, w, h, 9, RWT_WAVELET_53), RWT_OK);
    ASSERT_MEM_EQ(buf, src, n * sizeof(int32_t));

    free(src);
    free(buf);
}

TEST(wavelet97_continuous_float_psnr) {
    const uint32_t w = 256, h = 256;
    size_t n = (size_t)w * h;
    int16_t *src = (int16_t *)malloc(n * sizeof(int16_t));
    int16_t *buf = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(src && buf);

    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            double v = 128.0 + 90.0 * sin(x * 0.05) * cos(y * 0.04);
            src[(size_t)y * w + x] = (int16_t)v;
        }
    }
    memcpy(buf, src, n * sizeof(int16_t));

    ASSERT_EQ(rwt_wavelet_forward_2d(buf, w, h, 3, RWT_WAVELET_97), RWT_OK);
    ASSERT_EQ(rwt_wavelet_inverse_2d(buf, w, h, 3, RWT_WAVELET_97), RWT_OK);

    double sse = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)buf[i] - (double)src[i];
        sse += d * d;
    }
    double psnr = (sse == 0.0) ? 999.0 : 10.0 * log10((255.0 * 255.0) / (sse / (double)n));
    ASSERT_GT(psnr, 50.0);

    free(src);
    free(buf);
}

TEST(wavelet_heap_fallback_512_exact_and_status) {
    /* 300x300 = 90000 > 65536 TLS cap: exercises heap-allocated scratch path. */
    check_wavelet53_exact(300, 300, 3);

    const uint32_t w = 300, h = 300;
    size_t n = (size_t)w * h;
    int32_t *src = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *buf = (int32_t *)malloc(n * sizeof(int32_t));
    ASSERT_TRUE(src && buf);
    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        src[i] = (int32_t)((rng >> 16) - 32768);
    }
    memcpy(buf, src, n * sizeof(int32_t));
    ASSERT_EQ(rwt_wavelet_forward_2d_i32(buf, w, h, 3, RWT_WAVELET_53), RWT_OK);
    ASSERT_EQ(rwt_wavelet_inverse_2d_i32(buf, w, h, 3, RWT_WAVELET_53), RWT_OK);
    ASSERT_MEM_EQ(buf, src, n * sizeof(int32_t));
    free(src);
    free(buf);
}

TEST(adversarial_extreme_i32_and_i16_no_ub) {
    const uint32_t w = 32, h = 32;
    size_t n = (size_t)w * h;

    /* 1. int16 dequantize_plane with extreme qstep=65535 and levels > 8 */
    int16_t *p16 = (int16_t *)malloc(n * sizeof(int16_t));
    ASSERT_TRUE(p16 != NULL);
    for (size_t i = 0; i < n; i++) {
        p16[i] = (i & 1u) ? INT16_MAX : INT16_MIN;
    }
    rwt_dequantize_plane(p16, w, h, 12, 65535u, 1, RWT_WAVELET_97);
    ASSERT_EQ(rwt_wavelet_inverse_2d(p16, w, h, 12, RWT_WAVELET_53), RWT_OK);
    free(p16);

    /* 2. int32 MED unpack + dequantize_plane_i32 (qstep=65535, levels=12) + inverse 5/3 + YCoCg-R -> RGB16 */
    int32_t *lin = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *py = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *pco = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *pcg = (int32_t *)malloc(n * sizeof(int32_t));
    int32_t *pa = (int32_t *)malloc(n * sizeof(int32_t));
    uint16_t *dst16 = (uint16_t *)malloc(n * 4u * sizeof(uint16_t));
    ASSERT_TRUE(lin && py && pco && pcg && pa && dst16);

    for (size_t i = 0; i < n; i++) {
        lin[i] = (i % 3u == 0u) ? INT32_MAX : ((i % 3u == 1u) ? INT32_MIN : 0x40000000);
    }
    rwt_subband_unpack_with_med_i32(lin, w, h, 3, py);
    rwt_dequantize_plane_i32(py, w, h, 12, 65535u, 1, RWT_WAVELET_97, 16);
    ASSERT_EQ(rwt_wavelet_inverse_2d_i32(py, w, h, 3, RWT_WAVELET_53), RWT_OK);

    for (size_t i = 0; i < n; i++) {
        py[i] = (i & 1u) ? INT32_MAX : INT32_MIN;
        pco[i] = (i & 2u) ? INT32_MAX : INT32_MIN;
        pcg[i] = (i & 4u) ? INT32_MIN : INT32_MAX;
        pa[i] = (i & 1u) ? INT32_MAX : INT32_MIN;
    }
    ASSERT_EQ(rwt_wavelet_inverse_2d_i32(pco, w, h, 3, RWT_WAVELET_53), RWT_OK);
    rwt_ycocg_r_to_rgb16_i32(py, pco, pcg, pa, w, h, w * 4u, 4, 16, 0, 0, dst16);
    rwt_ycocg_r_to_rgb16_i32(py, pco, pcg, NULL, w, h, w * 3u, 3, 16, 1, 0, dst16);
    for (size_t i = 0; i < n * 3u; i++) {
        ASSERT_NE(dst16[i] & 0x7C00u, 0x7C00u);
    }

    free(lin);
    free(py);
    free(pco);
    free(pcg);
    free(pa);
    free(dst16);
}

int main(void) {
    TEST_SUITE_BEGIN("transform");
    RUN_TEST(ycocg_r_rgb_and_rgba_exact);
    RUN_TEST(wavelet53_odd_and_power2_exact);
    RUN_TEST(wavelet53_i32_levels_above_8_exact);
    RUN_TEST(wavelet97_continuous_float_psnr);
    RUN_TEST(wavelet_heap_fallback_512_exact_and_status);
    RUN_TEST(adversarial_extreme_i32_and_i16_no_ub);
    return TEST_SUITE_END();
}
