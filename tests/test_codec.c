/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"
#include "test_harness.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double compute_psnr(const rwt_image_t *a, const rwt_image_t *b) {
    size_t n = (size_t)a->width * (size_t)a->height * (size_t)a->channels;
    double sse = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a->data[i] - (double)b->data[i];
        sse += d * d;
    }
    if (sse == 0.0) return 999.99;
    return 10.0 * log10((255.0 * 255.0) / (sse / (double)n));
}

static rwt_image_t make_gradient_image(uint32_t w, uint32_t h, uint8_t ch) {
    rwt_image_t img;
    memset(&img, 0, sizeof(img));
    img.width = w;
    img.height = h;
    img.channels = ch;
    img.bit_depth = 8;
    img.data = (uint8_t *)malloc((size_t)w * h * ch);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t idx = ((size_t)y * w + x) * ch;
            img.data[idx + 0] = (uint8_t)((x * 3 + y * 2) & 255);
            if (ch >= 2) img.data[idx + 1] = (uint8_t)((x * 5 + y * 7 + 40) & 255);
            if (ch >= 3) img.data[idx + 2] = (uint8_t)((x * 11 - y * 3 + 120) & 255);
            if (ch == 4) img.data[idx + 3] = (uint8_t)((x + y) & 255);
        }
    }
    return img;
}

static rwt_image_t make_ui_image(uint32_t w, uint32_t h, uint8_t ch) {
    rwt_image_t img;
    memset(&img, 0, sizeof(img));
    img.width = w;
    img.height = h;
    img.channels = ch;
    img.bit_depth = 8;
    img.data = (uint8_t *)malloc((size_t)w * h * ch);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t idx = ((size_t)y * w + x) * ch;
            uint8_t r = 30, g = 34, b = 42, a = 255;
            if (x < 64) {
                r = 40; g = 46; b = 58;
            } else if (y < 32) {
                r = 50; g = 58; b = 72;
            } else if (x >= 100 && x < 220 && y >= 60 && y < 180) {
                if (x == 100 || x == 219 || y == 60 || y == 179) {
                    r = 95; g = 165; b = 250;
                } else {
                    r = 44; g = 49; b = 60;
                }
            }
            img.data[idx + 0] = r;
            img.data[idx + 1] = g;
            img.data[idx + 2] = b;
            if (ch == 4) img.data[idx + 3] = a;
        }
    }
    return img;
}

static void check_lossless(const rwt_image_t *img, uint16_t tile_size, uint32_t threads) {
    rwt_encode_opts_t eopts = rwt_default_encode_opts();
    eopts.quality = 100;
    eopts.tile_size = tile_size;
    eopts.threads = threads;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(img, &eopts, &buf, &sz), RWT_OK);
    ASSERT_TRUE(buf != NULL && sz > RWT_HEADER_SIZE);

    rwt_info_t info;
    ASSERT_EQ(rwt_probe(buf, sz, &info), RWT_OK);
    ASSERT_EQ(info.width, img->width);
    ASSERT_EQ(info.height, img->height);
    ASSERT_EQ(info.channels, img->channels);
    ASSERT_TRUE((info.flags & RWT_FLAG_LOSSLESS) != 0);

    rwt_decode_opts_t dopts = rwt_default_decode_opts();
    dopts.threads = threads;
    rwt_image_t dec;
    ASSERT_EQ(rwt_decode(buf, sz, &dopts, &dec), RWT_OK);
    ASSERT_EQ(dec.width, img->width);
    ASSERT_EQ(dec.height, img->height);
    ASSERT_EQ(dec.channels, img->channels);
    ASSERT_MEM_EQ(img->data, dec.data, (size_t)img->width * img->height * img->channels);

    rwt_image_free(&dec);
    free(buf);
}

static void check_lossy(const rwt_image_t *img, uint8_t quality, uint8_t wavelet, double min_psnr) {
    rwt_encode_opts_t eopts = rwt_default_encode_opts();
    eopts.quality = quality;
    eopts.wavelet_type = wavelet;
    eopts.threads = 2;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(img, &eopts, &buf, &sz), RWT_OK);

    rwt_decode_opts_t dopts = rwt_default_decode_opts();
    dopts.threads = 2;
    rwt_image_t dec;
    ASSERT_EQ(rwt_decode(buf, sz, &dopts, &dec), RWT_OK);
    ASSERT_GT(compute_psnr(img, &dec), min_psnr);

    rwt_image_free(&dec);
    free(buf);
}

static void check_roi(const rwt_image_t *img, uint8_t quality, uint16_t tile_size, rwt_rect_t roi) {
    rwt_encode_opts_t eopts = rwt_default_encode_opts();
    eopts.quality = quality;
    eopts.tile_size = tile_size;
    eopts.threads = 2;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(img, &eopts, &buf, &sz), RWT_OK);

    rwt_decode_opts_t dopts = rwt_default_decode_opts();
    dopts.threads = 2;

    rwt_image_t full_dec;
    ASSERT_EQ(rwt_decode(buf, sz, &dopts, &full_dec), RWT_OK);

    rwt_image_t roi_dec;
    ASSERT_EQ(rwt_decode_region(buf, sz, roi, &dopts, &roi_dec), RWT_OK);
    ASSERT_EQ(roi_dec.width, roi.width);
    ASSERT_EQ(roi_dec.height, roi.height);
    ASSERT_EQ(roi_dec.channels, img->channels);

    for (uint32_t y = 0; y < roi.height; y++) {
        const uint8_t *exp = full_dec.data + ((size_t)(roi.y + y) * full_dec.width + roi.x) * full_dec.channels;
        const uint8_t *got = roi_dec.data + (size_t)y * roi_dec.width * roi_dec.channels;
        ASSERT_MEM_EQ(exp, got, (size_t)roi.width * roi_dec.channels);
    }

    rwt_image_free(&full_dec);
    rwt_image_free(&roi_dec);
    free(buf);
}

TEST(lossless_and_lossy_8bit_rgb_rgba) {
    rwt_image_t img_1x1 = make_gradient_image(1, 1, 3);
    check_lossless(&img_1x1, 64, 1);
    rwt_image_free(&img_1x1);

    rwt_image_t img_odd = make_gradient_image(317, 271, 3);
    check_lossless(&img_odd, 128, 1);
    check_lossless(&img_odd, 128, 4);
    check_lossy(&img_odd, 85, RWT_WAVELET_53, 30.0);
    check_lossy(&img_odd, 85, RWT_WAVELET_97, 30.0);
    rwt_image_free(&img_odd);

    rwt_image_t img_rgba = make_gradient_image(259, 131, 4);
    check_lossless(&img_rgba, 128, 2);
    check_lossy(&img_rgba, 85, RWT_WAVELET_53, 30.0);
    rwt_image_free(&img_rgba);
}

TEST(ui_palette_bypass_rgb_rgba) {
    rwt_image_t img_ui = make_ui_image(512, 300, 3);
    check_lossless(&img_ui, 256, 2);
    check_lossy(&img_ui, 85, RWT_WAVELET_53, 38.0);
    check_lossy(&img_ui, 85, RWT_WAVELET_97, 36.0);
    rwt_image_free(&img_ui);

    rwt_image_t img_ui_rgba = make_ui_image(300, 260, 4);
    check_lossless(&img_ui_rgba, 256, 2);
    check_roi(&img_ui_rgba, 100, 128, (rwt_rect_t){100, 100, 160, 140});
    rwt_image_free(&img_ui_rgba);
}

TEST(roi_partial_and_bounds_rejection) {
    rwt_image_t img = make_gradient_image(400, 320, 3);
    check_roi(&img, 85, 128, (rwt_rect_t){10, 20, 80, 70});
    check_roi(&img, 85, 128, (rwt_rect_t){100, 100, 180, 150});
    check_roi(&img, 100, 128, (rwt_rect_t){350, 280, 50, 40});

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, NULL, &buf, &sz), RWT_OK);
    rwt_image_t bad_roi;
    ASSERT_EQ(rwt_decode_region(buf, sz, (rwt_rect_t){380, 0, 50, 50}, NULL, &bad_roi), RWT_ERR_INVALID_ARG);
    ASSERT_EQ(rwt_decode_region(buf, sz, (rwt_rect_t){0, 0, 0, 50}, NULL, &bad_roi), RWT_ERR_INVALID_ARG);
    free(buf);
    rwt_image_free(&img);
}

TEST(aligned_roi_zero_copy) {
    rwt_image_t img = make_gradient_image(384, 320, 3);
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 100;
    eo.tile_size = 128;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    /* Aligned 2x2 tile ROI, mixed ROI, and full-image ROI on both 1T and MT */
    rwt_rect_t rects[3] = {
        {128, 128, 256, 192},
        {64, 64, 256, 200},
        {0, 0, 384, 320},
    };
    for (size_t ri = 0; ri < 3; ri++) {
        for (uint32_t t = 0; t <= 1; t++) {
            rwt_decode_opts_t dopts = {t, false, false};
            rwt_image_t got;
            ASSERT_EQ(rwt_decode_region(buf, sz, rects[ri], &dopts, &got), RWT_OK);
            ASSERT_EQ(got.width, rects[ri].width);
            ASSERT_EQ(got.height, rects[ri].height);
            for (uint32_t y = 0; y < rects[ri].height; y++) {
                const uint8_t *exp = img.data + ((size_t)(rects[ri].y + y) * img.width + rects[ri].x) * 3;
                const uint8_t *row = got.data + (size_t)y * got.width * 3;
                ASSERT_MEM_EQ(exp, row, (size_t)got.width * 3);
            }
            rwt_image_free(&got);
        }
    }

    free(buf);
    rwt_image_free(&img);
}

TEST(scaled_multiresolution_decode) {
    rwt_image_t img = make_gradient_image(400, 320, 3);
    rwt_encode_opts_t eopts = rwt_default_encode_opts();
    eopts.quality = 85;
    eopts.wavelet_type = RWT_WAVELET_97;
    eopts.tile_size = 128;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eopts, &buf, &sz), RWT_OK);

    for (uint8_t shift = 1; shift <= 3; shift++) {
        rwt_image_t thumb;
        ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &thumb), RWT_OK);
        ASSERT_GT(thumb.width, 0);
        ASSERT_GT(thumb.height, 0);
        ASSERT_LE(thumb.width, img.width);
        ASSERT_LE(thumb.height, img.height);
        ASSERT_EQ(thumb.channels, img.channels);
        rwt_image_free(&thumb);
    }

    free(buf);
    rwt_image_free(&img);
}

TEST(dag_auxiliary_metadata_lookup) {
    rwt_image_t img = make_gradient_image(160, 120, 3);
    const uint8_t exif_payload[] = "Exif\0\0RansetCameraTestMetadata";
    const uint8_t icc_payload[] = "ICC_SRGB_PROFILE_DUMMY_DATA_0123456789";
    const uint8_t depth_payload[] = {10, 20, 30, 40, 50, 60, 70, 80};
    rwt_aux_chunk_t aux[3] = {
        {RWT_CHUNK_META, RWT_EDGE_META, RWT_META_EXIF, exif_payload, (uint32_t)sizeof(exif_payload)},
        {RWT_CHUNK_META, RWT_EDGE_META, RWT_META_ICC, icc_payload, (uint32_t)sizeof(icc_payload)},
        {RWT_CHUNK_DEPTH, RWT_EDGE_DEPTH, 0, depth_payload, (uint32_t)sizeof(depth_payload)},
    };

    uint8_t *buf = NULL;
    size_t sz = 0;
    rwt_encode_opts_t eopts = rwt_default_encode_opts();
    eopts.quality = 100;
    ASSERT_EQ(rwt_encode_with_aux(&img, &eopts, aux, 3, &buf, &sz), RWT_OK);

    const uint8_t *p = NULL;
    uint32_t ps = 0;
    ASSERT_EQ(rwt_find_aux_chunk(buf, sz, RWT_EDGE_META, RWT_META_EXIF, &p, &ps), RWT_OK);
    ASSERT_EQ(ps, sizeof(exif_payload));
    ASSERT_MEM_EQ(p, exif_payload, ps);

    ASSERT_EQ(rwt_find_aux_chunk(buf, sz, RWT_EDGE_META, RWT_META_ICC, &p, &ps), RWT_OK);
    ASSERT_EQ(ps, sizeof(icc_payload));
    ASSERT_MEM_EQ(p, icc_payload, ps);

    ASSERT_EQ(rwt_find_aux_chunk(buf, sz, RWT_EDGE_DEPTH, 0, &p, &ps), RWT_OK);
    ASSERT_EQ(ps, sizeof(depth_payload));
    ASSERT_MEM_EQ(p, depth_payload, ps);

    ASSERT_NE(rwt_find_aux_chunk(buf, sz, RWT_EDGE_META, RWT_META_XMP, &p, &ps), RWT_OK);

    rwt_image_free(&img);
    free(buf);
}

TEST(high_bit_depth_10_12_16_grid) {
    const uint8_t bds[3] = {10, 12, 16};
    const uint8_t chs[3] = {1, 3, 4};

    for (int bi = 0; bi < 3; bi++) {
        uint8_t bd = bds[bi];
        uint32_t maxv = (1u << bd) - 1u;
        for (int ci = 0; ci < 3; ci++) {
            uint8_t ch = chs[ci];
            uint32_t hw = 263, hh = 139;
            size_t n = (size_t)hw * hh * ch;
            uint16_t *px = (uint16_t *)malloc(n * sizeof(uint16_t));
            ASSERT_TRUE(px != NULL);

            for (uint32_t y = 0; y < hh; y++) {
                for (uint32_t x = 0; x < hw; x++) {
                    for (uint8_t c = 0; c < ch; c++) {
                        uint16_t v = (x < 32 && y < 32)
                            ? (((x ^ y ^ c) & 1u) ? (uint16_t)maxv : 0u)
                            : (uint16_t)(((x * 131u + y * 257u + c * 977u) + ((x * y) & 255u)) & maxv);
                        px[((size_t)y * hw + x) * ch + c] = v;
                    }
                }
            }

            rwt_image_t im = {hw, hh, ch, bd, (uint8_t *)(void *)px, 0};
            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = 100;
            eo.tile_size = 128;

            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&im, &eo, &buf, &sz), RWT_OK);

            rwt_image_t dec;
            ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
            ASSERT_EQ(dec.bit_depth, bd);
            ASSERT_EQ(dec.channels, ch);
            ASSERT_MEM_EQ(px, dec.data, n * sizeof(uint16_t));

            rwt_rect_t roi = {100, 60, 90, 55};
            rwt_image_t roi_dec;
            ASSERT_EQ(rwt_decode_region(buf, sz, roi, NULL, &roi_dec), RWT_OK);
            const uint16_t *r16 = (const uint16_t *)(const void *)roi_dec.data;
            for (uint32_t ry = 0; ry < roi.height; ry++) {
                for (uint32_t rx = 0; rx < roi.width; rx++) {
                    for (uint8_t c = 0; c < ch; c++) {
                        ASSERT_EQ(r16[((size_t)ry * roi.width + rx) * ch + c],
                                  px[((size_t)(roi.y + ry) * hw + (roi.x + rx)) * ch + c]);
                    }
                }
            }

            rwt_image_free(&roi_dec);
            rwt_image_free(&dec);
            free(buf);
            free(px);
        }
    }
}

TEST(float16_lossless_and_lossy_finite_clamp) {
    const uint32_t fw = 128, fh = 96;
    size_t fn = (size_t)fw * fh * 3;
    uint16_t *f16 = (uint16_t *)malloc(fn * sizeof(uint16_t));
    ASSERT_TRUE(f16 != NULL);

    const uint16_t edges[10] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x3C00,
        0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0x7E01,
    };
    for (size_t i = 0; i < fn; i++) {
        f16[i] = (i < 10) ? edges[i] : (uint16_t)(0x3800u + (i * 17u) % 0x1800u);
    }

    rwt_image_t im = {fw, fh, 3, 16, (uint8_t *)(void *)f16, 1};
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 100;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&im, &eo, &buf, &sz), RWT_OK);

    rwt_image_t dec;
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
    ASSERT_EQ(dec.is_float, 1);
    ASSERT_MEM_EQ(f16, dec.data, fn * sizeof(uint16_t));
    rwt_image_free(&dec);
    free(buf);

    for (size_t i = 0; i < fn; i++) {
        f16[i] = (uint16_t)(0x3800u + (i * 13u) % 0x1400u);
    }
    eo.quality = 85;
    eo.wavelet_type = RWT_WAVELET_97;
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_encode(&im, &eo, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);

    const uint16_t *out_f = (const uint16_t *)(const void *)dec.data;
    for (size_t i = 0; i < fn; i++) {
        ASSERT_NE(out_f[i] & 0x7C00u, 0x7C00u);
    }

    rwt_image_free(&dec);
    free(buf);
    free(f16);
}

TEST(nested_depth_dag_roundtrip) {
    const uint32_t dw = 128, dh = 96;
    uint16_t *depth = (uint16_t *)malloc((size_t)dw * dh * sizeof(uint16_t));
    ASSERT_TRUE(depth != NULL);
    for (uint32_t y = 0; y < dh; y++) {
        for (uint32_t x = 0; x < dw; x++) {
            depth[y * dw + x] = (uint16_t)(500u + x * 40u + y * 30u);
        }
    }

    rwt_image_t im_d = {dw, dh, 1, 16, (uint8_t *)(void *)depth, 0};
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 100;
    uint8_t *dbuf = NULL;
    size_t dsz = 0;
    ASSERT_EQ(rwt_encode(&im_d, &eo, &dbuf, &dsz), RWT_OK);

    rwt_image_t im_rgb = make_gradient_image(256, 192, 3);
    rwt_aux_chunk_t aux_d = {RWT_CHUNK_DEPTH, RWT_EDGE_DEPTH, RWT_DEPTH_PRIMARY, dbuf, (uint32_t)dsz};
    eo.quality = 85;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode_with_aux(&im_rgb, &eo, &aux_d, 1, &buf, &sz), RWT_OK);

    const uint8_t *found_ptr = NULL;
    uint32_t found_sz = 0;
    ASSERT_EQ(rwt_find_aux_chunk(buf, sz, RWT_EDGE_DEPTH, RWT_DEPTH_PRIMARY, &found_ptr, &found_sz), RWT_OK);

    rwt_image_t dec_d;
    ASSERT_EQ(rwt_decode(found_ptr, found_sz, NULL, &dec_d), RWT_OK);
    ASSERT_EQ(dec_d.width, dw);
    ASSERT_EQ(dec_d.height, dh);
    ASSERT_EQ(dec_d.channels, 1);
    ASSERT_EQ(dec_d.bit_depth, 16);
    ASSERT_MEM_EQ(depth, dec_d.data, (size_t)dw * dh * sizeof(uint16_t));

    rwt_image_free(&dec_d);
    rwt_image_free(&im_rgb);
    free(buf);
    free(dbuf);
    free(depth);
}

TEST(tile_size_512_heap_fallback) {
    rwt_image_t img = make_gradient_image(530, 520, 3);
    check_lossless(&img, 512, 1);

    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 85;
    eo.tile_size = 512;
    eo.wavelet_type = RWT_WAVELET_97;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    rwt_image_t dec;
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
    ASSERT_GT(compute_psnr(&img, &dec), 30.0);
    rwt_image_free(&dec);
    free(buf);
    rwt_image_free(&img);

    uint32_t w = 520, h = 515;
    size_t n = (size_t)w * h;
    uint16_t *px = (uint16_t *)malloc(n * sizeof(uint16_t));
    ASSERT_TRUE(px != NULL);
    for (size_t i = 0; i < n; i++) px[i] = (uint16_t)((i * 257u) & 0xFFFFu);
    rwt_image_t im16 = {w, h, 1, 16, (uint8_t *)(void *)px, 0};
    eo = rwt_default_encode_opts();
    eo.quality = 100;
    eo.tile_size = 512;
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_encode(&im16, &eo, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
    ASSERT_MEM_EQ(px, dec.data, n * sizeof(uint16_t));
    rwt_image_free(&dec);
    free(buf);
    free(px);
}

TEST(single_channel_and_16bit_palette_and_lossy) {
    uint32_t w = 277, h = 193;
    uint8_t *mask8 = (uint8_t *)malloc((size_t)w * h);
    ASSERT_TRUE(mask8 != NULL);
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++)
            mask8[y * w + x] = (uint8_t)(((x / 32) + (y / 32) * 3) & 15);
    rwt_image_t im_m8 = {w, h, 1, 8, mask8, 0};
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 100;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&im_m8, &eo, &buf, &sz), RWT_OK);
    rwt_image_t dec;
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
    ASSERT_EQ(dec.channels, 1);
    ASSERT_EQ(dec.bit_depth, 8);
    ASSERT_MEM_EQ(mask8, dec.data, (size_t)w * h);
    rwt_image_free(&dec);
    free(buf);
    free(mask8);

    uint16_t *pal16 = (uint16_t *)malloc((size_t)w * h * sizeof(uint16_t));
    ASSERT_TRUE(pal16 != NULL);
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++)
            pal16[y * w + x] = (uint16_t)(1000u + (((x / 32) + (y / 32)) & 15u) * 2048u);
    rwt_image_t im_p16 = {w, h, 1, 16, (uint8_t *)(void *)pal16, 0};
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_encode(&im_p16, &eo, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
    ASSERT_MEM_EQ(pal16, dec.data, (size_t)w * h * sizeof(uint16_t));
    rwt_image_free(&dec);
    free(buf);
    free(pal16);

    uint32_t hw = 160, hh = 120;
    size_t n = (size_t)hw * hh * 3;
    uint16_t *hdr = (uint16_t *)malloc(n * sizeof(uint16_t));
    ASSERT_TRUE(hdr != NULL);
    for (uint32_t y = 0; y < hh; y++) {
        for (uint32_t x = 0; x < hw; x++) {
            size_t idx = ((size_t)y * hw + x) * 3;
            hdr[idx + 0] = (uint16_t)((x * 400u + y * 200u) & 0xFFFFu);
            hdr[idx + 1] = (uint16_t)((x * 250u + y * 350u) & 0xFFFFu);
            hdr[idx + 2] = (uint16_t)((x * 150u + y * 500u) & 0xFFFFu);
        }
    }
    rwt_image_t im_hdr = {hw, hh, 3, 16, (uint8_t *)(void *)hdr, 0};
    eo.quality = 85;
    eo.wavelet_type = RWT_WAVELET_97;
    buf = NULL;
    sz = 0;
    ASSERT_EQ(rwt_encode(&im_hdr, &eo, &buf, &sz), RWT_OK);
    ASSERT_EQ(rwt_decode(buf, sz, NULL, &dec), RWT_OK);
    ASSERT_EQ(dec.bit_depth, 16);
    ASSERT_EQ(dec.channels, 3);
    rwt_image_free(&dec);
    free(buf);
    free(hdr);
}

TEST(split_hf_deblock_and_mt_determinism) {
    uint32_t w = 320, h = 300;
    size_t nbytes = (size_t)w * h * 3;
    uint8_t *px = (uint8_t *)malloc(nbytes);
    ASSERT_TRUE(px != NULL);
    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < nbytes; i++) {
        rng = rng * 1664525u + 1013904223u;
        px[i] = (uint8_t)(rng >> 24);
    }
    rwt_image_t img = {w, h, 3, 8, px, 0};

    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 45;
    eo.tile_size = 128;
    eo.wavelet_type = RWT_WAVELET_97;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    for (int db = 0; db <= 1; db++) {
        rwt_decode_opts_t d1 = {1, db != 0, false};
        rwt_decode_opts_t dm = {0, db != 0, false};
        rwt_image_t o1, om;
        ASSERT_EQ(rwt_decode(buf, sz, &d1, &o1), RWT_OK);
        ASSERT_EQ(rwt_decode(buf, sz, &dm, &om), RWT_OK);
        ASSERT_MEM_EQ(o1.data, om.data, nbytes);
        rwt_image_free(&o1);
        rwt_image_free(&om);
    }

    for (uint8_t shift = 0; shift <= 4; shift++) {
        rwt_image_t sc;
        ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &sc), RWT_OK);
        ASSERT_GT(sc.width, 0);
        ASSERT_GT(sc.height, 0);
        rwt_image_free(&sc);
    }

    free(buf);
    free(px);
}

TEST(invalid_api_arguments_rejected) {
    uint8_t dummy[64] = {0};
    uint8_t *buf = NULL;
    size_t sz = 0;

    ASSERT_EQ(rwt_encode(NULL, NULL, &buf, &sz), RWT_ERR_INVALID_ARG);

    rwt_image_t bad_w = {0, 16, 3, 8, dummy, 0};
    ASSERT_EQ(rwt_encode(&bad_w, NULL, &buf, &sz), RWT_ERR_INVALID_ARG);

    rwt_image_t bad_ch = {8, 8, 2, 8, dummy, 0};
    ASSERT_EQ(rwt_encode(&bad_ch, NULL, &buf, &sz), RWT_ERR_UNSUPPORTED);

    rwt_image_t bad_bd = {8, 8, 3, 14, dummy, 0};
    ASSERT_EQ(rwt_encode(&bad_bd, NULL, &buf, &sz), RWT_ERR_UNSUPPORTED);

    rwt_image_t bad_fp = {8, 8, 3, 8, dummy, 1};
    ASSERT_EQ(rwt_encode(&bad_fp, NULL, &buf, &sz), RWT_ERR_UNSUPPORTED);

    rwt_image_t overflow_img = {UINT32_MAX, UINT32_MAX, 3, 8, dummy, 0};
    ASSERT_EQ(rwt_encode(&overflow_img, NULL, &buf, &sz), RWT_ERR_INVALID_ARG);

    rwt_info_t info;
    ASSERT_NE(rwt_probe(NULL, 0, &info), RWT_OK);
    ASSERT_NE(rwt_probe(dummy, 8, &info), RWT_OK);
}

TEST(corrupt_tile_stream_size_overflow_rejected) {
    rwt_image_t img = make_gradient_image(64, 64, 3);
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 85;
    eo.tile_size = 64;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    rwt_container_view_t view;
    ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
    ASSERT_TRUE(view.info.chunk_count >= 1);
    uint64_t tile_off = view.chunks[0].payload_offset;
    rwt_container_close(&view);

    /* Overwrite first plane's sz_ll with 0xFFFFFFFF to test 32-bit wrap-around guard */
    uint8_t *mut = (uint8_t *)malloc(sz);
    ASSERT_TRUE(mut != NULL);
    memcpy(mut, buf, sz);
    mut[tile_off + 12] = 0xFF;
    mut[tile_off + 13] = 0xFF;
    mut[tile_off + 14] = 0xFF;
    mut[tile_off + 15] = 0xFF;

    rwt_image_t out;
    ASSERT_EQ(rwt_decode(mut, sz, NULL, &out), RWT_ERR_CORRUPT);
    ASSERT_EQ(rwt_decode_scaled(mut, sz, 1, NULL, &out), RWT_ERR_CORRUPT);

    free(mut);
    free(buf);
    rwt_image_free(&img);
}

TEST(corrupt_truncation_and_bitflip_fuzz) {
    rwt_image_t img = make_gradient_image(140, 140, 3);
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 85;
    eo.tile_size = 64;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    size_t cut_points[] = {0, 1, 4, 32, 63, 64, 80, 128, 256, sz / 4, sz / 2, sz - 1};
    for (size_t i = 0; i < sizeof(cut_points) / sizeof(cut_points[0]); i++) {
        size_t c = cut_points[i];
        if (c >= sz) continue;
        rwt_image_t out;
        memset(&out, 0, sizeof(out));
        rwt_status_t st = rwt_decode(buf, c, NULL, &out);
        if (st == RWT_OK) rwt_image_free(&out);
        ASSERT_NE(st, RWT_OK);
    }

    uint8_t *mut = (uint8_t *)malloc(sz);
    ASSERT_TRUE(mut != NULL);
    uint32_t rng = 0x13579BDFu;
    for (int iter = 0; iter < 64; iter++) {
        memcpy(mut, buf, sz);
        rng = rng * 1664525u + 1013904223u;
        size_t pos = (size_t)(rng % sz);
        mut[pos] ^= (uint8_t)(1u << ((rng >> 24) & 7u));

        rwt_image_t out;
        memset(&out, 0, sizeof(out));
        rwt_status_t st = rwt_decode(mut, sz, NULL, &out);
        if (st == RWT_OK) rwt_image_free(&out);
    }

    free(mut);
    free(buf);
    rwt_image_free(&img);
}

TEST(decode_verify_crc_detects_tile_bitflip) {
    rwt_image_t img = make_gradient_image(140, 140, 3);
    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 85;
    eo.tile_size = 64;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    rwt_decode_opts_t dopt = rwt_default_decode_opts();
    ASSERT_TRUE(!dopt.verify_crc);
    dopt.verify_crc = true;

    /* Valid buffer succeeds with verify_crc = true for decode, ROI, and scaled */
    rwt_image_t ok_out;
    ASSERT_EQ(rwt_decode(buf, sz, &dopt, &ok_out), RWT_OK);
    rwt_image_free(&ok_out);
    rwt_rect_t roi = {0, 0, 64, 64};
    ASSERT_EQ(rwt_decode_region(buf, sz, roi, &dopt, &ok_out), RWT_OK);
    rwt_image_free(&ok_out);
    ASSERT_EQ(rwt_decode_scaled(buf, sz, 1, &dopt, &ok_out), RWT_OK);
    rwt_image_free(&ok_out);

    /* Flip 1 bit in tile 0 payload */
    rwt_container_view_t view;
    ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
    ASSERT_TRUE(view.info.chunk_count >= 1 && view.chunks[0].payload_size > 12);
    size_t flip_off = (size_t)view.chunks[0].payload_offset + view.chunks[0].payload_size - 1u;
    rwt_container_close(&view);

    buf[flip_off] ^= 0x01u;

    /* Must return RWT_ERR_CRC_MISMATCH in both multi-threaded and single-threaded paths */
    uint32_t thread_modes[2] = {0, 1};
    for (int m = 0; m < 2; m++) {
        dopt.threads = thread_modes[m];
        rwt_image_t out;
        ASSERT_EQ(rwt_decode(buf, sz, &dopt, &out), RWT_ERR_CRC_MISMATCH);
        ASSERT_EQ(rwt_decode_region(buf, sz, roi, &dopt, &out), RWT_ERR_CRC_MISMATCH);
        ASSERT_EQ(rwt_decode_scaled(buf, sz, 1, &dopt, &out), RWT_ERR_CRC_MISMATCH);
    }

    free(buf);
    rwt_image_free(&img);
}

TEST(scaled_palette_tile_huge_sz_idx_rejected) {
    /* 2-color 64x64 UI tile -> encoded with RWT_TILE_FLAG_PALETTE */
    rwt_image_t img;
    img.width = 64;
    img.height = 64;
    img.channels = 3;
    img.bit_depth = 8;
    img.is_float = 0;
    img.data = (uint8_t *)malloc(64u * 64u * 3u);
    ASSERT_TRUE(img.data != NULL);
    for (size_t i = 0; i < 64u * 64u; i++) {
        uint8_t v = (i & 1u) ? 200u : 40u;
        img.data[i * 3 + 0] = v;
        img.data[i * 3 + 1] = v;
        img.data[i * 3 + 2] = v;
    }

    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 100;
    eo.tile_size = 64;
    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    rwt_container_view_t view;
    ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
    ASSERT_TRUE(view.info.chunk_count >= 1);
    size_t toff = (size_t)view.chunks[0].payload_offset;
    uint32_t tsz = view.chunks[0].payload_size;
    rwt_container_close(&view);

    /* Confirm palette flag is set, then overwrite sz_idx with 0xFFFFFFFF */
    uint16_t tflags = (uint16_t)buf[toff + 10] | ((uint16_t)buf[toff + 11] << 8);
    ASSERT_TRUE((tflags & RWT_TILE_FLAG_PALETTE) != 0);
    uint8_t pal_count = buf[toff + 12];
    size_t sz_idx_off = toff + 13u + (size_t)pal_count * 3u;
    ASSERT_TRUE(sz_idx_off + 4u <= toff + tsz);
    buf[sz_idx_off + 0] = 0xFFu;
    buf[sz_idx_off + 1] = 0xFFu;
    buf[sz_idx_off + 2] = 0xFFu;
    buf[sz_idx_off + 3] = 0xFFu;

    rwt_image_t out;
    ASSERT_EQ(rwt_decode_scaled(buf, sz, 1, NULL, &out), RWT_ERR_CORRUPT);

    free(buf);
    rwt_image_free(&img);
}

static void reconstruct_from_subbands(
    int16_t *planes,
    size_t plane_stride,
    const rwt_tile_subband_meta_t *metas,
    uint32_t num_tiles,
    uint32_t w,
    uint8_t ch,
    uint8_t *recon)
{
    for (uint32_t t = 0; t < num_tiles; t++) {
        int16_t *p[4] = {NULL, NULL, NULL, NULL};
        for (uint8_t c = 0; c < ch; c++) {
            p[c] = planes + ((size_t)t * (size_t)ch + (size_t)c) * plane_stride;
        }
        uint8_t *dst = recon + ((size_t)metas[t].ty * w + metas[t].tx) * ch;
        if (metas[t].flags & RWT_TILE_FLAG_PALETTE) {
            for (uint32_t y = 0; y < metas[t].th; y++) {
                for (uint32_t x = 0; x < metas[t].tw; x++) {
                    size_t off = (size_t)y * metas[t].tw + x;
                    uint8_t *px = dst + ((size_t)y * w + x) * ch;
                    for (uint8_t c = 0; c < ch; c++) {
                        px[c] = (uint8_t)p[c][off];
                    }
                }
            }
        } else {
            for (uint8_t c = 0; c < ch; c++) {
                ASSERT_EQ(rwt_wavelet_inverse_2d(
                    p[c], metas[t].tw, metas[t].th,
                    (uint8_t)metas[t].levels, (uint8_t)metas[t].wavelet_type), RWT_OK);
            }
            if (ch == 1) {
                rwt_ycocg_r_to_rgb(p[0], NULL, NULL, NULL, metas[t].tw, metas[t].th, w, 1, dst);
            } else {
                rwt_ycocg_r_to_rgb(p[0], p[1], p[2], (ch == 4) ? p[3] : NULL,
                                   metas[t].tw, metas[t].th, w * ch, ch, dst);
            }
        }
    }
}

TEST(subband_only_hybrid_decode_exact) {
    /* Non-tile-multiple dimensions: 504x332 with tile_size=256 -> tw=248, th=76 edge tiles. */
    const uint32_t w = 504, h = 332;
    rwt_image_t img = make_gradient_image(w, h, 3);
    /* Make top-right tile (tx=256, ty=0, 248x256) a 2-color palette tile to exercise palette path too. */
    for (uint32_t y = 0; y < 256; y++) {
        for (uint32_t x = 256; x < w; x++) {
            size_t idx = ((size_t)y * w + x) * 3u;
            uint8_t v = ((x + y) & 1u) ? 200u : 40u;
            img.data[idx + 0] = v;
            img.data[idx + 1] = (uint8_t)(255u - v);
            img.data[idx + 2] = 128u;
        }
    }

    rwt_encode_opts_t eo = rwt_default_encode_opts();
    eo.quality = 100;
    eo.tile_size = 256;
    eo.wavelet_type = RWT_WAVELET_53;
    eo.wavelet_levels = 3;

    uint8_t *buf = NULL;
    size_t sz = 0;
    ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

    const uint32_t num_tiles = 4;
    const size_t plane_stride = 256u * 256u;
    const size_t total_elems = (size_t)num_tiles * 3u * plane_stride;
    int16_t *planes = (int16_t *)calloc(total_elems, sizeof(int16_t));
    rwt_tile_subband_meta_t metas[4];
    rwt_info_t info;
    ASSERT_TRUE(planes != NULL);

    /* Test threads=0 (default/GCD), threads=1, and threads=4 */
    uint32_t thread_modes[3] = {0, 1, 4};
    uint8_t *recon = (uint8_t *)calloc((size_t)w * (size_t)h * 3u, 1);
    ASSERT_TRUE(recon != NULL);
    for (int tm = 0; tm < 3; tm++) {
        rwt_decode_opts_t dopts = rwt_default_decode_opts();
        dopts.threads = thread_modes[tm];
        dopts.verify_crc = true;
        memset(planes, 0, total_elems * sizeof(int16_t));
        memset(metas, 0, sizeof(metas));
        memset(&info, 0, sizeof(info));

        ASSERT_EQ(rwt_decode_tiles_to_subbands(
            buf, sz, &dopts, planes, total_elems, plane_stride, metas, num_tiles, &info), RWT_OK);
        ASSERT_EQ(info.width, w);
        ASSERT_EQ(info.height, h);
        ASSERT_TRUE((metas[1].flags & RWT_TILE_FLAG_PALETTE) != 0);
        ASSERT_EQ(metas[1].levels, 0u);
        ASSERT_EQ(metas[3].tw, 248u);
        ASSERT_EQ(metas[3].th, 76u);

        memset(recon, 0, (size_t)w * (size_t)h * 3u);
        reconstruct_from_subbands(planes, plane_stride, metas, num_tiles, w, 3, recon);
        ASSERT_EQ(memcmp(recon, img.data, (size_t)w * (size_t)h * 3u), 0);
    }

    free(recon);
    free(planes);
    free(buf);
    rwt_image_free(&img);
}

TEST(subband_only_hybrid_decode_coverage_and_errors) {
    /* 1. NULL args, BUFFER_TOO_SMALL, verify_crc bitflip, and invalid wavelet_type > 97 */
    {
        rwt_image_t img = make_gradient_image(140, 140, 3);
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 100;
        eo.tile_size = 64;
        eo.wavelet_type = RWT_WAVELET_53;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

        const uint32_t num_tiles = 9;
        const size_t plane_stride = 64u * 64u;
        const size_t total_elems = (size_t)num_tiles * 3u * plane_stride;
        int16_t *planes = (int16_t *)calloc(total_elems, sizeof(int16_t));
        rwt_tile_subband_meta_t metas[9];
        ASSERT_TRUE(planes != NULL);

        /* NULL argument validation */
        ASSERT_EQ(rwt_decode_tiles_to_subbands(NULL, sz, NULL, planes, total_elems, plane_stride, metas, num_tiles, NULL), RWT_ERR_INVALID_ARG);
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, NULL, total_elems, plane_stride, metas, num_tiles, NULL), RWT_ERR_INVALID_ARG);
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, planes, total_elems, plane_stride, NULL, num_tiles, NULL), RWT_ERR_INVALID_ARG);

        /* RWT_ERR_BUFFER_TOO_SMALL cases */
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, planes, total_elems, plane_stride, metas, num_tiles - 1u, NULL), RWT_ERR_BUFFER_TOO_SMALL);
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, planes, total_elems, plane_stride - 1u, metas, num_tiles, NULL), RWT_ERR_BUFFER_TOO_SMALL);
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, planes, total_elems - 1u, plane_stride, metas, num_tiles, NULL), RWT_ERR_BUFFER_TOO_SMALL);

        /* Corrupt tile: invalid wavelet_type > RWT_WAVELET_97 must return RWT_ERR_CORRUPT and NOT overwrite out_info */
        rwt_container_view_t view;
        ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
        size_t t0_off = (size_t)view.chunks[0].payload_offset;
        size_t t0_end = t0_off + view.chunks[0].payload_size;
        rwt_container_close(&view);

        uint8_t *bad_wt = (uint8_t *)malloc(sz);
        ASSERT_TRUE(bad_wt != NULL);
        memcpy(bad_wt, buf, sz);
        bad_wt[t0_off + 9u] = 2u; /* invalid (> RWT_WAVELET_97) */
        rwt_info_t sentinel_info;
        memset(&sentinel_info, 0x5A, sizeof(sentinel_info));
        sentinel_info.width = 0xDEADBEEFu;
        ASSERT_EQ(rwt_decode_tiles_to_subbands(bad_wt, sz, NULL, planes, total_elems, plane_stride, metas, num_tiles, &sentinel_info), RWT_ERR_CORRUPT);
        ASSERT_EQ(sentinel_info.width, 0xDEADBEEFu);
        free(bad_wt);

        /* verify_crc bitflip -> RWT_ERR_CRC_MISMATCH for threads=1, threads=4, threads=0 */
        uint8_t *bad_crc = (uint8_t *)malloc(sz);
        ASSERT_TRUE(bad_crc != NULL);
        memcpy(bad_crc, buf, sz);
        bad_crc[t0_end - 1u] ^= 0x01u;
        uint32_t tmodes[3] = {1, 4, 0};
        for (int m = 0; m < 3; m++) {
            rwt_decode_opts_t dopts = rwt_default_decode_opts();
            dopts.threads = tmodes[m];
            dopts.verify_crc = true;
            sentinel_info.width = 0xCAFEBABEu;
            ASSERT_EQ(rwt_decode_tiles_to_subbands(bad_crc, sz, &dopts, planes, total_elems, plane_stride, metas, num_tiles, &sentinel_info), RWT_ERR_CRC_MISMATCH);
            ASSERT_EQ(sentinel_info.width, 0xCAFEBABEu);
        }
        free(bad_crc);

        free(planes);
        free(buf);
        rwt_image_free(&img);
    }

    /* 2. RWT_ERR_UNSUPPORTED for 10-bit, 12-bit, 16-bit integer & FP16 */
    {
        const uint8_t depths[4] = {10, 12, 16, 16};
        const uint8_t floats[4] = {0, 0, 0, 1};
        int16_t dummy_planes[64 * 64 * 3];
        rwt_tile_subband_meta_t dummy_meta[1];
        for (int i = 0; i < 4; i++) {
            rwt_image_t hbd;
            hbd.width = 64;
            hbd.height = 64;
            hbd.channels = 3;
            hbd.bit_depth = depths[i];
            hbd.is_float = floats[i];
            hbd.data = (uint8_t *)calloc(64u * 64u * 3u * 2u, 1);
            ASSERT_TRUE(hbd.data != NULL);

            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = 100;
            eo.tile_size = 64;
            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&hbd, &eo, &buf, &sz), RWT_OK);
            ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, dummy_planes, 64u * 64u * 3u, 64u * 64u, dummy_meta, 1, NULL), RWT_ERR_UNSUPPORTED);

            free(buf);
            rwt_image_free(&hbd);
        }
    }

    /* 3. Lossy CDF 9/7 + SPLIT_HF vs rwt_decode(deblock=false) */
    {
        const uint32_t w = 300, h = 280;
        rwt_image_t img = make_gradient_image(w, h, 3);
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 75;
        eo.tile_size = 256;
        eo.wavelet_type = RWT_WAVELET_97;
        eo.wavelet_levels = 3;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

        rwt_decode_opts_t ref_opts = rwt_default_decode_opts();
        ref_opts.deblock = false;
        rwt_image_t ref;
        ASSERT_EQ(rwt_decode(buf, sz, &ref_opts, &ref), RWT_OK);

        const uint32_t num_tiles = 4;
        const size_t plane_stride = 256u * 256u;
        const size_t total_elems = (size_t)num_tiles * 3u * plane_stride;
        int16_t *planes = (int16_t *)calloc(total_elems, sizeof(int16_t));
        rwt_tile_subband_meta_t metas[4];
        uint8_t *recon = (uint8_t *)calloc((size_t)w * (size_t)h * 3u, 1);
        ASSERT_TRUE(planes != NULL && recon != NULL);

        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, planes, total_elems, plane_stride, metas, num_tiles, NULL), RWT_OK);
        ASSERT_TRUE((metas[0].flags & RWT_TILE_FLAG_SPLIT_HF) != 0);
        ASSERT_EQ(metas[0].wavelet_type, (uint32_t)RWT_WAVELET_97);
        reconstruct_from_subbands(planes, plane_stride, metas, num_tiles, w, 3, recon);
        ASSERT_EQ(memcmp(recon, ref.data, (size_t)w * (size_t)h * 3u), 0);

        free(recon);
        free(planes);
        rwt_image_free(&ref);
        free(buf);
        rwt_image_free(&img);
    }

    /* 4. 1ch (Grayscale) & 4ch (RGBA) */
    {
        const uint8_t chs[2] = {1, 4};
        for (int ci = 0; ci < 2; ci++) {
            uint8_t ch = chs[ci];
            const uint32_t w = 130, h = 100;
            rwt_image_t img = make_gradient_image(w, h, ch);
            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = 100;
            eo.tile_size = 64;
            eo.wavelet_type = RWT_WAVELET_53;
            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

            const uint32_t num_tiles = 6;
            const size_t plane_stride = 64u * 64u;
            const size_t total_elems = (size_t)num_tiles * (size_t)ch * plane_stride;
            int16_t *planes = (int16_t *)calloc(total_elems, sizeof(int16_t));
            rwt_tile_subband_meta_t metas[6];
            uint8_t *recon = (uint8_t *)calloc((size_t)w * (size_t)h * ch, 1);
            ASSERT_TRUE(planes != NULL && recon != NULL);

            ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, NULL, planes, total_elems, plane_stride, metas, num_tiles, NULL), RWT_OK);
            reconstruct_from_subbands(planes, plane_stride, metas, num_tiles, w, ch, recon);
            ASSERT_EQ(memcmp(recon, img.data, (size_t)w * (size_t)h * ch), 0);

            free(recon);
            free(planes);
            free(buf);
            rwt_image_free(&img);
        }
    }

    /* 5. tile_size=512 (heap fallback) */
    {
        const uint32_t w = 512, h = 512;
        rwt_image_t img = make_gradient_image(w, h, 3);
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 100;
        eo.tile_size = 512;
        eo.wavelet_type = RWT_WAVELET_53;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

        const size_t plane_stride = 512u * 512u;
        const size_t total_elems = 3u * plane_stride;
        int16_t *planes = (int16_t *)calloc(total_elems, sizeof(int16_t));
        rwt_tile_subband_meta_t metas[1];
        uint8_t *recon = (uint8_t *)calloc((size_t)w * (size_t)h * 3u, 1);
        ASSERT_TRUE(planes != NULL && recon != NULL);

        rwt_decode_opts_t dopts = rwt_default_decode_opts();
        dopts.threads = 1;
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, &dopts, planes, total_elems, plane_stride, metas, 1, NULL), RWT_OK);
        reconstruct_from_subbands(planes, plane_stride, metas, 1, w, 3, recon);
        ASSERT_EQ(memcmp(recon, img.data, (size_t)w * (size_t)h * 3u), 0);

        free(recon);
        free(planes);
        free(buf);
        rwt_image_free(&img);
    }

    /* 6. Edge tiles with tw==1, th==1, and 1x1 (257x257 with tile_size=256) */
    {
        const uint32_t w = 257, h = 257;
        rwt_image_t img = make_gradient_image(w, h, 3);
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 100;
        eo.tile_size = 256;
        eo.wavelet_type = RWT_WAVELET_53;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

        const uint32_t num_tiles = 4;
        const size_t plane_stride = 256u * 256u;
        const size_t total_elems = (size_t)num_tiles * 3u * plane_stride;
        int16_t *planes = (int16_t *)calloc(total_elems, sizeof(int16_t));
        rwt_tile_subband_meta_t metas[4];
        uint8_t *recon = (uint8_t *)calloc((size_t)w * (size_t)h * 3u, 1);
        ASSERT_TRUE(planes != NULL && recon != NULL);

        rwt_decode_opts_t dopts = rwt_default_decode_opts();
        dopts.threads = 4;
        ASSERT_EQ(rwt_decode_tiles_to_subbands(buf, sz, &dopts, planes, total_elems, plane_stride, metas, num_tiles, NULL), RWT_OK);
        ASSERT_EQ(metas[1].tw, 1u);
        ASSERT_EQ(metas[1].levels, 0u);
        ASSERT_EQ(metas[2].th, 1u);
        ASSERT_EQ(metas[2].levels, 0u);
        ASSERT_EQ(metas[3].tw, 1u);
        ASSERT_EQ(metas[3].th, 1u);
        ASSERT_EQ(metas[3].levels, 0u);

        reconstruct_from_subbands(planes, plane_stride, metas, num_tiles, w, 3, recon);
        ASSERT_EQ(memcmp(recon, img.data, (size_t)w * (size_t)h * 3u), 0);

        free(recon);
        free(planes);
        free(buf);
        rwt_image_free(&img);
    }
}

TEST(extreme_width_stride_wraparound_rejected) {
    uint8_t dummy[16] = {0};
    uint8_t *buf = NULL;
    size_t sz = 0;

    /* 0x40000001 * 4 * 1 = 0x100000004 > UINT32_MAX -> stride would wrap 32-bit uint */
    rwt_image_t wide_img = {0x40000001u, 2u, 4u, 8u, dummy, 0u};
    ASSERT_EQ(rwt_encode(&wide_img, NULL, &buf, &sz), RWT_ERR_INVALID_ARG);

    /* Crafted header with valid CRC32 and 0x40000001 x 2 x 4 */
    uint8_t hdr[RWT_HEADER_SIZE];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = RWT_MAGIC_0; hdr[1] = RWT_MAGIC_1; hdr[2] = RWT_MAGIC_2; hdr[3] = RWT_MAGIC_3;
    hdr[4] = (uint8_t)(RWT_VERSION & 0xFFu); hdr[5] = (uint8_t)(RWT_VERSION >> 8);
    /* width = 0x40000001 LE */
    hdr[8] = 0x01u; hdr[9] = 0x00u; hdr[10] = 0x00u; hdr[11] = 0x40u;
    /* height = 2 LE */
    hdr[12] = 0x02u;
    /* tile_size = 256 LE */
    hdr[16] = 0x00u; hdr[17] = 0x01u;
    hdr[18] = 4u;  /* channels */
    hdr[19] = 8u;  /* bit_depth */
    hdr[20] = RWT_WAVELET_53;
    hdr[21] = 3u;  /* wavelet_levels */
    hdr[22] = 100u;/* quality */
    /* chunk_off = 64, edge_off = 64, chunk_count = 0, edge_count = 0 */
    hdr[32] = RWT_HEADER_SIZE;
    hdr[40] = RWT_HEADER_SIZE;
    uint32_t crc = rwt_crc32(hdr, 56);
    hdr[56] = (uint8_t)(crc & 0xFFu);
    hdr[57] = (uint8_t)((crc >> 8) & 0xFFu);
    hdr[58] = (uint8_t)((crc >> 16) & 0xFFu);
    hdr[59] = (uint8_t)((crc >> 24) & 0xFFu);

    rwt_image_t out;
    ASSERT_EQ(rwt_decode(hdr, sizeof(hdr), NULL, &out), RWT_ERR_CORRUPT);
    rwt_rect_t roi = {0, 0, 1, 1};
    ASSERT_EQ(rwt_decode_region(hdr, sizeof(hdr), roi, NULL, &out), RWT_ERR_CORRUPT);
    ASSERT_EQ(rwt_decode_scaled(hdr, sizeof(hdr), 1, NULL, &out), RWT_ERR_CORRUPT);
}

static uint32_t test_downscale_dim(uint32_t d, uint8_t shift) {
    for (uint8_t s = 0; s < shift; s++) d = (d + 1u) / 2u;
    return d;
}

static void assert_region_scaled_matches_full_scaled(
    const uint8_t *buf,
    size_t sz,
    uint32_t tile_size,
    rwt_rect_t roi,
    uint8_t shift,
    const rwt_image_t *full_scaled,
    uint32_t threads)
{
    rwt_decode_opts_t dopts = rwt_default_decode_opts();
    dopts.threads = threads;
    rwt_image_t reg;
    ASSERT_EQ(rwt_decode_region_scaled(buf, sz, roi, shift, &dopts, &reg), RWT_OK);

    uint32_t step = test_downscale_dim(tile_size, shift);
    uint32_t rx_last = roi.x + roi.width - 1u;
    uint32_t ry_last = roi.y + roi.height - 1u;
    uint32_t sx0 = (roi.x / tile_size) * step + ((roi.x % tile_size) >> shift);
    uint32_t sy0 = (roi.y / tile_size) * step + ((roi.y % tile_size) >> shift);
    uint32_t sx1 = (rx_last / tile_size) * step + ((rx_last % tile_size) >> shift) + 1u;
    uint32_t sy1 = (ry_last / tile_size) * step + ((ry_last % tile_size) >> shift) + 1u;

    ASSERT_EQ(reg.width, sx1 - sx0);
    ASSERT_EQ(reg.height, sy1 - sy0);
    ASSERT_EQ(reg.channels, full_scaled->channels);
    ASSERT_EQ(reg.bit_depth, full_scaled->bit_depth);
    ASSERT_EQ(reg.is_float, full_scaled->is_float);

    size_t px_bytes = (size_t)reg.channels * ((reg.bit_depth > 8) ? 2u : 1u);
    size_t row_bytes = (size_t)reg.width * px_bytes;
    for (uint32_t y = 0; y < reg.height; y++) {
        const uint8_t *exp_row = full_scaled->data + ((size_t)(sy0 + y) * full_scaled->width + sx0) * px_bytes;
        const uint8_t *got_row = reg.data + (size_t)y * row_bytes;
        ASSERT_MEM_EQ(exp_row, got_row, row_bytes);
    }
    rwt_image_free(&reg);
}

TEST(region_scaled_and_hbd_partial_decode) {
    /* 1. 8-bit RGB & RGBA (odd dimensions + tile-aligned + non-aligned + Godot guard-band ROIs) */
    {
        const uint8_t chs[2] = {3, 4};
        for (int ci = 0; ci < 2; ci++) {
            uint8_t ch = chs[ci];
            rwt_image_t img = make_gradient_image(301, 277, ch);
            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = 80;
            eo.tile_size = 128;
            eo.wavelet_type = RWT_WAVELET_97;
            eo.wavelet_levels = 3;
            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

            const rwt_rect_t rois[] = {
                {0, 0, 128, 128},      /* tile-aligned */
                {128, 128, 128, 128},  /* interior tile-aligned */
                {17, 23, 195, 181},    /* non-aligned multi-tile */
                {250, 240, 51, 37},    /* odd edge tile boundary */
                {1, 1, 13, 9}          /* tiny sub-tile */
            };
            for (uint8_t shift = 1; shift <= 3; shift++) {
                rwt_image_t full_sc;
                ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &full_sc), RWT_OK);
                for (size_t r = 0; r < sizeof(rois) / sizeof(rois[0]); r++) {
                    assert_region_scaled_matches_full_scaled(buf, sz, 128, rois[r], shift, &full_sc, 0);
                    assert_region_scaled_matches_full_scaled(buf, sz, 128, rois[r], shift, &full_sc, 1);
                    assert_region_scaled_matches_full_scaled(buf, sz, 128, rois[r], shift, &full_sc, 4);
                }
                rwt_image_free(&full_sc);
            }

            /* shift == 0 must delegate identically to rwt_decode_region */
            {
                rwt_rect_t r0 = {33, 45, 170, 150};
                rwt_image_t a, b;
                ASSERT_EQ(rwt_decode_region(buf, sz, r0, NULL, &a), RWT_OK);
                ASSERT_EQ(rwt_decode_region_scaled(buf, sz, r0, 0, NULL, &b), RWT_OK);
                ASSERT_EQ(a.width, b.width);
                ASSERT_EQ(a.height, b.height);
                ASSERT_MEM_EQ(a.data, b.data, (size_t)a.width * a.height * ch);
                rwt_image_free(&a);
                rwt_image_free(&b);
            }

            /* Invalid arguments & verify_crc bitflip */
            {
                rwt_image_t out;
                rwt_rect_t valid_roi = {0, 0, 64, 64};
                rwt_rect_t bad_zero = {0, 0, 0, 64};
                rwt_rect_t bad_oob = {290, 0, 20, 64};
                ASSERT_EQ(rwt_decode_region_scaled(NULL, sz, valid_roi, 1, NULL, &out), RWT_ERR_INVALID_ARG);
                ASSERT_EQ(rwt_decode_region_scaled(buf, sz, valid_roi, 1, NULL, NULL), RWT_ERR_INVALID_ARG);
                ASSERT_EQ(rwt_decode_region_scaled(buf, sz, valid_roi, 6, NULL, &out), RWT_ERR_INVALID_ARG);
                ASSERT_EQ(rwt_decode_region_scaled(buf, sz, bad_zero, 1, NULL, &out), RWT_ERR_INVALID_ARG);
                ASSERT_EQ(rwt_decode_region_scaled(buf, sz, bad_oob, 1, NULL, &out), RWT_ERR_INVALID_ARG);

                uint8_t *bad_crc = (uint8_t *)malloc(sz);
                ASSERT_TRUE(bad_crc != NULL);
                memcpy(bad_crc, buf, sz);
                rwt_container_view_t view;
                ASSERT_EQ(rwt_container_open(buf, sz, &view), RWT_OK);
                size_t flip_pos = (size_t)view.chunks[0].payload_offset + view.chunks[0].payload_size - 1u;
                rwt_container_close(&view);
                bad_crc[flip_pos] ^= 0x01u;
                rwt_decode_opts_t dopts = rwt_default_decode_opts();
                dopts.verify_crc = true;
                dopts.threads = 1;
                ASSERT_EQ(rwt_decode_region_scaled(bad_crc, sz, valid_roi, 1, &dopts, &out), RWT_ERR_CRC_MISMATCH);
                dopts.threads = 4;
                ASSERT_EQ(rwt_decode_region_scaled(bad_crc, sz, valid_roi, 1, &dopts, &out), RWT_ERR_CRC_MISMATCH);
                free(bad_crc);
            }

            free(buf);
            rwt_image_free(&img);
        }
    }

    /* 2. Godot terrain guard-band ROIs (131x131 at LOD 1, 67x67 at LOD 2) on 512x512 tiled image */
    {
        rwt_image_t img = make_gradient_image(512, 512, 3);
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 85;
        eo.tile_size = 128;
        eo.wavelet_levels = 3;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&img, &eo, &buf, &sz), RWT_OK);

        /* LOD 1 (shift=1): full-res 262x262 spanning tile boundaries -> 131x131 scaled */
        rwt_image_t sc1;
        ASSERT_EQ(rwt_decode_scaled(buf, sz, 1, NULL, &sc1), RWT_OK);
        rwt_rect_t gb1 = {126, 126, 262, 262};
        assert_region_scaled_matches_full_scaled(buf, sz, 128, gb1, 1, &sc1, 0);
        rwt_image_free(&sc1);

        /* LOD 2 (shift=2): full-res 268x268 spanning tile boundaries -> 67x67 scaled */
        rwt_image_t sc2;
        ASSERT_EQ(rwt_decode_scaled(buf, sz, 2, NULL, &sc2), RWT_OK);
        rwt_rect_t gb2 = {124, 124, 268, 268};
        assert_region_scaled_matches_full_scaled(buf, sz, 128, gb2, 2, &sc2, 0);
        rwt_image_free(&sc2);

        free(buf);
        rwt_image_free(&img);
    }

    /* 3. 8-bit Palette tiles + 16-bit HBD Palette tiles */
    {
        rwt_image_t ui = make_ui_image(260, 260, 4);
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 100;
        eo.tile_size = 128;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&ui, &eo, &buf, &sz), RWT_OK);
        for (uint8_t shift = 1; shift <= 3; shift++) {
            rwt_image_t sc;
            ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &sc), RWT_OK);
            rwt_rect_t roi = {50, 40, 180, 175};
            assert_region_scaled_matches_full_scaled(buf, sz, 128, roi, shift, &sc, 0);
            rwt_image_free(&sc);
        }
        free(buf);
        rwt_image_free(&ui);

        /* 16-bit HBD palette (<= 64 unique values, float16 with special bit patterns) */
        const uint32_t pw = 160, ph = 140;
        rwt_image_t fpal = {pw, ph, 1, 16, NULL, 1};
        fpal.data = (uint8_t *)malloc((size_t)pw * ph * 2u);
        ASSERT_TRUE(fpal.data != NULL);
        uint16_t *fp16 = (uint16_t *)(void *)fpal.data;
        const uint16_t vals[4] = {0x3C00u, 0xBC00u, 0x8000u, 0x7C00u}; /* +1.0, -1.0, -0.0, +Inf */
        for (uint32_t y = 0; y < ph; y++) {
            for (uint32_t x = 0; x < pw; x++) {
                fp16[(size_t)y * pw + x] = vals[((x / 32u) + (y / 32u)) & 3u];
            }
        }
        ASSERT_EQ(rwt_encode(&fpal, &eo, &buf, &sz), RWT_OK);
        for (uint8_t shift = 1; shift <= 3; shift++) {
            rwt_image_t sc;
            ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &sc), RWT_OK);
            /* Verify raw float16 bit patterns preserved on palette tile */
            const uint16_t *sc16 = (const uint16_t *)(const void *)sc.data;
            ASSERT_EQ(sc16[0], 0x3C00u);
            rwt_rect_t roi = {20, 18, 120, 110};
            assert_region_scaled_matches_full_scaled(buf, sz, 128, roi, shift, &sc, 0);
            rwt_image_free(&sc);
        }
        free(buf);
        rwt_image_free(&fpal);
    }

    /* 4. 16-bit 1ch terrain heightmap (lossless 5/3, lossy 5/3, lossy 9/7, SPLIT_HF & non-split) */
    {
        const uint32_t w = 300, h = 270;
        const uint8_t quals[3] = {100, 70, 70};
        const uint8_t wtypes[3] = {RWT_WAVELET_53, RWT_WAVELET_53, RWT_WAVELET_97};
        for (int mode = 0; mode < 4; mode++) {
            rwt_image_t hm = {w, h, 1, 16, NULL, 0};
            hm.data = (uint8_t *)malloc((size_t)w * h * 2u);
            ASSERT_TRUE(hm.data != NULL);
            uint16_t *p16 = (uint16_t *)(void *)hm.data;
            for (uint32_t y = 0; y < h; y++) {
                for (uint32_t x = 0; x < w; x++) {
                    double v = 32768.0 + 18000.0 * sin((double)x * 0.03) * cos((double)y * 0.035) +
                               ((double)x * 30.0) + ((double)y * 20.0);
                    if (mode == 2) {
                        /* Add fine detail to force SPLIT_HF on 9/7 lossy */
                        v += (((x * 13u + y * 29u) & 63u) - 32.0) * 120.0;
                    }
                    if (v < 0.0) v = 0.0;
                    if (v > 65535.0) v = 65535.0;
                    p16[(size_t)y * w + x] = (uint16_t)(v + 0.5);
                }
            }

            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = (mode < 3) ? quals[mode] : 70;
            eo.wavelet_type = (mode < 3) ? wtypes[mode] : RWT_WAVELET_97;
            eo.tile_size = 128;
            eo.wavelet_levels = (mode == 3) ? 2 : 3;
            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&hm, &eo, &buf, &sz), RWT_OK);

            for (uint8_t shift = 1; shift <= 4; shift++) {
                rwt_image_t sc;
                ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &sc), RWT_OK);
                rwt_rect_t roi = {41, 37, 211, 193};
                assert_region_scaled_matches_full_scaled(buf, sz, 128, roi, shift, &sc, 0);
                assert_region_scaled_matches_full_scaled(buf, sz, 128, roi, shift, &sc, 4);

                /* Check value accuracy vs downsampled ground truth on smooth terrain */
                if (mode != 2 && shift <= 3) {
                    const uint16_t *sc16 = (const uint16_t *)(const void *)sc.data;
                    double sse = 0.0;
                    uint32_t step = 1u << shift;
                    uint32_t sc_tile = test_downscale_dim(128, shift);
                    size_t cnt = 0;
                    for (uint32_t gy = 0; gy < 2; gy++) {
                        for (uint32_t gx = 0; gx < 2; gx++) {
                            for (uint32_t ly = 0; ly < sc_tile; ly++) {
                                for (uint32_t lx = 0; lx < sc_tile; lx++) {
                                    uint32_t fx = gx * 128u + lx * step;
                                    uint32_t fy = gy * 128u + ly * step;
                                    double diff = (double)sc16[(size_t)(gy * sc_tile + ly) * sc.width + (gx * sc_tile + lx)]
                                                - (double)p16[(size_t)fy * w + fx];
                                    sse += diff * diff;
                                    cnt++;
                                }
                            }
                        }
                    }
                    double mse = sse / (double)cnt;
                    double psnr = (mse == 0.0) ? 999.0 : 10.0 * log10((65535.0 * 65535.0) / mse);
                    ASSERT_TRUE(psnr > 25.0);
                }
                rwt_image_free(&sc);
            }

            free(buf);
            rwt_image_free(&hm);
        }
    }

    /* 5. 12-bit RGB (lossless & lossy 9/7) */
    {
        const uint32_t w = 260, h = 200;
        rwt_image_t rgb12 = {w, h, 3, 12, NULL, 0};
        rgb12.data = (uint8_t *)malloc((size_t)w * h * 3u * 2u);
        ASSERT_TRUE(rgb12.data != NULL);
        uint16_t *p12 = (uint16_t *)(void *)rgb12.data;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                size_t i = ((size_t)y * w + x) * 3u;
                p12[i + 0] = (uint16_t)(((x * 13u + y * 5u) + 200u) & 4095u);
                p12[i + 1] = (uint16_t)(((x * 7u + y * 11u) + 500u) & 4095u);
                p12[i + 2] = (uint16_t)(((x * 3u + y * 17u) + 900u) & 4095u);
            }
        }
        const uint8_t quals[2] = {100, 75};
        for (int qi = 0; qi < 2; qi++) {
            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = quals[qi];
            eo.tile_size = 128;
            eo.wavelet_type = (quals[qi] == 100) ? RWT_WAVELET_53 : RWT_WAVELET_97;
            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&rgb12, &eo, &buf, &sz), RWT_OK);
            for (uint8_t shift = 1; shift <= 3; shift++) {
                rwt_image_t sc;
                ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &sc), RWT_OK);
                rwt_rect_t roi = {25, 31, 210, 155};
                assert_region_scaled_matches_full_scaled(buf, sz, 128, roi, shift, &sc, 0);
                rwt_image_free(&sc);
            }
            free(buf);
        }
        rwt_image_free(&rgb12);
    }

    /* 6. 16-bit float16 RGBA (lossless & lossy finite clamp) */
    {
        const uint32_t w = 200, h = 180;
        rwt_image_t fp = {w, h, 4, 16, NULL, 1};
        fp.data = (uint8_t *)malloc((size_t)w * h * 4u * 2u);
        ASSERT_TRUE(fp.data != NULL);
        uint16_t *p = (uint16_t *)(void *)fp.data;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                size_t i = ((size_t)y * w + x) * 4u;
                /* Smooth positive/negative finite half-floats */
                p[i + 0] = (uint16_t)(0x3800u + ((x * 5u + y * 3u) & 0x07FFu));
                p[i + 1] = (uint16_t)(0x3C00u + ((x * 3u + y * 7u) & 0x07FFu));
                p[i + 2] = (uint16_t)(0xB800u + ((x * 2u + y * 4u) & 0x07FFu));
                p[i + 3] = 0x3C00u; /* 1.0 */
            }
        }
        const uint8_t quals[2] = {100, 75};
        for (int qi = 0; qi < 2; qi++) {
            rwt_encode_opts_t eo = rwt_default_encode_opts();
            eo.quality = quals[qi];
            eo.tile_size = 128;
            eo.wavelet_type = (quals[qi] == 100) ? RWT_WAVELET_53 : RWT_WAVELET_97;
            uint8_t *buf = NULL;
            size_t sz = 0;
            ASSERT_EQ(rwt_encode(&fp, &eo, &buf, &sz), RWT_OK);
            for (uint8_t shift = 1; shift <= 3; shift++) {
                rwt_image_t sc;
                ASSERT_EQ(rwt_decode_scaled(buf, sz, shift, NULL, &sc), RWT_OK);
                if (quals[qi] < 100) {
                    const uint16_t *sc16 = (const uint16_t *)(const void *)sc.data;
                    size_t n = (size_t)sc.width * sc.height * 4u;
                    for (size_t k = 0; k < n; k++) {
                        ASSERT_TRUE((sc16[k] & 0x7C00u) != 0x7C00u); /* finite float16 */
                    }
                }
                rwt_rect_t roi = {19, 27, 165, 139};
                assert_region_scaled_matches_full_scaled(buf, sz, 128, roi, shift, &sc, 0);
                rwt_image_free(&sc);
            }
            free(buf);
        }
        rwt_image_free(&fp);
    }

    /* 7. tile_size=512 + 16-bit 4ch shift=1 (exercises heap_px > RWT_TLS_ROI_BYTES fallback) */
    {
        const uint32_t w = 520, h = 520;
        rwt_image_t hbd4 = {w, h, 4, 16, NULL, 0};
        hbd4.data = (uint8_t *)malloc((size_t)w * h * 4u * 2u);
        ASSERT_TRUE(hbd4.data != NULL);
        uint16_t *p = (uint16_t *)(void *)hbd4.data;
        for (uint32_t y = 0; y < h; y++) {
            for (uint32_t x = 0; x < w; x++) {
                size_t i = ((size_t)y * w + x) * 4u;
                p[i + 0] = (uint16_t)((x * 97u + y * 53u) & 0xFFFFu);
                p[i + 1] = (uint16_t)((x * 41u + y * 89u) & 0xFFFFu);
                p[i + 2] = (uint16_t)((x * 29u + y * 61u) & 0xFFFFu);
                p[i + 3] = 65535u;
            }
        }
        rwt_encode_opts_t eo = rwt_default_encode_opts();
        eo.quality = 100;
        eo.tile_size = 512;
        eo.wavelet_type = RWT_WAVELET_53;
        uint8_t *buf = NULL;
        size_t sz = 0;
        ASSERT_EQ(rwt_encode(&hbd4, &eo, &buf, &sz), RWT_OK);

        rwt_image_t sc;
        ASSERT_EQ(rwt_decode_scaled(buf, sz, 1, NULL, &sc), RWT_OK);
        /* ROI crosses the 512x512 tile boundary; scaled tile is 256x256x4x2 = 524,288B > RWT_TLS_ROI_BYTES */
        rwt_rect_t roi = {101, 137, 415, 381};
        assert_region_scaled_matches_full_scaled(buf, sz, 512, roi, 1, &sc, 1);
        assert_region_scaled_matches_full_scaled(buf, sz, 512, roi, 1, &sc, 4);

        rwt_image_free(&sc);
        free(buf);
        rwt_image_free(&hbd4);
    }
}

int main(void) {
    TEST_SUITE_BEGIN("codec");
    RUN_TEST(lossless_and_lossy_8bit_rgb_rgba);
    RUN_TEST(ui_palette_bypass_rgb_rgba);
    RUN_TEST(roi_partial_and_bounds_rejection);
    RUN_TEST(aligned_roi_zero_copy);
    RUN_TEST(scaled_multiresolution_decode);
    RUN_TEST(dag_auxiliary_metadata_lookup);
    RUN_TEST(high_bit_depth_10_12_16_grid);
    RUN_TEST(float16_lossless_and_lossy_finite_clamp);
    RUN_TEST(nested_depth_dag_roundtrip);
    RUN_TEST(tile_size_512_heap_fallback);
    RUN_TEST(single_channel_and_16bit_palette_and_lossy);
    RUN_TEST(split_hf_deblock_and_mt_determinism);
    RUN_TEST(invalid_api_arguments_rejected);
    RUN_TEST(corrupt_tile_stream_size_overflow_rejected);
    RUN_TEST(corrupt_truncation_and_bitflip_fuzz);
    RUN_TEST(decode_verify_crc_detects_tile_bitflip);
    RUN_TEST(scaled_palette_tile_huge_sz_idx_rejected);
    RUN_TEST(subband_only_hybrid_decode_exact);
    RUN_TEST(subband_only_hybrid_decode_coverage_and_errors);
    RUN_TEST(extreme_width_stride_wraparound_rejected);
    RUN_TEST(region_scaled_and_hbd_partial_decode);
    return TEST_SUITE_END();
}
