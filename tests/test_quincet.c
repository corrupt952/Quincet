/* SPDX-License-Identifier: Apache-2.0 OR MIT */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#ifdef QUINCET_CLI_DISPATCH
#include "../src/quincet_dispatch.h"
static const QncCodec *codec;
#define quincet_max_compressed_size codec->max_compressed_size
#define quincet_encode              codec->encode
#define quincet_get_info            codec->get_info
#define quincet_decode              codec->decode
#define quincet_decode_tile         codec->decode_tile
#define quincet_decode_crop         codec->decode_crop
#else
#define QUINCET_IMPLEMENTATION
#include "../include/quincet.h"
#endif

static uint32_t g_rng = 0x12345678u;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}

static uint64_t fnv1a64(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static void fill_pattern(uint8_t *buf, int w, int h, int ch, int bd, int kind) {
    g_rng = 0x9E3779B9u ^ (uint32_t)(w * 31 + h * 17 + ch * 7 + bd + kind * 101);
    if (bd == 16) {
        uint16_t *p16 = (uint16_t *)buf;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int v = (kind == 0) ? ((x * 23 + y * 41 + ((x * y) >> 3)) & 65535)
                                    : (12000 + (int)(x * 11 - y * 7) + (int)(xorshift32() & 31));
                p16[(size_t)y * (size_t)w + (size_t)x] = (uint16_t)(v & 65535);
            }
        }
        return;
    }
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            size_t idx = ((size_t)y * (size_t)w + (size_t)x) * (size_t)ch;
            if (kind == 0) {
                int base = (x * 3 + y * 5) & 255;
                for (int c = 0; c < ch; c++) {
                    int v = base + c * 29 + (int)(xorshift32() & 15) - 7;
                    if (c == 3) v = ((x + y) & 3) == 0 ? 255 : (int)(xorshift32() & 255);
                    buf[idx + (size_t)c] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            } else if (kind == 1) {
                /* Keep RGB near neutral to exercise YCoCg-3. */
                int g = (x * 2 + y * 3 + (int)(xorshift32() & 7)) & 255;
                int dg = (int)(xorshift32() % 15) - 7;
                int db = (int)(xorshift32() % 15) - 7;
                int r = g + dg; if (r < 0) r = 0; if (r > 255) r = 255;
                int b = g + db; if (b < 0) b = 0; if (b > 255) b = 255;
                if (ch >= 1) buf[idx + 0] = (uint8_t)r;
                if (ch >= 2) buf[idx + 1] = (uint8_t)g;
                if (ch >= 3) buf[idx + 2] = (uint8_t)b;
                if (ch == 4) buf[idx + 3] = 255u;
            } else if (kind == 2) {
                int band = (y / 8) & 3;
                int col  = ((x / 16) + band) & 7;
                uint8_t r = (uint8_t)(col * 33), g = (uint8_t)(band * 60), b = (uint8_t)((col ^ band) * 31);
                if (ch >= 1) buf[idx + 0] = r;
                if (ch >= 2) buf[idx + 1] = g;
                if (ch >= 3) buf[idx + 2] = b;
                if (ch == 4) buf[idx + 3] = (band == 0) ? 255u : (uint8_t)(band * 80);
            } else {
                if (ch >= 1) buf[idx + 0] = 42;
                if (ch >= 2) buf[idx + 1] = 128;
                if (ch >= 3) buf[idx + 2] = 200;
                if (ch == 4) buf[idx + 3] = (kind == 3) ? 255u : 123u;
            }
        }
    }
}

static int run_case(const char *label, int w, int h, int ch, int bd, int kind, uint64_t *out_hash) {
    size_t bpp = (size_t)ch * (size_t)(bd / 8);
    size_t raw_bytes = (size_t)w * (size_t)h * bpp;
    uint8_t *raw = (uint8_t *)malloc(raw_bytes);
    uint8_t *dec = (uint8_t *)malloc(raw_bytes);
    size_t cap = quincet_max_compressed_size(w, h, ch, bd);
    uint8_t *encoded = (uint8_t *)malloc(cap);
    uint8_t *comp = NULL;
    int failed = 1;
    if (!raw || !dec || !encoded) goto done;

    fill_pattern(raw, w, h, ch, bd, kind);

    QuincetStats st;
    size_t csz = quincet_encode(raw, w, h, ch, bd, encoded, cap, &st);
    if (csz == 0) {
        fprintf(stderr, "FAIL encode: %s (%dx%d ch=%d bd=%d)\n", label, w, h, ch, bd);
        goto done;
    }
    comp = (uint8_t *)malloc(csz);
    if (!comp) goto done;
    memcpy(comp, encoded, csz);

#ifdef QUINCET_CLI_DISPATCH
    if (codec != &qnc_baseline) {
        uint8_t *ref = (uint8_t *)malloc(cap);
        if (!ref || qnc_baseline.encode(raw, w, h, ch, bd, ref, cap, NULL) != csz ||
            memcmp(ref, comp, csz) != 0) {
            fprintf(stderr, "FAIL stream mismatch: %s (%dx%d kind=%d)\n", label, w, h, kind);
            free(ref);
            goto done;
        }
        free(ref);
    }
#endif

    QuincetInfo info;
    if (quincet_get_info(comp, csz, &info) != 0 ||
        info.width != w || info.height != h || info.channels != ch || info.bit_depth != bd) {
        fprintf(stderr, "FAIL info: %s\n", label);
        goto done;
    }

    memset(dec, 0xA5, raw_bytes);
    if (quincet_decode(comp, csz, dec, raw_bytes) != 0 || memcmp(raw, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL full decode: %s (%dx%d ch=%d bd=%d kind=%d)\n", label, w, h, ch, bd, kind);
        goto done;
    }

    uint8_t tile[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4];
    for (int ty = 0; ty < info.tiles_y; ty++) {
        for (int tx = 0; tx < info.tiles_x; tx++) {
            int x0 = tx * QUINCET_TILE_SIZE, y0 = ty * QUINCET_TILE_SIZE;
            int cols = w - x0 < QUINCET_TILE_SIZE ? w - x0 : QUINCET_TILE_SIZE;
            if (quincet_decode_tile(comp, csz, tx, ty, tile) != 0) {
                fprintf(stderr, "FAIL tile rc: %s (%d,%d)\n", label, tx, ty);
                goto done;
            }
            for (int y = 0; y < QUINCET_TILE_SIZE && y0 + y < h; y++) {
                const uint8_t *ref = raw + ((size_t)(y0 + y) * w + x0) * bpp;
                if (memcmp(tile + y * QUINCET_TILE_SIZE * bpp, ref, cols * bpp)) {
                    fprintf(stderr, "FAIL tile pixel: %s (%d,%d row=%d)\n", label, tx, ty, y);
                    goto done;
                }
            }
        }
    }

    for (int t = 0; t < 8; t++) {
        int cw = (w > 1) ? (int)(xorshift32() % (uint32_t)(w > 48 ? 48 : w)) + 1 : 1;
        int chh = (h > 1) ? (int)(xorshift32() % (uint32_t)(h > 48 ? 48 : h)) + 1 : 1;
        int cx = (w > cw) ? (int)(xorshift32() % (uint32_t)(w - cw + 1)) : 0;
        int cy = (h > chh) ? (int)(xorshift32() % (uint32_t)(h - chh + 1)) : 0;
        size_t crop_bytes = (size_t)cw * (size_t)chh * bpp;
        memset(dec, 0xA5, crop_bytes);
        if (quincet_decode_crop(comp, csz, cx, cy, cw, chh, dec) != 0) {
            fprintf(stderr, "FAIL crop rc: %s (%d,%d %dx%d)\n", label, cx, cy, cw, chh);
            goto done;
        }
        for (int y = 0; y < chh; y++) {
            const uint8_t *ref = raw + ((size_t)(cy + y) * (size_t)w + (size_t)cx) * bpp;
            const uint8_t *got = dec + (size_t)y * (size_t)cw * bpp;
            if (memcmp(ref, got, (size_t)cw * bpp) != 0) {
                fprintf(stderr, "FAIL crop pixel: %s (%d,%d %dx%d row=%d)\n", label, cx, cy, cw, chh, y);
                goto done;
            }
        }
    }

    if (out_hash) *out_hash ^= fnv1a64(comp, csz);
    failed = 0;
done:
    free(raw); free(dec); free(encoded); free(comp);
    return failed;
}

static int run_large_gray8(void) {
    const int w = 8192, h = 8224;
    const size_t bytes = (size_t)w * h;
    const size_t cap = 4u * (w / 32) * (h / 32) + 1024u;
    uint8_t *raw = (uint8_t *)calloc(bytes, 1);
    uint8_t *dec = (uint8_t *)malloc(bytes);
    uint8_t *comp = (uint8_t *)malloc(cap);
    int failed = 1;
    if (!raw || !dec || !comp) goto done;
    for (int y = h - 32; y >= 4096; y -= 4096) {
        if (y == 4096) {
            for (int r = 0; r < 32; r++)
                for (int i = 1; i <= 128; i++) memset(raw + r * w + i * 32, i, 32);
        }
        memset(raw + (size_t)y * w, 255, 32u * w);
        QuincetStats st;
        size_t len = quincet_encode(raw, w, h, 1, 8, comp, cap, &st);
        if (!len || st.dir_mode != (y == 4096 ? QUINCET_DIR_DICT8 : QUINCET_DIR_D8U16)) {
            fprintf(stderr, "FAIL large Gray8 directory (y=%d)\n", y);
            goto done;
        }
        memset(dec, 0xA5, bytes);
        if (quincet_decode(comp, len, dec, bytes) || memcmp(dec, raw, bytes)) {
            fprintf(stderr, "FAIL large Gray8 full decode (y=%d)\n", y);
            goto done;
        }
        memset(dec, 0xA5, 33u * w);
        if (quincet_decode_crop(comp, len, 0, y - 1, w, 33, dec) ||
            memcmp(dec, raw + (size_t)(y - 1) * w, 33u * w)) {
            fprintf(stderr, "FAIL large Gray8 crop (y=%d)\n", y);
            goto done;
        }
        memset(raw + (size_t)y * w, 0, 32u * w);
    }
    failed = 0;
done:
    free(raw); free(dec); free(comp);
    if (failed) return 1;
    puts("PASS 8192x8224 Gray8 full and crop (D8U16 tid=65536, DICT8 tid=32768)");
    return 0;
}

static int run_suite(void) {
    const int dims[][2] = {{1, 1}, {17, 19}, {32, 32}, {33, 33}, {137, 91}, {256, 256}};
    const int n_dims = (int)(sizeof(dims) / sizeof(dims[0]));
    uint64_t combined_hash = 0;
    int total = 0;

    for (int d = 0; d < n_dims; d++) {
        int w = dims[d][0], h = dims[d][1];
        for (int kind = 0; kind < 5; kind++) {
            if (run_case("RGB8",  w, h, 3, 8,  kind, &combined_hash)) return 1;
            if (run_case("RGBA8", w, h, 4, 8,  kind, &combined_hash)) return 1;
            if (run_case("Gray8", w, h, 1, 8,  kind, &combined_hash)) return 1;
            total += 3;
            if (kind < 2) {
                if (run_case("Gray16", w, h, 1, 16, kind, &combined_hash)) return 1;
                total += 1;
            }
        }
    }

#ifdef QUINCET_CLI_DISPATCH
    const char *backend = codec->backend;
#elif QUINCET_USE_AVX2
    const char *backend = "AVX2";
#elif QUINCET_USE_NEON
    const char *backend = "ARM64-NEON";
#else
    const char *backend = "SCALAR";
#endif
    if (total != 102 || combined_hash != 0x6c3e76df6d435cb4ULL) {
        fprintf(stderr, "FAIL %d cases (backend=%s, stream_hash=%016llx)\n",
                total, backend, (unsigned long long)combined_hash);
        return 1;
    }
    printf("PASS %d/%d cases (backend=%s, stream_hash=%016llx)\n",
           total, total, backend, (unsigned long long)combined_hash);
    puts("PASS exact-size inputs (full, every tile, 8 crops per case)");
    return run_large_gray8();
}

int main(void) {
#ifdef QUINCET_CLI_DISPATCH
    const QncCodec *selected = qnc_select_codec();
    const char *force = getenv("QUINCET_FORCE_BASELINE");
    printf("Selected backend=%s\n", selected->backend);
    if (force && strcmp(force, "1") == 0 && selected != &qnc_baseline) return 1;
    if (selected == &qnc_avx2) {
        codec = &qnc_baseline;
        codec->init();
        if (run_suite()) return 1;
    } else {
        puts("SKIP AVX2 (baseline selected)");
    }
    codec = selected;
    codec->init();
#endif
    return run_suite();
}
