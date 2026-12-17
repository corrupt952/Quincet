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

typedef struct { const char *name; int w, h, ch, bd, kind; } DmgImg;

static uint32_t g_dmg_rng = 0xC0FFEE11u;
static uint32_t dmg_rand(void) {
    uint32_t x = g_dmg_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_dmg_rng = x;
    return x;
}

static uint32_t dmg_hash(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = (a * 0x9E3779B1u) ^ ((b + 0x7F4A7C15u) * 0x85EBCA6Bu) ^ ((c + 0x165667B1u) * 0xC2B2AE35u);
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
    return h;
}

static void fill_damage_image(uint8_t *buf, int w, int h, int ch, int bd, int kind) {
    if (kind < 10) { fill_pattern(buf, w, h, ch, bd, kind); return; }
    size_t bpp = (size_t)ch * (size_t)(bd / 8);
    int tiles_x = (w + 31) / 32;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint8_t *px = buf + ((size_t)y * (size_t)w + (size_t)x) * bpp;
            uint32_t tid = (uint32_t)((y / 32) * tiles_x + (x / 32));
            if (kind == 10) {
                for (int c = 0; c < 3; c++) px[c] = (uint8_t)dmg_hash((uint32_t)(x & 31), (uint32_t)c, 1u);
            } else if (kind == 11) {
                uint32_t sel = (uint32_t)((x ^ y) & 1);
                for (int c = 0; c < 3; c++) px[c] = (uint8_t)dmg_hash(tid, sel * 3u + (uint32_t)c, 2u);
            } else if (kind == 12 || kind == 13) {
                uint32_t pid = tid % (kind == 12 ? 128u : 400u);
                for (size_t b = 0; b < bpp; b++)
                    px[b] = (uint8_t)(dmg_hash(pid, (uint32_t)((y & 31) * 32 + (x & 31)), (uint32_t)b) >> 8);
            } else {
                int g = ((x * 3 + y * 5) & 255);
                int r = (g * 3) / 4 + (int)(dmg_hash((uint32_t)x, (uint32_t)y, 7u) & 3u);
                int b = g / 2 + r / 4 + (int)(dmg_hash((uint32_t)x, (uint32_t)y, 8u) & 3u);
                px[0] = (uint8_t)r; px[1] = (uint8_t)g; px[2] = (uint8_t)(b > 255 ? 255 : b);
            }
        }
    }
}

static uint32_t dmg_rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint16_t dmg_rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static void dmg_wr16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static void dmg_wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

static uint32_t dmg_entry(const uint8_t *b, int tid) {
    int dir = b[10];
    size_t dict = dmg_rd32(b + 12), t = (size_t)tid;
    const uint8_t *dp = b + 20 + 3u * (size_t)b[11];
    if (dir == QUINCET_DIR_FLAT32) return dmg_rd32(dp + 4u * t);
    if (dir == QUINCET_DIR_DICT8) return dmg_rd32(dp + 4u * (size_t)dp[4u * dict + t]);
    if (dir == QUINCET_DIR_DICT16) return dmg_rd32(dp + 4u * (size_t)dmg_rd16(dp + 4u * dict + 2u * t));
    const uint8_t *sp = dp + 1, *d16 = sp + 4u * (size_t)dp[0], *ix = d16 + 2u * dict;
    uint16_t e16 = dmg_rd16(d16 + 2u * (size_t)ix[t]);
    return (e16 & 0x8000u) ? dmg_rd32(sp + 4u * (size_t)(e16 & 0x7FFFu)) : (uint32_t)e16;
}

static int g_dmg_dir_seen[4], g_dmg_cmode_seen[5], g_dmg_amode_seen[3];

static int dmg_rc_ok(int rc) { return rc == 0 || rc == -1 || rc == -2; }

static int dmg_canary_ok(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) if (p[i] != 0xC3u) return 0;
    return 1;
}

static int dmg_exercise(const uint8_t *src, size_t len, const DmgImg *im, const int *tids, int n_tids, int full) {
    uint8_t *in = (uint8_t *)malloc(len ? len : 1);
    size_t bpp = (size_t)im->ch * (size_t)(im->bd / 8), raw = (size_t)im->w * (size_t)im->h * bpp;
    uint8_t *out = (uint8_t *)malloc(raw + 16);
    uint8_t tile[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4 + 16];
    int tiles_x = (im->w + 31) / 32, tiles_y = (im->h + 31) / 32, bad = 0;
    if (!in || !out) { free(in); free(out); return 1; }
    memcpy(in, src, len);
    if (full) {
        memset(out, 0xC3, raw + 16);
        if (!dmg_rc_ok(quincet_decode(in, len, out, raw)) || !dmg_canary_ok(out + raw, 16)) bad++;
    }
    for (int i = 0; i < n_tids; i++) {
        int tx = tids[i] % tiles_x, ty = tids[i] / tiles_x;
        memset(tile, 0xC3, sizeof(tile));
        if (!dmg_rc_ok(quincet_decode_tile(in, len, tx, ty, tile)) ||
            !dmg_canary_ok(tile + sizeof(tile) - 16, 16)) bad++;
        int cx = tx * 32, cy = ty * 32, cw = im->w - cx < 32 ? im->w - cx : 32, chh = im->h - cy < 32 ? im->h - cy : 32;
        memset(out, 0xC3, raw + 16);
        if (!dmg_rc_ok(quincet_decode_crop(in, len, cx, cy, cw, chh, out)) ||
            !dmg_canary_ok(out + (size_t)cw * (size_t)chh * bpp, 16)) bad++;
    }
    if (im->w > 4 && im->h > 4) {
        int cw = im->w - 3 < 70 ? im->w - 3 : 70, chh = im->h - 3 < 70 ? im->h - 3 : 70;
        memset(out, 0xC3, raw + 16);
        if (!dmg_rc_ok(quincet_decode_crop(in, len, 3, 3, cw, chh, out)) ||
            !dmg_canary_ok(out + (size_t)cw * (size_t)chh * bpp, 16)) bad++;
    }
    (void)tiles_y;
    free(in); free(out);
    return bad;
}

static int dmg_tile_rc(const uint8_t *src, size_t len, const DmgImg *im, int tid, uint8_t *tile) {
    uint8_t *in = (uint8_t *)malloc(len ? len : 1);
    int tiles_x = (im->w + 31) / 32, rc;
    if (!in) return 1;
    memcpy(in, src, len);
    rc = quincet_decode_tile(in, len, tid % tiles_x, tid / tiles_x, tile);
    free(in);
    return rc;
}

static int run_damage_image(const DmgImg *im) {
    size_t bpp = (size_t)im->ch * (size_t)(im->bd / 8), raw_bytes = (size_t)im->w * (size_t)im->h * bpp;
    size_t cap = quincet_max_compressed_size(im->w, im->h, im->ch, im->bd), len;
    uint8_t *raw = (uint8_t *)malloc(raw_bytes), *enc = (uint8_t *)malloc(cap), *work = (uint8_t *)malloc(cap);
    int tiles_x = (im->w + 31) / 32, tiles_y = (im->h + 31) / 32, n_tiles = tiles_x * tiles_y, failed = 1;
    size_t *offs = (size_t *)malloc((size_t)n_tiles * sizeof(size_t));
    int *tid_of = (int *)malloc((size_t)n_tiles * sizeof(int));
    QuincetStats st;
    if (!raw || !enc || !work || !offs || !tid_of) goto done;
    fill_damage_image(raw, im->w, im->h, im->ch, im->bd, im->kind);
    len = quincet_encode(raw, im->w, im->h, im->ch, im->bd, enc, cap, &st);
    if (len == 0) { fprintf(stderr, "FAIL damage encode: %s\n", im->name); goto done; }
    size_t payload_off = dmg_rd32(enc + 16);
    g_dmg_dir_seen[enc[10]]++;

    int n_pay = 0;
    for (int t = 0; t < n_tiles; t++) {
        uint32_t e = dmg_entry(enc, t);
        if (e & 0x80000000u) continue;
        size_t off = payload_off + (e & 0x3FFFFFFFu);
        int dup = 0;
        for (int k = 0; k < n_pay; k++) if (offs[k] == off) { dup = 1; break; }
        if (dup) continue;
        offs[n_pay] = off; tid_of[n_pay] = t; n_pay++;
        if (im->ch == 3) { if (enc[off] < 5) g_dmg_cmode_seen[enc[off]]++; }
        else if (im->ch == 4) {
            if (enc[off] < 3) g_dmg_amode_seen[enc[off]]++;
            if (enc[off] == 0 && enc[off + 1] < 5) g_dmg_cmode_seen[enc[off + 1]]++;
        }
    }
    if (n_pay == 0) { failed = 0; goto done; }
    for (int i = 0; i < n_pay; i++)
        for (int j = i + 1; j < n_pay; j++)
            if (offs[j] < offs[i]) {
                size_t to = offs[i]; int tt = tid_of[i];
                offs[i] = offs[j]; tid_of[i] = tid_of[j]; offs[j] = to; tid_of[j] = tt;
            }
    int sel[3] = {0, n_pay / 2, n_pay - 1};
    int full = n_tiles <= 64, bad = 0;
    int base_tids[4] = {tid_of[sel[0]], tid_of[sel[1]], tid_of[sel[2]], n_tiles - 1};

    bad += dmg_exercise(enc, len, im, base_tids, 4, full);

    for (size_t cut = 1; cut < len && cut < 400; cut += (cut < 40 ? 1u : 17u))
        bad += dmg_exercise(enc, len - cut, im, base_tids, 4, full);
    {
        size_t lens[5] = {offs[n_pay - 1] + 1, payload_off, payload_off - 1, 19, 20};
        for (int i = 0; i < 5; i++) bad += dmg_exercise(enc, lens[i], im, base_tids, 4, full);
        uint8_t tile[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4];
        if (dmg_tile_rc(enc, payload_off, im, base_tids[0], tile) != -2) { fprintf(stderr, "FAIL damage %s: payload-less stream rc\n", im->name); bad++; }
    }

    for (int t = 0; t < 3; t++) {
        size_t off = offs[sel[t]];
        size_t end = (t == 2 || sel[t] + 1 >= n_pay) ? len : offs[sel[t] + 1];
        if (t < 2 && end > off + 400) end = off + 400;
        for (int m = 0; m < 3; m++) {
            memcpy(work, enc, len);
            for (size_t i = off; i < end; i++) work[i] = (m == 0) ? 0x00 : (m == 1) ? 0xFF : (uint8_t)dmg_rand();
            bad += dmg_exercise(work, len, im, base_tids, 4, full);
        }
        for (int fo = 0; fo <= 14; fo++) {
            for (int v = 0; v < 2; v++) {
                if (off + (size_t)fo + 2 > len) continue;
                memcpy(work, enc, len);
                dmg_wr16(work + off + fo, v ? 0x7FFFu : 0xFFFFu);
                bad += dmg_exercise(work, len, im, base_tids, 4, full);
            }
        }
    }

    if (im->ch == 1) {
        uint8_t tile[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4];
        memcpy(work, enc, len);
        dmg_wr16(work + offs[0] + (im->bd == 16 ? 6 : 4), 0xFFFFu);
        memset(tile, 0xC3, sizeof(tile));
        if (dmg_tile_rc(work, len, im, tid_of[0], tile) != -2 || !dmg_canary_ok(tile + 1024 * bpp, sizeof(tile) - 1024 * bpp) ||
            tile[0] != 0 || memcmp(tile, tile + 1, 1024 * bpp - 1) != 0) {
            fprintf(stderr, "FAIL damage %s: clen=0xFFFF not rejected\n", im->name); bad++;
        }
    }

    int iters = n_tiles <= 64 ? 150 : 40;
    for (int it = 0; it < iters; it++) {
        memcpy(work, enc, len);
        int nb = 1 + (int)(dmg_rand() % 4u);
        for (int b = 0; b < nb; b++) work[payload_off + dmg_rand() % (uint32_t)(len - payload_off)] = (uint8_t)dmg_rand();
        int tids[2] = {base_tids[0], (int)(dmg_rand() % (uint32_t)n_tiles)};
        bad += dmg_exercise(work, len, im, tids, 2, full);
    }
    for (int it = 0; it < iters; it++) {
        size_t dir_start = 20u + 3u * (size_t)enc[11];
        memcpy(work, enc, len);
        int nb = 1 + (int)(dmg_rand() % 3u);
        for (int b = 0; b < nb; b++) work[dir_start + dmg_rand() % (uint32_t)(payload_off - dir_start)] = (uint8_t)dmg_rand();
        int tids[2] = {base_tids[1], (int)(dmg_rand() % (uint32_t)n_tiles)};
        bad += dmg_exercise(work, len, im, tids, 2, full);
    }

    {
        static const uint32_t u32v[6] = {0u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0u, 0u, 0u};
        for (size_t pos = 0; pos < 20; pos++) {
            for (int m = 0; m < 4; m++) {
                memcpy(work, enc, len);
                work[pos] = (m == 0) ? 0x00 : (m == 1) ? 0xFF : (m == 2) ? 0x7F : (uint8_t)dmg_rand();
                bad += dmg_exercise(work, len, im, base_tids, 4, full);
            }
        }
        for (size_t pos = 4; pos <= 6; pos += 2) {
            for (int v = 0; v < 3; v++) {
                memcpy(work, enc, len);
                dmg_wr16(work + pos, v == 0 ? 0u : v == 1 ? 0xFFFFu : 0x7FFFu);
                bad += dmg_exercise(work, len, im, base_tids, 4, full);
            }
        }
        for (size_t pos = 12; pos <= 16; pos += 4) {
            uint32_t vals[8] = {u32v[0], u32v[1], u32v[2], (uint32_t)len, (uint32_t)len + 1u, (uint32_t)len - 1u, 1u, 256u};
            for (int v = 0; v < 8; v++) {
                memcpy(work, enc, len);
                dmg_wr32(work + pos, vals[v]);
                bad += dmg_exercise(work, len, im, base_tids, 4, full);
            }
        }
        uint8_t tile[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4];
        memcpy(work, enc, len); dmg_wr32(work + 16, (uint32_t)len + 1u);
        if (dmg_tile_rc(work, len, im, base_tids[0], tile) != -2) { fprintf(stderr, "FAIL damage %s: payload_offset past end\n", im->name); bad++; }
        memcpy(work, enc, len); work[8] = 2;
        if (dmg_tile_rc(work, len, im, base_tids[0], tile) != -2) { fprintf(stderr, "FAIL damage %s: bad channel count\n", im->name); bad++; }
        memcpy(work, enc, len); work[10] = 9;
        if (dmg_tile_rc(work, len, im, base_tids[0], tile) != -2) { fprintf(stderr, "FAIL damage %s: bad directory mode\n", im->name); bad++; }
    }

    if (bad) fprintf(stderr, "FAIL damage %s: %d bad calls\n", im->name, bad);
    failed = bad != 0;
done:
    free(raw); free(enc); free(work); free(offs); free(tid_of);
    return failed;
}

static void dmg_write_hdr(uint8_t *b, uint16_t w, uint16_t h, uint8_t ch, uint8_t bd,
                          uint8_t dir, uint8_t gpal, uint32_t dict, uint32_t pay_off) {
    dmg_wr32(b + 0, QUINCET_MAGIC);
    dmg_wr16(b + 4, w); dmg_wr16(b + 6, h);
    b[8] = ch; b[9] = bd; b[10] = dir; b[11] = gpal;
    dmg_wr32(b + 12, dict); dmg_wr32(b + 16, pay_off);
}

static int dmg_exact_tile_check(const uint8_t *src, size_t len, int tx, int ty, size_t bpp,
                                int expect_rc, uint8_t *tile_out) {
    uint8_t *in = (uint8_t *)malloc(len ? len : 1);
    uint8_t local[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4 + 16];
    if (!in) return 1;
    memcpy(in, src, len);
    memset(local, 0xC3, sizeof(local));
    int rc = quincet_decode_tile(in, len, tx, ty, local);
    free(in);
    int bad = 0;
    if (expect_rc == 99) { if (!dmg_rc_ok(rc)) bad++; }
    else if (rc != expect_rc) bad++;
    if (!dmg_canary_ok(local + 1024u * bpp, sizeof(local) - 1024u * bpp)) bad++;
    if (rc == -2 && (local[0] != 0 || memcmp(local, local + 1, 1024u * bpp - 1u) != 0)) bad++;
    if (tile_out) memcpy(tile_out, local, 1024u * bpp);
    return bad;
}

static int dmg_exact_full_check(const uint8_t *src, size_t len, int w, int h, size_t bpp,
                                int expect_rc, uint8_t *out_copy) {
    size_t raw = (size_t)w * (size_t)h * bpp;
    uint8_t *in = (uint8_t *)malloc(len ? len : 1);
    uint8_t *out = (uint8_t *)malloc(raw + 16);
    if (!in || !out) { free(in); free(out); return 1; }
    memcpy(in, src, len);
    memset(out, 0xC3, raw + 16);
    int rc = quincet_decode(in, len, out, raw);
    int bad = 0;
    if (expect_rc == 99) { if (!dmg_rc_ok(rc)) bad++; }
    else if (rc != expect_rc) bad++;
    if (!dmg_canary_ok(out + raw, 16)) bad++;
    if (out_copy) memcpy(out_copy, out, raw);
    free(in); free(out);
    return bad;
}

static void dmg_put_bits(uint8_t *buf, size_t *bitpos, uint64_t val, int nbits) {
    for (int i = 0; i < nbits; i++) {
        if ((val >> i) & 1ULL) buf[*bitpos >> 3] |= (uint8_t)(1u << (*bitpos & 7u));
        (*bitpos)++;
    }
}

static void dmg_put_bounded(uint8_t *buf, size_t *bitpos, uint32_t val, uint32_t range) {
    if (range <= 1u) return;
    int b = 0;
    for (uint32_t r = range; r > 1u; r >>= 1) b++;
    uint32_t t = (2u << b) - range;
    if (val < t) {
        dmg_put_bits(buf, bitpos, val, b);
    } else {
        uint32_t x = val + t;
        dmg_put_bits(buf, bitpos, x >> 1, b);
        dmg_put_bits(buf, bitpos, x & 1u, 1);
    }
}

static void dmg_put_dyadic_even(uint8_t *buf, size_t *bitpos, int m, uint32_t E) {
    if (m <= 1 || E == 0u) return;
    int half = m >> 1;
    uint32_t EL = E >> 1;
    dmg_put_bounded(buf, bitpos, EL, E + 1u);
    dmg_put_dyadic_even(buf, bitpos, half, EL);
    dmg_put_dyadic_even(buf, bitpos, m - half, E - EL);
}

static int run_decoder_edge_tests(void) {
    int bad = 0;

    /* 1. DICT8 & D8U16 out-of-range checks via quincet_decode (use_dict8_cache) */
    {
        uint8_t st[64];
        /* DICT8: 64x64 Gray8 (4 tiles), dict_size=1, idx8[1]=1 (>= dict_size) */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 64, 64, 1, 8, QUINCET_DIR_DICT8, 0, 1, 28);
        dmg_wr32(st + 20, 0x80000011u); /* dict[0] = solid 0x11 */
        st[24] = 0; st[25] = 1; st[26] = 0; st[27] = 0;
        if (dmg_exact_full_check(st, 28, 64, 64, 1, -2, NULL)) {
            fprintf(stderr, "FAIL edge: DICT8 full idx >= dict_size\n"); bad++;
        }

        /* D8U16: 64x64 Gray8 (4 tiles), n_sol=1, dict_size=1, idx8[1]=1 (>= dict_size) */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 64, 64, 1, 8, QUINCET_DIR_D8U16, 0, 1, 31);
        st[20] = 1; /* n_sol = 1 */
        dmg_wr32(st + 21, 0x80000022u); /* sol[0] */
        dmg_wr16(st + 25, 0x8000u);     /* d16[0] -> sol[0] */
        st[27] = 0; st[28] = 1; st[29] = 0; st[30] = 0;
        if (dmg_exact_full_check(st, 31, 64, 64, 1, -2, NULL)) {
            fprintf(stderr, "FAIL edge: D8U16 full idx >= dict_size\n"); bad++;
        }

        /* D8U16: solid table index out of range (e16 & 0x7FFF == 1 >= n_sol) */
        st[28] = 0;
        dmg_wr16(st + 25, 0x8001u);
        if (dmg_exact_full_check(st, 31, 64, 64, 1, -2, NULL)) {
            fprintf(stderr, "FAIL edge: D8U16 full solid idx >= n_sol\n"); bad++;
        }
    }

    /* 2. use_dict8_cache edge tile (xlim < 32) appearing before full 32x32 tile with same dict id */
    {
        /* 40x64 Gray8 (2x2 tiles): (0,0) solid 0x10, (1,0) edge & (0,1) full share dict[1]=solid 0x7A */
        uint8_t st[64], out[40 * 64];
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 40, 64, 1, 8, QUINCET_DIR_DICT8, 0, 2, 32);
        dmg_wr32(st + 20, 0x80000010u);
        dmg_wr32(st + 24, 0x8000007Au);
        st[28] = 0; st[29] = 1; st[30] = 1; st[31] = 1;
        if (dmg_exact_full_check(st, 32, 40, 64, 1, 0, out)) {
            fprintf(stderr, "FAIL edge: DICT8 edge-before-full decode\n"); bad++;
        } else {
            int ok = 1;
            for (int y = 0; y < 64; y++) {
                for (int x = 0; x < 40; x++) {
                    uint8_t exp = (y < 32 && x < 32) ? 0x10u : 0x7Au;
                    if (out[y * 40 + x] != exp) { ok = 0; break; }
                }
            }
            if (!ok) { fprintf(stderr, "FAIL edge: DICT8 edge-before-full pixels\n"); bad++; }
        }
    }

    /* 3. Worst-case adversarial payloads at exact avail == need and avail == need - 1 */
    {
        uint8_t *buf = (uint8_t *)malloc(20000);
        if (!buf) return 1;

        /* 3a. OS_MONOID (k_os=64, 32 rows x raw m32=0xFFFFFFFF x 32*6bit) at avail=1280, 1279 & RGBA_OPAQUE 1281, 1280 */
        memset(buf, 0, 20000);
        dmg_write_hdr(buf, 32, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(buf + 20, 0u);
        uint8_t *p = buf + 24;
        p[0] = 2u; /* QNC_COLOR_OS_MONOID */
        p[1] = 64u;
        memset(p + 2, 0x55, 64u * 3u);
        dmg_wr32(p + 194, 0xFFFFFFFFu);
        size_t bp = 0;
        for (int y = 0; y < 32; y++) {
            dmg_put_bits(p + 198, &bp, 1u, 1);          /* use_hx = 1 */
            dmg_put_bits(p + 198, &bp, 1u, 1);          /* raw m32 */
            dmg_put_bits(p + 198, &bp, 0xFFFFFFFFu, 32);
            dmg_put_bits(p + 198, &bp, 0u, 1);          /* uniform = 0 */
            for (int x = 0; x < 32; x++) dmg_put_bits(p + 198, &bp, (uint64_t)(x & 63), 6);
        }
        if (dmg_exact_tile_check(buf, 24u + 1280u, 0, 0, 3, 0, NULL) ||
            dmg_exact_tile_check(buf, 24u + 1279u, 0, 0, 3, 0, NULL)) {
            fprintf(stderr, "FAIL edge: OS_MONOID worst-case boundary\n"); bad++;
        }
        memmove(buf + 25, buf + 24, 1280u);
        buf[24] = 0u; /* QNC_RGBA_OPAQUE */
        dmg_write_hdr(buf, 32, 32, 4, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        if (dmg_exact_tile_check(buf, 24u + 1281u, 0, 0, 4, 0, NULL) ||
            dmg_exact_tile_check(buf, 24u + 1280u, 0, 0, 4, 0, NULL)) {
            fprintf(stderr, "FAIL edge: RGBA_OPAQUE OS_MONOID worst-case boundary\n"); bad++;
        }

        /* 3b. RGB_ROWXOR (row_mask=0xFFFFFFFF, all 32*3 channels mode=4 literal 31B -> 3173B) at avail=3200, 3199 */
        memset(buf, 0, 20000);
        dmg_write_hdr(buf, 32, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(buf + 20, 0u);
        p = buf + 24;
        p[0] = 3u; /* QNC_COLOR_RGB_ROWXOR */
        dmg_wr32(p + 1, 0xFFFFFFFFu);
        size_t pos = 5;
        for (int y = 0; y < 32; y++) {
            for (int c = 0; c < 3; c++) {
                p[pos++] = 10u;
                p[pos++] = 4u; /* literal 31 bytes */
                memset(p + pos, 1, 31); pos += 31;
            }
        }
        if (dmg_exact_tile_check(buf, 24u + 3200u, 0, 0, 3, 0, NULL) ||
            dmg_exact_tile_check(buf, 24u + 3199u, 0, 0, 3, 0, NULL)) {
            fprintf(stderr, "FAIL edge: RGB_ROWXOR worst-case boundary\n"); bad++;
        }
        memmove(buf + 25, buf + 24, 3200u);
        buf[24] = 0u; /* QNC_RGBA_OPAQUE */
        dmg_write_hdr(buf, 32, 32, 4, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        if (dmg_exact_tile_check(buf, 24u + 3201u, 0, 0, 4, 0, NULL) ||
            dmg_exact_tile_check(buf, 24u + 3200u, 0, 0, 4, 0, NULL)) {
            fprintf(stderr, "FAIL edge: RGBA_OPAQUE RGB_ROWXOR worst-case boundary\n"); bad++;
        }

        /* 3c. Gray16 & Gray8 worst-case plane (clen=1792 and clen=0, all s=14, M0..M4=64) at avail=5912, 5911 */
        for (int bd = 8; bd <= 16; bd += 8) {
            for (int clen_mode = 0; clen_mode < 2; clen_mode++) {
                uint16_t clen = clen_mode ? 0u : 1792u;
                memset(buf, 0, 20000);
                dmg_write_hdr(buf, 32, 32, 1, (uint8_t)bd, QUINCET_DIR_FLAT32, 0, 0, 24);
                dmg_wr32(buf + 20, 0u);
                p = buf + 24;
                size_t hdr_sz = (bd == 16) ? 8u : 6u;
                dmg_wr16(p + hdr_sz - 4u, 0xFFFFu); /* active_mask */
                dmg_wr16(p + hdr_sz - 2u, clen);
                uint8_t *bs = p + hdr_sz + clen;
                bp = 0;
                for (int b = 0; b < 16; b++) {
                    dmg_put_bits(bs, &bp, 1u, 1); /* split = 1 */
                    for (int g = 0; g < 4; g++) dmg_put_bits(bs, &bp, 0x3u | (14u << 3), 7); /* literal s=14 */
                    dmg_put_bits(bs, &bp, 0u, 1); /* raw mask0 */
                    dmg_put_bits(bs, &bp, 0xFFFFFFFFu, 32); dmg_put_bits(bs, &bp, 0xFFFFFFFFu, 32);
                    dmg_put_bits(bs, &bp, 0u, 32); dmg_put_bits(bs, &bp, 0u, 32); /* sign64 */
                    dmg_put_bits(bs, &bp, 0xFu, 4); /* n_layers = 3 */
                    for (int l = 0; l < 4; l++) {
                        dmg_put_bits(bs, &bp, 0u, 1); /* raw submask */
                        dmg_put_bits(bs, &bp, 0xFFFFFFFFu, 32); dmg_put_bits(bs, &bp, 0xFFFFFFFFu, 32);
                    }
                    dmg_put_bits(bs, &bp, 3u, 2); /* large E_rem */
                    uint32_t erem = (bd == 16) ? 0xFFFFFu : 0xFFFFu;
                    dmg_put_bits(bs, &bp, erem, (bd == 16) ? 20 : 16);
                    dmg_put_dyadic_even(bs, &bp, 64, erem);
                }
                int exp_rc = clen_mode ? -2 : 0;
                if (dmg_exact_tile_check(buf, 24u + 5912u, 0, 0, (size_t)(bd / 8), exp_rc, NULL) ||
                    dmg_exact_tile_check(buf, 24u + 5911u, 0, 0, (size_t)(bd / 8), exp_rc, NULL)) {
                    fprintf(stderr, "FAIL edge: Gray%d clen=%u worst-case boundary\n", bd, clen); bad++;
                }
            }
        }
        free(buf);
    }

    /* 4. QncTailCache fallback paths (off < tc->base, and rel + need > tc->padded_len) */
    {
        /* 4a. off < tc->base: 64x32 RGB8 FLAT32, tile0 at off=16 (OS_MONOID solid-like), tile1 at off=0 */
        uint8_t st[64], out[64 * 32 * 3], crop[64 * 32 * 3];
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 64, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 28);
        dmg_wr32(st + 20, 16u); /* tile 0 -> off=16 (avail=16 < 1280, sets tc.base = 28+16) */
        dmg_wr32(st + 24, 0u);  /* tile 1 -> off=0  (off < tc.base -> fallback!) */
        /* Payload at off=0 (tile 1): OS_MONOID k_os=1, pal=(0x11,0x22,0x33), row_nz_mask=0 */
        st[28] = 2u; st[29] = 1u; st[30] = 0x11u; st[31] = 0x22u; st[32] = 0x33u;
        dmg_wr32(st + 33, 0u);
        /* Payload at off=16 (tile 0): OS_MONOID k_os=1, pal=(0xAA,0xBB,0xCC), row_nz_mask=0 */
        st[44] = 2u; st[45] = 1u; st[46] = 0xAAu; st[47] = 0xBBu; st[48] = 0xCCu;
        dmg_wr32(st + 49, 0u);
        if (dmg_exact_full_check(st, 60, 64, 32, 3, 0, out)) {
            fprintf(stderr, "FAIL edge: QncTailCache off < tc->base full\n"); bad++;
        } else if (out[0] != 0xAAu || out[1] != 0xBBu || out[2] != 0xCCu ||
                   out[32 * 3 + 0] != 0x11u || out[32 * 3 + 1] != 0x22u || out[32 * 3 + 2] != 0x33u) {
            fprintf(stderr, "FAIL edge: QncTailCache off < tc->base pixels\n"); bad++;
        }
        uint8_t *in60 = (uint8_t *)malloc(60);
        if (in60) {
            memcpy(in60, st, 60);
            if (quincet_decode_crop(in60, 60, 0, 0, 64, 32, crop) != 0 || memcmp(out, crop, sizeof(out)) != 0) {
                fprintf(stderr, "FAIL edge: QncTailCache off < tc->base crop\n"); bad++;
            }
            free(in60);
        }

        /* 4b. rel + need > tc->padded_len: tile0 OS_MONOID (need=1280), tile1 YCOCG3 (need=14240) at off1 > off0 */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 64, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 28);
        dmg_wr32(st + 20, 0u);  /* tile 0: OS_MONOID -> tc.padded_len = avail + 1280 */
        dmg_wr32(st + 24, 16u); /* tile 1: YCOCG3 (need=14240 -> rel + need > padded_len -> fallback!) */
        st[28] = 2u; st[29] = 1u; st[30] = 0x44u; st[31] = 0x55u; st[32] = 0x66u;
        dmg_wr32(st + 33, 0u);
        /* Payload at off=16 (tile 1): YCOCG3 with 3 zero planes (dc=0, active_mask=0, clen=0 -> 6B each = 19B total) */
        st[44] = 0u; /* QNC_COLOR_YCOCG3 */
        /* 3 planes all zero bytes (dc=0, active_mask=0, clen=0) -> RGB (0,0,0) */
        if (dmg_exact_full_check(st, 63, 64, 32, 3, 0, out)) {
            fprintf(stderr, "FAIL edge: QncTailCache rel+need > padded_len full\n"); bad++;
        } else if (out[0] != 0x44u || out[1] != 0x55u || out[2] != 0x66u ||
                   out[32 * 3 + 0] != 0u || out[32 * 3 + 1] != 0u || out[32 * 3 + 2] != 0u) {
            fprintf(stderr, "FAIL edge: QncTailCache rel+need > padded_len pixels\n"); bad++;
        }
        uint8_t *in63 = (uint8_t *)malloc(63);
        if (in63) {
            memcpy(in63, st, 63);
            if (quincet_decode_crop(in63, 63, 0, 0, 64, 32, crop) != 0 || memcmp(out, crop, sizeof(out)) != 0) {
                fprintf(stderr, "FAIL edge: QncTailCache rel+need > padded_len crop\n"); bad++;
            }
            free(in63);
        }
    }

    /* 5. qnc_tile_window_needed mode boundaries (RGBA_SOLID_RGBA, RGBA_OPAQUE, invalid modes) */
    {
        uint8_t st[32], tile[1024 * 4];
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 32, 32, 4, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(st + 20, 0u);
        st[24] = 2u; st[25] = 0x12u; st[26] = 0x34u; st[27] = 0x56u; st[28] = 0x78u; /* QNC_RGBA_SOLID_RGBA */
        if (dmg_exact_tile_check(st, 29, 0, 0, 4, 0, tile) ||
            tile[0] != 0x12u || tile[1] != 0x34u || tile[2] != 0x56u || tile[3] != 0x78u) {
            fprintf(stderr, "FAIL edge: RGBA_SOLID_RGBA avail=5\n"); bad++;
        }
        if (dmg_exact_tile_check(st, 28, 0, 0, 4, 0, tile) ||
            tile[0] != 0x12u || tile[1] != 0x34u || tile[2] != 0x56u || tile[3] != 0x00u) {
            fprintf(stderr, "FAIL edge: RGBA_SOLID_RGBA avail=4\n"); bad++;
        }
        if (dmg_exact_tile_check(st, 25, 0, 0, 4, 0, tile) ||
            tile[0] != 0u || tile[1] != 0u || tile[2] != 0u || tile[3] != 0u) {
            fprintf(stderr, "FAIL edge: RGBA_SOLID_RGBA avail=1\n"); bad++;
        }
        if (dmg_exact_tile_check(st, 24, 0, 0, 4, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGBA_SOLID_RGBA avail=0\n"); bad++;
        }

        /* RGBA_OPAQUE avail=1 (zero-padded cmode=0 YCOCG3 -> valid zero tile) & avail=2 bad cmode=5 */
        st[24] = 0u; /* QNC_RGBA_OPAQUE */
        if (dmg_exact_tile_check(st, 25, 0, 0, 4, 0, NULL)) {
            fprintf(stderr, "FAIL edge: RGBA_OPAQUE avail=1\n"); bad++;
        }
        st[25] = 5u; /* invalid cmode */
        if (dmg_exact_tile_check(st, 26, 0, 0, 4, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGBA_OPAQUE avail=2 invalid cmode\n"); bad++;
        }
        st[24] = 3u; /* invalid amode */
        if (dmg_exact_tile_check(st, 25, 0, 0, 4, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGBA invalid amode avail=1\n"); bad++;
        }
        dmg_write_hdr(st, 32, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        st[24] = 5u; /* invalid cmode */
        if (dmg_exact_tile_check(st, 25, 0, 0, 3, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGB invalid cmode avail=1\n"); bad++;
        }
    }

    /* 6. Explicit -2 + zero-fill assertions for individual invalid stream conditions */
    {
        uint8_t st[64];
        /* 6a. Gray8 clen = QNC_CLEN_MAX + 1 (1793) */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 32, 32, 1, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(st + 20, 0u);
        dmg_wr16(st + 28, 1793u);
        if (dmg_exact_tile_check(st, 32, 0, 0, 1, -2, NULL)) {
            fprintf(stderr, "FAIL edge: Gray8 clen=1793\n"); bad++;
        }

        /* 6b. Gray8 s = 15 (QNC_SHIFT_MAX + 1): active_mask=1, split=0, literal s=15 */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 32, 32, 1, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(st + 20, 0u);
        dmg_wr16(st + 26, 1u); /* active_mask = 1 */
        dmg_wr16(st + 28, 0u); /* clen = 0 */
        size_t bp = 0;
        dmg_put_bits(st + 30, &bp, 0u, 1);            /* split = 0 */
        dmg_put_bits(st + 30, &bp, 0x3u | (15u << 3), 7); /* literal s = 15 */
        if (dmg_exact_tile_check(st, 40, 0, 0, 1, -2, NULL)) {
            fprintf(stderr, "FAIL edge: Gray8 s=15\n"); bad++;
        }

        /* 6c. Gray8 s = -1 (negative delta from s_prev=0): split=0, ds=-1 (0x5, 3 bits) */
        memset(st + 30, 0, 10); bp = 0;
        dmg_put_bits(st + 30, &bp, 0u, 1);   /* split = 0 */
        dmg_put_bits(st + 30, &bp, 0x5u, 3); /* ds = -1 -> s = -1 */
        if (dmg_exact_tile_check(st, 40, 0, 0, 1, -2, NULL)) {
            fprintf(stderr, "FAIL edge: Gray8 s=-1\n"); bad++;
        }

        /* 6d. RGB8 OS_MONOID k_os = 65 */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 32, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(st + 20, 0u);
        st[24] = 2u; st[25] = 65u;
        if (dmg_exact_tile_check(st, 32, 0, 0, 3, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGB8 OS_MONOID k_os=65\n"); bad++;
        }

        /* 6e. RGB8 OS_MONOID_GPAL gi >= gpal_count */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 32, 32, 3, 8, QUINCET_DIR_FLAT32, 2, 0, 30); /* 20 + 6 + 4 = 30 */
        dmg_wr32(st + 26, 0u);
        st[30] = 4u; st[31] = 1u; st[32] = 2u; /* k_os=1, gi=2 >= gpal_count=2 */
        if (dmg_exact_tile_check(st, 40, 0, 0, 3, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGB8 GPAL gi >= gpal_count\n"); bad++;
        }

        /* 6f. RGB8 RGB_ROWXOR missing row 0 (row_mask & 1 == 0) */
        memset(st, 0, sizeof(st));
        dmg_write_hdr(st, 32, 32, 3, 8, QUINCET_DIR_FLAT32, 0, 0, 24);
        dmg_wr32(st + 20, 0u);
        st[24] = 3u;
        dmg_wr32(st + 25, 0xFFFFFFFEu);
        if (dmg_exact_tile_check(st, 40, 0, 0, 3, -2, NULL)) {
            fprintf(stderr, "FAIL edge: RGB8 ROWXOR missing row 0\n"); bad++;
        }
    }

    if (bad) return 1;
    puts("PASS decoder edge cases (DICT8/D8U16 full, worst-case reach bounds, tail cache fallbacks, error codes)");
    return 0;
}

static int run_damage_suite(void) {
    static const DmgImg imgs[] = {
        {"Gray8 noise", 128, 128, 1, 8, 0}, {"Gray8 gradient", 100, 70, 1, 8, 1},
        {"Gray16 noise", 96, 96, 1, 16, 0}, {"Gray16 gradient", 100, 64, 1, 16, 1},
        {"RGB noise", 96, 96, 3, 8, 0}, {"RGB gradient", 100, 70, 3, 8, 1},
        {"RGB palette", 128, 64, 3, 8, 2}, {"RGB row-xor", 96, 64, 3, 8, 10},
        {"RGB fracsl3z", 96, 96, 3, 8, 14}, {"RGB many palettes", 544, 544, 3, 8, 11},
        {"RGBA noise", 96, 96, 4, 8, 0}, {"RGBA alpha", 96, 64, 4, 8, 2},
        {"RGBA opaque", 96, 64, 4, 8, 1}, {"RGBA solid", 96, 64, 4, 8, 4},
        {"Gray8 DICT8", 512, 512, 1, 8, 12}, {"Gray8 DICT16", 1280, 1280, 1, 8, 13}};
    for (size_t i = 0; i < sizeof(imgs) / sizeof(imgs[0]); i++)
        if (run_damage_image(&imgs[i])) return 1;
    for (int i = 0; i < 4; i++)
        if (!g_dmg_dir_seen[i]) { fprintf(stderr, "FAIL damage: directory mode %d not covered\n", i); return 1; }
    for (int i = 0; i < 5; i++)
        if (!g_dmg_cmode_seen[i]) { fprintf(stderr, "FAIL damage: RGB colour mode %d not covered\n", i); return 1; }
    for (int i = 0; i < 3; i++)
        if (!g_dmg_amode_seen[i]) { fprintf(stderr, "FAIL damage: RGBA mode %d not covered\n", i); return 1; }
    puts("PASS damaged input (truncation, tile overwrite, u16 fields, byte flips, header and directory)");
    return run_decoder_edge_tests();
}

static int verify_buffer_roundtrip(const char *label, const uint8_t *raw, int w, int h, int ch, int bd,
                                   uint64_t *out_hash) {
    size_t bpp = (size_t)ch * (size_t)(bd / 8);
    size_t raw_bytes = (size_t)w * (size_t)h * bpp;
    size_t cap = quincet_max_compressed_size(w, h, ch, bd);
    uint8_t *enc = (uint8_t *)malloc(cap);
    uint8_t *dec = (uint8_t *)malloc(raw_bytes);
    uint8_t *comp = NULL;
    int failed = 1;
    if (!enc || !dec) goto done;

    size_t csz = quincet_encode(raw, w, h, ch, bd, enc, cap, NULL);
    if (csz == 0) {
        fprintf(stderr, "FAIL stress encode: %s (%dx%d ch=%d bd=%d)\n", label, w, h, ch, bd);
        goto done;
    }
    comp = (uint8_t *)malloc(csz);
    if (!comp) goto done;
    memcpy(comp, enc, csz);

#ifdef QUINCET_CLI_DISPATCH
    if (codec != &qnc_baseline) {
        uint8_t *ref = (uint8_t *)malloc(cap);
        if (!ref || qnc_baseline.encode(raw, w, h, ch, bd, ref, cap, NULL) != csz ||
            memcmp(ref, comp, csz) != 0) {
            fprintf(stderr, "FAIL stress stream mismatch: %s\n", label);
            free(ref);
            goto done;
        }
        free(ref);
    }
#endif

    memset(dec, 0xA5, raw_bytes);
    if (quincet_decode(comp, csz, dec, raw_bytes) != 0 || memcmp(raw, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL stress full decode: %s (%dx%d ch=%d bd=%d)\n", label, w, h, ch, bd);
        goto done;
    }

    QuincetInfo info;
    if (quincet_get_info(comp, csz, &info) != 0) goto done;
    uint8_t tile[QUINCET_TILE_SIZE * QUINCET_TILE_SIZE * 4];
    for (int ty = 0; ty < info.tiles_y; ty++) {
        for (int tx = 0; tx < info.tiles_x; tx++) {
            int x0 = tx * QUINCET_TILE_SIZE, y0 = ty * QUINCET_TILE_SIZE;
            int cols = w - x0 < QUINCET_TILE_SIZE ? w - x0 : QUINCET_TILE_SIZE;
            if (quincet_decode_tile(comp, csz, tx, ty, tile) != 0) {
                fprintf(stderr, "FAIL stress tile rc: %s (%d,%d)\n", label, tx, ty);
                goto done;
            }
            for (int y = 0; y < QUINCET_TILE_SIZE && y0 + y < h; y++) {
                const uint8_t *ref = raw + ((size_t)(y0 + y) * (size_t)w + (size_t)x0) * bpp;
                if (memcmp(tile + (size_t)y * QUINCET_TILE_SIZE * bpp, ref, (size_t)cols * bpp) != 0) {
                    fprintf(stderr, "FAIL stress tile pixel: %s (%d,%d row=%d)\n", label, tx, ty, y);
                    goto done;
                }
            }
        }
    }

    /* Full-frame and partial crop checks */
    int cw = (w > 19) ? 19 : w, chh = (h > 17) ? 17 : h;
    int cx = (w > cw) ? (w - cw) / 2 : 0, cy = (h > chh) ? (h - chh) / 2 : 0;
    size_t crop_bytes = (size_t)cw * (size_t)chh * bpp;
    memset(dec, 0xA5, crop_bytes);
    if (quincet_decode_crop(comp, csz, cx, cy, cw, chh, dec) != 0) {
        fprintf(stderr, "FAIL stress crop rc: %s\n", label);
        goto done;
    }
    for (int y = 0; y < chh; y++) {
        const uint8_t *ref = raw + ((size_t)(cy + y) * (size_t)w + (size_t)cx) * bpp;
        if (memcmp(ref, dec + (size_t)y * (size_t)cw * bpp, (size_t)cw * bpp) != 0) {
            fprintf(stderr, "FAIL stress crop pixel: %s row=%d\n", label, y);
            goto done;
        }
    }

    if (out_hash) *out_hash ^= fnv1a64(comp, csz);
    failed = 0;
done:
    free(enc); free(dec); free(comp);
    return failed;
}

static int run_stress_edge_tests(void) {
    uint64_t shash = 0;
    uint16_t tile[1024];

    /* 1. Gray16 sparse 17 spikes of 65535 (triggers E_rem > 2^20 at s=0) */
    memset(tile, 0, sizeof(tile));
    for (int g = 0; g < 4; g++) {
        int limit = (g == 0) ? 5 : 4, placed = 0;
        for (int dr = 0; dr < 4 && placed < limit; dr++) {
            for (int dc = 0; dc < 4 && placed < limit; dc++) {
                int r = dr, c = g * 4 + dc;
                tile[r * 32 + (((r & 1) == 0) ? (2 * c + 1) : (2 * c))] = 65535u;
                placed++;
            }
        }
    }
    if (verify_buffer_roundtrip("gray16_sparse17_spikes", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    /* 2. Gray16 sparse 24 spikes of 65535 (max nnz<=24 with s64=0, s4=0) */
    memset(tile, 0, sizeof(tile));
    for (int g = 0; g < 4; g++) {
        int placed = 0;
        for (int dr = 0; dr < 4 && placed < 6; dr++) {
            for (int dc = 0; dc < 4 && placed < 6; dc++) {
                int r = dr, c = g * 4 + dc;
                tile[r * 32 + (((r & 1) == 0) ? (2 * c + 1) : (2 * c))] = 65535u;
                placed++;
            }
        }
    }
    if (verify_buffer_roundtrip("gray16_sparse24_spikes", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    /* 3. Gray16 24x65535 + 1x1 (nz_tot=25, split_s=1 with 3 groups at s=0 -> E_rem > 2^20) */
    tile[3 * 32 + 6] = 1u;
    if (verify_buffer_roundtrip("gray16_split_s_overflow", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    /* 4. Gray16 all 8 L1-cardinal superblocks with 24 spikes each (multi-block E_rem overflow) */
    memset(tile, 0, sizeof(tile));
    for (int by = 0; by < 8; by++) {
        for (int g = 0; g < 4; g++) {
            int placed = 0;
            for (int dr = 0; dr < 4 && placed < 6; dr++) {
                for (int dc = 0; dc < 4 && placed < 6; dc++) {
                    int r = by * 4 + dr, c = g * 4 + dc;
                    tile[r * 32 + (((r & 1) == 0) ? (2 * c + 1) : (2 * c))] = 65535u;
                    placed++;
                }
            }
        }
    }
    if (verify_buffer_roundtrip("gray16_all_l1_sparse24", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    /* 5. Gray16 LL 4x4 checkerboard + L3 spikes (RWHT AC amplification + E_rem overflow in b=0) */
    memset(tile, 0, sizeof(tile));
    for (int rr = 0; rr < 4; rr++)
        for (int cc = 0; cc < 4; cc++)
            tile[(rr * 8) * 32 + (cc * 8)] = ((rr + cc) & 1) ? 65535u : 0u;
    if (verify_buffer_roundtrip("gray16_ll_checkerboard", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;
    for (int rr = 0; rr < 4; rr++)
        for (int cc = 0; cc < 4; cc++)
            tile[(rr * 8 + 4) * 32 + (cc * 8 + 4)] = 65535u;
    if (verify_buffer_roundtrip("gray16_ll_plus_l3_spikes", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    /* 6. Gray16 full checkerboard, random 16-bit, solid 0 & 65535 */
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < 32; c++)
            tile[r * 32 + c] = ((r + c) & 1) ? 65535u : 0u;
    if (verify_buffer_roundtrip("gray16_checkerboard", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    g_rng = 0x51A7E16u;
    for (int i = 0; i < 1024; i++) tile[i] = (uint16_t)(xorshift32() & 0xFFFFu);
    if (verify_buffer_roundtrip("gray16_random16", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    memset(tile, 0, sizeof(tile));
    if (verify_buffer_roundtrip("gray16_solid0", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;
    for (int i = 0; i < 1024; i++) tile[i] = 65535u;
    if (verify_buffer_roundtrip("gray16_solid65535", (const uint8_t *)tile, 32, 32, 1, 16, &shash)) return 1;

    /* 7. Gray16 non-multiple-of-32 dimensions with extreme spikes */
    {
        const int g16_dims[][2] = {{1, 1}, {17, 19}, {33, 33}, {65, 49}};
        for (size_t d = 0; d < sizeof(g16_dims) / sizeof(g16_dims[0]); d++) {
            int w = g16_dims[d][0], h = g16_dims[d][1];
            uint16_t *buf = (uint16_t *)calloc((size_t)w * (size_t)h, sizeof(uint16_t));
            if (!buf) return 1;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    buf[(size_t)y * (size_t)w + (size_t)x] = (((x + y) & 1) && ((x * 7 + y * 13) % 3 == 0)) ? 65535u : 0u;
            int rc = verify_buffer_roundtrip("gray16_non32_spikes", (const uint8_t *)buf, w, h, 1, 16, &shash);
            free(buf);
            if (rc) return 1;
        }
    }

    /* 8. RGB8 extreme FRACSL3Z stress: strongly anti-correlated even rows + full-swing odd-row spikes */
    {
        uint8_t rgb[1024 * 3];
        for (int y = 0; y < 32; y++) {
            for (int x = 0; x < 32; x++) {
                uint8_t *px = rgb + (y * 32 + x) * 3;
                if ((y & 1) == 0) {
                    int g = (x * 8) & 255;
                    int r = 255 - g;
                    int b = (x & 1) ? 255 : 0;
                    px[0] = (uint8_t)r; px[1] = (uint8_t)g; px[2] = (uint8_t)b;
                } else {
                    int sp = ((x & 1) == 0);
                    px[0] = sp ? 255u : 0u; px[1] = sp ? 255u : 0u; px[2] = sp ? 255u : 0u;
                }
            }
        }
        if (verify_buffer_roundtrip("rgb8_fracsl3z_extreme", rgb, 32, 32, 3, 8, &shash)) return 1;
    }

    printf("PASS 16-bit overflow & extreme stress tests (stress_hash=%016llx)\n", (unsigned long long)shash);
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
    if (run_large_gray8()) return 1;
    if (run_stress_edge_tests()) return 1;
    return run_damage_suite();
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
