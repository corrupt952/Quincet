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
