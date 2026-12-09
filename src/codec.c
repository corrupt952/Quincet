/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"
#include "rwt_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* === Threading, Atomics & TLS Tile Slabs (SPEC §4) === */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>
#if _WIN32_WINNT >= 0x0600
#define RWT_HAS_WIN32_TP 1
#else
#define RWT_HAS_WIN32_TP 0
#endif
typedef HANDLE rwt_thread_t;
#define RWT_THREAD_RET       DWORD WINAPI
#define RWT_THREAD_RET_VAL   0
static inline int rwt_thread_create(rwt_thread_t *t, DWORD (WINAPI *fn)(void *), void *arg) {
    *t = CreateThread(NULL, 0, fn, arg, 0, NULL);
    return (*t != NULL) ? 0 : -1;
}
static inline void rwt_thread_join(rwt_thread_t t) {
    if (t) {
        WaitForSingleObject(t, INFINITE);
        CloseHandle(t);
    }
}
static inline uint32_t rwt_atomic_fetch_add_u32(volatile uint32_t *p) {
    return (uint32_t)(InterlockedIncrement((volatile LONG *)p) - 1);
}
static inline rwt_status_t rwt_atomic_load_err(const volatile rwt_status_t *p) {
    return (rwt_status_t)(*(const volatile LONG *)p);
}
static inline void rwt_atomic_set_first_err(volatile rwt_status_t *p, rwt_status_t st) {
    InterlockedCompareExchange((volatile LONG *)p, (LONG)st, (LONG)RWT_OK);
}
#else
#define RWT_HAS_WIN32_TP 0
#include <pthread.h>
#include <unistd.h>
typedef pthread_t rwt_thread_t;
#define RWT_THREAD_RET       void *
#define RWT_THREAD_RET_VAL   NULL
static inline int rwt_thread_create(rwt_thread_t *t, void *(*fn)(void *), void *arg) {
    return pthread_create(t, NULL, fn, arg);
}
static inline void rwt_thread_join(rwt_thread_t t) {
    pthread_join(t, NULL);
}
static inline uint32_t rwt_atomic_fetch_add_u32(uint32_t *p) {
    return __atomic_fetch_add(p, 1u, __ATOMIC_RELAXED);
}
static inline rwt_status_t rwt_atomic_load_err(const rwt_status_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void rwt_atomic_set_first_err(rwt_status_t *p, rwt_status_t st) {
    rwt_status_t expected = RWT_OK;
    __atomic_compare_exchange_n(p, &expected, st, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}
#endif

#if defined(__APPLE__) && defined(__BLOCKS__)
#include <dispatch/dispatch.h>
#define RWT_HAS_GCD 1
#else
#define RWT_HAS_GCD 0
#endif

/* Per-thread reusable tile slab for <= 256x256 (16-byte aligned for safe int16/int32/uint16 reuse) */
#define RWT_PALETTE_MAX 64
#define RWT_SPLIT_HF_DENSITY_DIV (32u)
#define RWT_SPLIT_HF_MIN_NZ (128u)
typedef union {
    RWT_ALIGN16 int16_t i16[RWT_TLS_SLAB_ELEMS];
    int32_t  i32[RWT_TLS_SLAB_ELEMS / 2u];
    uint16_t u16[RWT_TLS_SLAB_ELEMS];
    uint8_t  u8[RWT_TLS_SLAB_ELEMS * sizeof(int16_t)];
} rwt_tls_slab_u;

typedef union {
    RWT_ALIGN16 uint8_t u8[RWT_TLS_ROI_BYTES];
    uint16_t u16[RWT_TLS_ROI_BYTES / 2u];
} rwt_tls_roi_u;

static RWT_TLS rwt_tls_slab_u tls_tile_slab_u;
static RWT_TLS rwt_tls_roi_u  tls_roi_pixels_u;

static inline void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint16_t get_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t get_u64_le(const uint8_t *p) {
    return (uint64_t)get_u32_le(p) | ((uint64_t)get_u32_le(p + 4) << 32);
}

static uint32_t detect_threads(uint32_t requested) {
    if (requested > 0) return requested;
/* === Threading, Atomics & TLS Tile Slabs (SPEC §4) === */

#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    long n = (long)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (n < 1) return 1;
    if (n > 32) return 32;
    return (uint32_t)n;
}

static uint32_t select_threads(uint32_t requested, uint32_t total_tiles) {
    uint32_t nthreads = detect_threads(requested);
#if !RWT_HAS_GCD
    if (requested == 0 && total_tiles <= 64u && nthreads > 16u) {
        nthreads = 16u;
    }
#endif
    if (nthreads > total_tiles) nthreads = total_tiles;
    return nthreads;
}

/* === Format Validation, Quality Mapping & Tile Deblocking (SPEC §3, §4) === */

static bool rwt_format_supported(uint8_t ch, uint8_t bd, uint8_t is_float) {
    if (ch != 1 && ch != 3 && ch != 4) return false;
    if (bd != 8 && bd != 10 && bd != 12 && bd != 16) return false;
    if (is_float && bd != 16) return false;
    return true;
}

static bool rwt_calc_tiles_and_bytes(
    uint32_t w, uint32_t h, uint16_t tile_size,
    uint8_t ch, uint8_t bit_depth,
    uint32_t *out_tx, uint32_t *out_ty, uint32_t *out_total, size_t *out_bytes)
{
    if (w == 0 || h == 0 || tile_size == 0 || tile_size > 512) return false;
    uint64_t tx = ((uint64_t)w + (uint64_t)tile_size - 1u) / (uint64_t)tile_size;
    uint64_t ty = ((uint64_t)h + (uint64_t)tile_size - 1u) / (uint64_t)tile_size;
    if (tx > 0xFFFFFFFFull || ty > 0xFFFFFFFFull) return false;
    uint64_t total = tx * ty;
    if (total > 0xFFFFFFFFull) return false;
    uint64_t sb = (bit_depth > 8) ? 2ull : 1ull;
    if ((uint64_t)w * (uint64_t)ch * sb > (uint64_t)UINT32_MAX) return false;
    uint64_t px = (uint64_t)w * (uint64_t)h;
    if (px / w != h) return false;
    uint64_t bytes = px * (uint64_t)ch * sb;
    if (bytes / ((uint64_t)ch * sb) != px) return false;
    if (bytes > (uint64_t)SIZE_MAX) return false;
    if (out_tx) *out_tx = (uint32_t)tx;
    if (out_ty) *out_ty = (uint32_t)ty;
    if (out_total) *out_total = (uint32_t)total;
    if (out_bytes) *out_bytes = (size_t)bytes;
    return true;
}

static void quality_to_qsteps_bd(uint8_t quality, uint8_t bit_depth, uint16_t *qstep_y, uint16_t *qstep_c) {
    if (quality >= 100) {
        *qstep_y = 1;
        *qstep_c = 1;
        return;
    }
    if (quality < 1) quality = 1;
    double inv = (double)(100 - quality) / 100.0;
    if (bit_depth <= 8) {
        double qy = 1.5 + 16.0 * inv + 75.0 * inv * inv;
        if (qy < 2.0) qy = 2.0;
        if (qy > 160.0) qy = 160.0;
        uint16_t q = (uint16_t)(qy + 0.5);
        *qstep_y = q;
        *qstep_c = q;
    } else {
        double scale = (double)(1u << (bit_depth - 8));
        double qy = (0.5 + 16.0 * inv + 75.0 * inv * inv) * scale;
        if (qy < 2.0) qy = 2.0;
        if (qy > 40960.0) qy = 40960.0;
        uint16_t q = (uint16_t)(qy + 0.5);
        *qstep_y = q;
        *qstep_c = q;
    }
}

rwt_encode_opts_t rwt_default_encode_opts(void) {
    rwt_encode_opts_t o;
    o.quality = 85;
    o.tile_size = 256;
    o.wavelet_type = RWT_WAVELET_97;
    o.wavelet_levels = 3;
    o.threads = 0;
    return o;
}

rwt_decode_opts_t rwt_default_decode_opts(void) {
    rwt_decode_opts_t o;
    o.threads = 0;
    o.deblock = true;
    o.verify_crc = false;
    return o;
}

static inline uint8_t clamp_u8_i32(int32_t v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static inline void deblock_4tap(
    int32_t p1, uint8_t *p0_ptr, uint8_t *q0_ptr, int32_t q1,
    int32_t beta, int32_t alpha, int32_t tc)
{
    int32_t p0 = *p0_ptr;
    int32_t q0 = *q0_ptr;
    int32_t diff = q0 - p0;
    int32_t adiff = diff < 0 ? -diff : diff;
    int32_t dp = p1 - p0; if (dp < 0) dp = -dp;
    int32_t dq = q1 - q0; if (dq < 0) dq = -dq;
    if (adiff > 0 && adiff < beta && dp < alpha && dq < alpha) {
        int32_t delta = diff / 3;
        if (delta > tc) delta = tc;
        else if (delta < -tc) delta = -tc;
        *p0_ptr = clamp_u8_i32(p0 + delta);
        *q0_ptr = clamp_u8_i32(q0 - delta);
    }
}

RWT_INTERNAL_FUNC void rwt_internal_deblock_strided(
    uint8_t *data,
    uint32_t width,
    uint32_t height,
    size_t row_bytes,
    uint8_t channels,
    uint32_t origin_x,
    uint32_t origin_y,
    uint32_t tile_size,
    uint8_t quality)
{
    if (!data || quality >= 100 || tile_size < 4) return;
    uint16_t qy = 1, qc = 1;
    quality_to_qsteps_bd(quality, 8, &qy, &qc);
    if (qy <= 2) return;

    int32_t beta = (int32_t)qy * 2;
    if (beta < 4) beta = 4;
    if (beta > 24) beta = 24;
    int32_t alpha = beta / 2;
    if (alpha < 3) alpha = 3;
    int32_t tc = (int32_t)qy / 2;
    if (tc < 1) tc = 1;

    uint32_t w = width;
    uint32_t h = height;
    uint8_t ch = channels;
    uint8_t color_ch = (ch >= 3) ? 3 : ch;
    size_t stride = row_bytes;

    uint64_t first_vx = ((uint64_t)(origin_x / tile_size) + 1ull) * (uint64_t)tile_size;
    uint64_t end_x = (uint64_t)origin_x + (uint64_t)w;
    for (uint64_t gx = first_vx; gx < end_x; gx += (uint64_t)tile_size) {
        uint32_t lx = (uint32_t)(gx - (uint64_t)origin_x);
        if (w < 4u || lx < 2u || lx > w - 2u) continue;
        for (uint32_t y = 0; y < h; y++) {
            uint8_t *row = data + (size_t)y * stride;
            for (uint8_t c = 0; c < color_ch; c++) {
                deblock_4tap(
                    row[(size_t)(lx - 2) * ch + c],
                    &row[(size_t)(lx - 1) * ch + c],
                    &row[(size_t)(lx + 0) * ch + c],
                    row[(size_t)(lx + 1) * ch + c],
                    beta, alpha, tc);
            }
        }
    }

    uint64_t first_hy = ((uint64_t)(origin_y / tile_size) + 1ull) * (uint64_t)tile_size;
    uint64_t end_y = (uint64_t)origin_y + (uint64_t)h;
    for (uint64_t gy = first_hy; gy < end_y; gy += (uint64_t)tile_size) {
        uint32_t ly = (uint32_t)(gy - (uint64_t)origin_y);
        if (h < 4u || ly < 2u || ly > h - 2u) continue;
        uint8_t *r_p1 = data + (size_t)(ly - 2) * stride;
        uint8_t *r_p0 = data + (size_t)(ly - 1) * stride;
        uint8_t *r_q0 = data + (size_t)(ly + 0) * stride;
        uint8_t *r_q1 = data + (size_t)(ly + 1) * stride;
        for (uint32_t x = 0; x < w; x++) {
            for (uint8_t c = 0; c < color_ch; c++) {
                size_t off = (size_t)x * ch + c;
                deblock_4tap(r_p1[off], &r_p0[off], &r_q0[off], r_q1[off], beta, alpha, tc);
            }
        }
    }
}

static void deblock_tile_boundaries(
    rwt_image_t *img,
    uint32_t origin_x,
    uint32_t origin_y,
    uint32_t tile_size,
    uint8_t quality)
{
    if (!img || !img->data) return;
    rwt_internal_deblock_strided(
        img->data, img->width, img->height,
        (size_t)img->width * (size_t)img->channels,
        img->channels, origin_x, origin_y, tile_size, quality);
}

typedef struct {
    const uint8_t *base;
    size_t total_size;
    uint64_t chunk_off;
    uint32_t chunk_count;
    bool verify_crc;
} rwt_raw_chunks_t;

static inline rwt_status_t raw_get_chunk(
    const rwt_raw_chunks_t *rc,
    uint32_t index,
    bool verify_crc,
    const uint8_t **out_ptr,
    uint32_t *out_size)
{
    if (index >= rc->chunk_count) return RWT_ERR_INVALID_ARG;
    const uint8_t *ce = rc->base + rc->chunk_off + (size_t)index * RWT_CHUNK_ENTRY_SIZE;
    uint64_t poff = get_u64_le(ce + 8);
    uint32_t psz = get_u32_le(ce + 16);
    if (poff > rc->total_size || psz > rc->total_size - poff) return RWT_ERR_CORRUPT;
    if (RWT_UNLIKELY(verify_crc)) {
        uint32_t expected_crc = get_u32_le(ce + 20);
        if (rwt_crc32(rc->base + poff, psz) != expected_crc) {
            return RWT_ERR_CRC_MISMATCH;
        }
    }
    *out_ptr = rc->base + poff;
    *out_size = psz;
    return RWT_OK;
}

static bool any_wavelet_tile_raw(const rwt_raw_chunks_t *rc, uint32_t total_tiles) {
    for (uint32_t i = 0; i < total_tiles; i++) {
        const uint8_t *ptr = NULL;
        uint32_t sz = 0;
        if (raw_get_chunk(rc, i, false, &ptr, &sz) == RWT_OK && sz >= RWT_TILE_HEADER_SIZE) {
            if ((get_u16_le(ptr + 10) & RWT_TILE_FLAG_PALETTE) == 0) return true;
        }
    }
    return false;
}

static bool any_wavelet_tile_raw_roi(
    const rwt_raw_chunks_t *rc,
    uint32_t tiles_x,
    uint32_t gx0, uint32_t gy0,
    uint32_t gx1, uint32_t gy1)
{
    for (uint32_t gy = gy0; gy <= gy1; gy++) {
        for (uint32_t gx = gx0; gx <= gx1; gx++) {
            uint32_t i = gy * tiles_x + gx;
            const uint8_t *ptr = NULL;
            uint32_t sz = 0;
            if (raw_get_chunk(rc, i, false, &ptr, &sz) == RWT_OK && sz >= RWT_TILE_HEADER_SIZE) {
                if ((get_u16_le(ptr + 10) & RWT_TILE_FLAG_PALETTE) == 0) return true;
            }
        }
    }
    return false;
}

void rwt_image_free(rwt_image_t *img) {
    if (!img) return;
    free(img->data);
    memset(img, 0, sizeof(*img));
}

/* === Palette Tile Bypass Codec (SPEC §3) === */

static inline uint32_t pack_pixel_key(const uint8_t *p, uint8_t ch) {
    if (ch == 1) return (uint32_t)p[0];
    uint32_t a = (ch == 4) ? (uint32_t)p[3] : 0xFFu;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | (a << 24);
}

static uint8_t try_extract_palette(
    const uint8_t *tile_src,
    uint32_t tw,
    uint32_t th,
    uint32_t stride,
    uint8_t ch,
    uint32_t palette_keys[RWT_PALETTE_MAX],
    int16_t *out_deltas)
{
    uint32_t ht_keys[256];
    uint8_t ht_vals[256];
    uint8_t ht_used[256];
    memset(ht_used, 0, sizeof(ht_used));

    uint8_t count = 0;
    int16_t prev_row_first = 0;
    uint32_t mru_key = 0;
    uint8_t mru_idx = 0;
    bool has_mru = false;

    for (uint32_t y = 0; y < th; y++) {
        const uint8_t *row = tile_src + (size_t)y * stride;
        int16_t prev = (y == 0) ? 0 : prev_row_first;
        for (uint32_t x = 0; x < tw; x++) {
            uint32_t key = pack_pixel_key(row + (size_t)x * ch, ch);
            uint8_t idx = 0;
            if (RWT_LIKELY(has_mru && key == mru_key)) {
                idx = mru_idx;
            } else {
                uint32_t slot = ((key * 2654435761u) >> 24) & 255u;
                for (;;) {
                    if (!ht_used[slot]) {
                        if (count >= RWT_PALETTE_MAX) return 0;
                        ht_used[slot] = 1;
                        ht_keys[slot] = key;
                        idx = count++;
                        ht_vals[slot] = idx;
                        palette_keys[idx] = key;
                        break;
                    }
                    if (ht_keys[slot] == key) {
                        idx = ht_vals[slot];
                        break;
                    }
                    slot = (slot + 1u) & 255u;
                }
                mru_key = key;
                mru_idx = idx;
                has_mru = true;
            }
            if (x == 0) prev_row_first = (int16_t)idx;
            out_deltas[(size_t)y * tw + x] = (int16_t)((int16_t)idx - prev);
            prev = (int16_t)idx;
        }
    }
    return count;
}

static rwt_status_t encode_palette_tile(
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    uint8_t ch,
    uint8_t pal_count,
    const uint32_t palette_keys[RWT_PALETTE_MAX],
    const int16_t *deltas,
    uint8_t **out_data,
    uint32_t *out_size)
{
    size_t npix = (size_t)tw * (size_t)th;
    uint8_t *enc_idx = NULL;
    size_t sz_idx = 0;
    rwt_status_t st = rwt_entropy_encode_coeffs(deltas, npix, &enc_idx, &sz_idx);
    if (st != RWT_OK) return st;

    size_t pal_bytes = (size_t)pal_count * (size_t)ch;
    size_t total_payload = RWT_TILE_HEADER_SIZE + 1 + pal_bytes + 4 + sz_idx;
    uint8_t *buf = (uint8_t *)malloc(total_payload);
    if (!buf) {
        free(enc_idx);
        return RWT_ERR_OOM;
    }

    put_u16_le(buf + 0, (uint16_t)tw);
    put_u16_le(buf + 2, (uint16_t)th);
    put_u16_le(buf + 4, qstep_y);
    put_u16_le(buf + 6, qstep_c);
    buf[8] = levels;
    buf[9] = wavelet_type;
    put_u16_le(buf + 10, RWT_TILE_FLAG_PALETTE);

    size_t pos = RWT_TILE_HEADER_SIZE;
    buf[pos++] = pal_count;
    for (uint8_t i = 0; i < pal_count; i++) {
        uint32_t k = palette_keys[i];
        buf[pos++] = (uint8_t)(k & 0xFFu);
        if (ch >= 3) {
            buf[pos++] = (uint8_t)((k >> 8) & 0xFFu);
            buf[pos++] = (uint8_t)((k >> 16) & 0xFFu);
            if (ch == 4) buf[pos++] = (uint8_t)((k >> 24) & 0xFFu);
        }
    }
    put_u32_le(buf + pos, (uint32_t)sz_idx);
    pos += 4;
    if (sz_idx > 0) memcpy(buf + pos, enc_idx, sz_idx);

    free(enc_idx);
    *out_data = buf;
    *out_size = (uint32_t)total_payload;
    return RWT_OK;
}

static rwt_status_t decode_palette_tile(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t tw,
    uint32_t th,
    int16_t *deltas)
{
    uint8_t ch = img->channels;
    size_t pos = RWT_TILE_HEADER_SIZE;
    if (pos + 1 > tile_size_bytes) return RWT_ERR_CORRUPT;
    uint8_t pal_count = tile_buf[pos++];
    if (pal_count == 0 || pal_count > RWT_PALETTE_MAX) return RWT_ERR_CORRUPT;

    size_t pal_bytes = (size_t)pal_count * (size_t)ch;
    if (pos + pal_bytes + 4 > tile_size_bytes) return RWT_ERR_CORRUPT;
    const uint8_t *pal = tile_buf + pos;
    pos += pal_bytes;

    uint32_t sz_idx = get_u32_le(tile_buf + pos);
    pos += 4;
    if (sz_idx > tile_size_bytes - pos) return RWT_ERR_CORRUPT;

    size_t npix = (size_t)tw * (size_t)th;
    rwt_status_t st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_idx, deltas, npix);
    if (st != RWT_OK) return st;

    uint32_t stride = img->width * (uint32_t)ch;
    uint8_t *tile_dst = img->data + (size_t)ty * stride + (size_t)tx * ch;
    int32_t prev_row_first = 0;

    for (uint32_t y = 0; y < th; y++) {
        uint8_t *dst = tile_dst + (size_t)y * stride;
        int32_t prev = (y == 0) ? 0 : prev_row_first;
        const int16_t *drow = deltas + (size_t)y * tw;
        for (uint32_t x = 0; x < tw; x++) {
            int32_t idx = prev + (int32_t)drow[x];
            if (idx < 0 || idx >= (int32_t)pal_count) return RWT_ERR_CORRUPT;
            if (x == 0) prev_row_first = idx;
            prev = idx;
            const uint8_t *c = pal + (size_t)idx * ch;
            uint8_t *p = dst + (size_t)x * ch;
            p[0] = c[0];
            if (ch >= 3) {
                p[1] = c[1];
                p[2] = c[2];
                if (ch == 4) p[3] = c[3];
            }
        }
    }
    return RWT_OK;
}

static inline uint64_t pack_pixel_key_16(const uint16_t *p, uint8_t ch) {
    if (ch == 1) return (uint64_t)p[0];
    uint64_t a = (ch == 4) ? (uint64_t)p[3] : 0xFFFFull;
    return (uint64_t)p[0] | ((uint64_t)p[1] << 16) | ((uint64_t)p[2] << 32) | (a << 48);
}

static uint8_t try_extract_palette_16(
    const uint16_t *tile_src,
    uint32_t tw,
    uint32_t th,
    uint32_t stride_samples,
    uint8_t ch,
    uint64_t palette_keys[RWT_PALETTE_MAX],
    int16_t *out_deltas)
{
    uint64_t ht_keys[256];
    uint8_t ht_vals[256];
    uint8_t ht_used[256];
    memset(ht_used, 0, sizeof(ht_used));

    uint8_t count = 0;
    int16_t prev_row_first = 0;
    uint64_t mru_key = 0;
    uint8_t mru_idx = 0;
    bool has_mru = false;

    for (uint32_t y = 0; y < th; y++) {
        const uint16_t *row = tile_src + (size_t)y * stride_samples;
        int16_t prev = (y == 0) ? 0 : prev_row_first;
        for (uint32_t x = 0; x < tw; x++) {
            uint64_t key = pack_pixel_key_16(row + (size_t)x * ch, ch);
            uint8_t idx = 0;
            if (RWT_LIKELY(has_mru && key == mru_key)) {
                idx = mru_idx;
            } else {
                uint32_t slot = (uint32_t)(((key * 11400714819323198485ull) >> 56) & 255u);
                for (;;) {
                    if (!ht_used[slot]) {
                        if (count >= RWT_PALETTE_MAX) return 0;
                        ht_used[slot] = 1;
                        ht_keys[slot] = key;
                        idx = count++;
                        ht_vals[slot] = idx;
                        palette_keys[idx] = key;
                        break;
                    }
                    if (ht_keys[slot] == key) {
                        idx = ht_vals[slot];
                        break;
                    }
                    slot = (slot + 1u) & 255u;
                }
                mru_key = key;
                mru_idx = idx;
                has_mru = true;
            }
            if (x == 0) prev_row_first = (int16_t)idx;
            out_deltas[(size_t)y * tw + x] = (int16_t)((int16_t)idx - prev);
            prev = (int16_t)idx;
        }
    }
    return count;
}

static rwt_status_t encode_palette_tile_16(
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    uint8_t ch,
    uint8_t pal_count,
    const uint64_t palette_keys[RWT_PALETTE_MAX],
    const int16_t *deltas,
    uint8_t **out_data,
    uint32_t *out_size)
{
    size_t npix = (size_t)tw * (size_t)th;
    uint8_t *enc_idx = NULL;
    size_t sz_idx = 0;
    rwt_status_t st = rwt_entropy_encode_coeffs(deltas, npix, &enc_idx, &sz_idx);
    if (st != RWT_OK) return st;

    size_t pal_bytes = (size_t)pal_count * (size_t)ch * 2u;
    size_t total_payload = RWT_TILE_HEADER_SIZE + 1 + pal_bytes + 4 + sz_idx;
    uint8_t *buf = (uint8_t *)malloc(total_payload);
    if (!buf) {
        free(enc_idx);
        return RWT_ERR_OOM;
    }

    put_u16_le(buf + 0, (uint16_t)tw);
    put_u16_le(buf + 2, (uint16_t)th);
    put_u16_le(buf + 4, qstep_y);
    put_u16_le(buf + 6, qstep_c);
    buf[8] = levels;
    buf[9] = wavelet_type;
    put_u16_le(buf + 10, RWT_TILE_FLAG_PALETTE);

    size_t pos = RWT_TILE_HEADER_SIZE;
    buf[pos++] = pal_count;
    for (uint8_t i = 0; i < pal_count; i++) {
        uint64_t k = palette_keys[i];
        put_u16_le(buf + pos, (uint16_t)(k & 0xFFFFu)); pos += 2;
        if (ch >= 3) {
            put_u16_le(buf + pos, (uint16_t)((k >> 16) & 0xFFFFu)); pos += 2;
            put_u16_le(buf + pos, (uint16_t)((k >> 32) & 0xFFFFu)); pos += 2;
            if (ch == 4) {
                put_u16_le(buf + pos, (uint16_t)((k >> 48) & 0xFFFFu)); pos += 2;
            }
        }
    }
    put_u32_le(buf + pos, (uint32_t)sz_idx);
    pos += 4;
    if (sz_idx > 0) memcpy(buf + pos, enc_idx, sz_idx);

    free(enc_idx);
    *out_data = buf;
    *out_size = (uint32_t)total_payload;
    return RWT_OK;
}

static rwt_status_t decode_palette_tile_16(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t tw,
    uint32_t th,
    int16_t *deltas)
{
    uint8_t ch = img->channels;
    size_t pos = RWT_TILE_HEADER_SIZE;
    if (pos + 1 > tile_size_bytes) return RWT_ERR_CORRUPT;
    uint8_t pal_count = tile_buf[pos++];
    if (pal_count == 0 || pal_count > RWT_PALETTE_MAX) return RWT_ERR_CORRUPT;

    size_t pal_bytes = (size_t)pal_count * (size_t)ch * 2u;
    if (pos + pal_bytes + 4 > tile_size_bytes) return RWT_ERR_CORRUPT;
    const uint8_t *pal = tile_buf + pos;
    pos += pal_bytes;

    uint32_t sz_idx = get_u32_le(tile_buf + pos);
    pos += 4;
    if (sz_idx > tile_size_bytes - pos) return RWT_ERR_CORRUPT;

    size_t npix = (size_t)tw * (size_t)th;
    rwt_status_t st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_idx, deltas, npix);
    if (st != RWT_OK) return st;

    uint16_t pal16[RWT_PALETTE_MAX * 4];
    for (size_t i = 0; i < (size_t)pal_count * ch; i++) {
        pal16[i] = get_u16_le(pal + i * 2);
    }

    uint32_t stride_samples = img->width * (uint32_t)ch;
    uint16_t *tile_dst = (uint16_t *)(void *)img->data + (size_t)ty * stride_samples + (size_t)tx * ch;
    int32_t prev_row_first = 0;

    for (uint32_t y = 0; y < th; y++) {
        uint16_t *dst = tile_dst + (size_t)y * stride_samples;
        int32_t prev = (y == 0) ? 0 : prev_row_first;
        const int16_t *drow = deltas + (size_t)y * tw;
        for (uint32_t x = 0; x < tw; x++) {
            int32_t idx = prev + (int32_t)drow[x];
            if (idx < 0 || idx >= (int32_t)pal_count) return RWT_ERR_CORRUPT;
            if (x == 0) prev_row_first = idx;
            prev = idx;
            const uint16_t *c = pal16 + (size_t)idx * ch;
            uint16_t *p = dst + (size_t)x * ch;
            p[0] = c[0];
            if (ch >= 3) {
                p[1] = c[1];
                p[2] = c[2];
                if (ch == 4) p[3] = c[3];
            }
        }
    }
    return RWT_OK;
}

/* === Single-Tile Wavelet Encode & Decode (8-bit & HBD) (SPEC §3, §4) === */

static rwt_status_t encode_single_tile_hbd(
    const rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    int32_t *slab32,
    uint8_t **out_data,
    uint32_t *out_size)
{
    size_t npix = (size_t)tw * (size_t)th;
    uint8_t ch = img->channels;
    int32_t *planes[4] = {NULL, NULL, NULL, NULL};
    uint8_t *enc_ll[4] = {NULL, NULL, NULL, NULL};
    uint8_t *enc_chf[4] = {NULL, NULL, NULL, NULL};
    uint8_t *enc_fhf[4] = {NULL, NULL, NULL, NULL};
    size_t sz_ll[4] = {0, 0, 0, 0};
    size_t sz_chf[4] = {0, 0, 0, 0};
    size_t sz_fhf[4] = {0, 0, 0, 0};
    rwt_status_t st = RWT_OK;

    for (uint8_t c = 0; c < ch; c++) planes[c] = slab32 + (size_t)c * npix;
    int32_t *linear = slab32 + (size_t)ch * npix;

    uint32_t stride_samples = img->width * (uint32_t)ch;
    const uint16_t *tile_src = (const uint16_t *)(const void *)img->data + (size_t)ty * stride_samples + (size_t)tx * ch;

    uint64_t palette_keys[RWT_PALETTE_MAX];
    int16_t *deltas = (int16_t *)(void *)linear;
    uint8_t pal_count = try_extract_palette_16(tile_src, tw, th, stride_samples, ch, palette_keys, deltas);
    if (pal_count > 0) {
        return encode_palette_tile_16(
            tw, th, qstep_y, qstep_c, levels, wavelet_type,
            ch, pal_count, palette_keys, deltas, out_data, out_size);
    }

    rwt_rgb16_to_ycocg_r_i32(
        tile_src, tw, th, stride_samples, ch, img->is_float,
        planes[0], planes[1], planes[2], ch == 4 ? planes[3] : NULL);

    bool can_split = (levels >= 2 && tw > 2 && th > 2);
    size_t coarse_end = can_split ? ((size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2)) : npix;
    bool split_hf = false;

    size_t total_payload = RWT_TILE_HEADER_SIZE;
    uint8_t *buf = NULL;
    size_t pos = 0;
    for (uint8_t c = 0; c < ch; c++) {
        bool is_chroma = (c == 1 || c == 2);
        uint16_t qs = is_chroma ? qstep_c : qstep_y;

        st = rwt_wavelet_forward_2d_i32(planes[c], tw, th, levels, wavelet_type);
        if (st != RWT_OK) goto cleanup;
        if (qs > 1) {
            rwt_quantize_plane_i32(planes[c], tw, th, levels, qs, c, wavelet_type, img->bit_depth);
        }

        size_t ll_count = 0;
        rwt_subband_pack_with_med_i32(planes[c], tw, th, levels, linear, &ll_count);

        if (c == 0 && can_split && coarse_end > ll_count && coarse_end < npix) {
            size_t fhf_len = npix - coarse_end;
            size_t thresh = fhf_len / RWT_SPLIT_HF_DENSITY_DIV;
            if (thresh < RWT_SPLIT_HF_MIN_NZ) thresh = RWT_SPLIT_HF_MIN_NZ;
            size_t nz = 0;
            const int32_t *fhf = linear + coarse_end;
            for (size_t i = 0; i < fhf_len; i++) {
                if (fhf[i] != 0 && ++nz >= thresh) {
                    split_hf = true;
                    break;
                }
            }
        }

        st = rwt_entropy_encode_coeffs_i32(linear, ll_count, &enc_ll[c], &sz_ll[c]);
        if (st != RWT_OK) goto cleanup;

        if (split_hf) {
            st = rwt_entropy_encode_coeffs_i32(linear + ll_count, coarse_end - ll_count, &enc_chf[c], &sz_chf[c]);
            if (st != RWT_OK) goto cleanup;
            st = rwt_entropy_encode_coeffs_i32(linear + coarse_end, npix - coarse_end, &enc_fhf[c], &sz_fhf[c]);
            if (st != RWT_OK) goto cleanup;
            total_payload += 12 + sz_ll[c] + sz_chf[c] + sz_fhf[c];
        } else {
            st = rwt_entropy_encode_coeffs_i32(linear + ll_count, npix - ll_count, &enc_chf[c], &sz_chf[c]);
            if (st != RWT_OK) goto cleanup;
            total_payload += 8 + sz_ll[c] + sz_chf[c];
        }
    }

    buf = (uint8_t *)malloc(total_payload);
    if (!buf) { st = RWT_ERR_OOM; goto cleanup; }

    put_u16_le(buf + 0, (uint16_t)tw);
    put_u16_le(buf + 2, (uint16_t)th);
    put_u16_le(buf + 4, qstep_y);
    put_u16_le(buf + 6, qstep_c);
    buf[8] = levels;
    buf[9] = wavelet_type;
    put_u16_le(buf + 10, split_hf ? RWT_TILE_FLAG_SPLIT_HF : 0);

    pos = RWT_TILE_HEADER_SIZE;
    for (uint8_t c = 0; c < ch; c++) {
        put_u32_le(buf + pos, (uint32_t)sz_ll[c]);
        put_u32_le(buf + pos + 4, (uint32_t)sz_chf[c]);
        if (split_hf) {
            put_u32_le(buf + pos + 8, (uint32_t)sz_fhf[c]);
            pos += 12;
        } else {
            pos += 8;
        }
        if (sz_ll[c] > 0) { memcpy(buf + pos, enc_ll[c], sz_ll[c]); pos += sz_ll[c]; }
        if (sz_chf[c] > 0) { memcpy(buf + pos, enc_chf[c], sz_chf[c]); pos += sz_chf[c]; }
        if (split_hf && sz_fhf[c] > 0) { memcpy(buf + pos, enc_fhf[c], sz_fhf[c]); pos += sz_fhf[c]; }
    }

    *out_data = buf;
    *out_size = (uint32_t)total_payload;

cleanup:
    for (uint8_t c = 0; c < ch; c++) {
        free(enc_ll[c]);
        free(enc_chf[c]);
        free(enc_fhf[c]);
    }
    return st;
}

static rwt_status_t encode_single_tile(
    const rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    int16_t *slab,
    uint8_t **out_data,
    uint32_t *out_size)
{
    if (img->bit_depth > 8) {
        return encode_single_tile_hbd(
            img, tx, ty, tw, th, qstep_y, qstep_c, levels, wavelet_type,
            (int32_t *)(void *)slab, out_data, out_size);
    }
    size_t npix = (size_t)tw * (size_t)th;
    uint8_t ch = img->channels;
    int16_t *planes[4] = {NULL, NULL, NULL, NULL};
    uint8_t *enc_ll[4] = {NULL, NULL, NULL, NULL};
    uint8_t *enc_chf[4] = {NULL, NULL, NULL, NULL};
    uint8_t *enc_fhf[4] = {NULL, NULL, NULL, NULL};
    size_t sz_ll[4] = {0, 0, 0, 0};
    size_t sz_chf[4] = {0, 0, 0, 0};
    size_t sz_fhf[4] = {0, 0, 0, 0};
    rwt_status_t st = RWT_OK;

    for (uint8_t c = 0; c < ch; c++) {
        planes[c] = slab + (size_t)c * npix;
    }
    int16_t *linear = slab + (size_t)ch * npix;

    uint32_t stride = img->width * (uint32_t)ch;
    const uint8_t *tile_src = img->data + (size_t)ty * stride + (size_t)tx * ch;

    uint32_t palette_keys[RWT_PALETTE_MAX];
    uint8_t pal_count = try_extract_palette(tile_src, tw, th, stride, ch, palette_keys, linear);
    if (pal_count > 0) {
        return encode_palette_tile(
            tw, th, qstep_y, qstep_c, levels, wavelet_type,
            ch, pal_count, palette_keys, linear, out_data, out_size);
    }

    rwt_rgb_to_ycocg_r(
        tile_src, tw, th, stride, ch,
        planes[0], planes[1], planes[2], ch == 4 ? planes[3] : NULL);

    bool can_split = (levels >= 2 && tw > 2 && th > 2);
    size_t coarse_end = can_split ? ((size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2)) : npix;
    bool split_hf = false;

    size_t total_payload = RWT_TILE_HEADER_SIZE;
    uint8_t *buf = NULL;
    size_t pos = 0;
    for (uint8_t c = 0; c < ch; c++) {
        bool is_chroma = (c == 1 || c == 2);
        uint16_t qs = is_chroma ? qstep_c : qstep_y;

        st = rwt_wavelet_forward_2d(planes[c], tw, th, levels, wavelet_type);
        if (st != RWT_OK) goto cleanup;
        if (qs > 1) {
            rwt_quantize_plane(planes[c], tw, th, levels, qs, c, wavelet_type);
        }

        size_t ll_count = 0;
        rwt_subband_pack_with_med(planes[c], tw, th, levels, linear, &ll_count);

        if (c == 0 && can_split && coarse_end > ll_count && coarse_end < npix) {
            size_t fhf_len = npix - coarse_end;
            size_t thresh = fhf_len / RWT_SPLIT_HF_DENSITY_DIV;
            if (thresh < RWT_SPLIT_HF_MIN_NZ) thresh = RWT_SPLIT_HF_MIN_NZ;
            size_t nz = 0;
            const int16_t *fhf = linear + coarse_end;
            for (size_t i = 0; i < fhf_len; i++) {
                if (fhf[i] != 0) {
                    if (++nz >= thresh) {
                        split_hf = true;
                        break;
                    }
                }
            }
        }

        st = rwt_entropy_encode_coeffs(linear, ll_count, &enc_ll[c], &sz_ll[c]);
        if (st != RWT_OK) goto cleanup;

        if (split_hf) {
            st = rwt_entropy_encode_coeffs(linear + ll_count, coarse_end - ll_count, &enc_chf[c], &sz_chf[c]);
            if (st != RWT_OK) goto cleanup;

            st = rwt_entropy_encode_coeffs(linear + coarse_end, npix - coarse_end, &enc_fhf[c], &sz_fhf[c]);
            if (st != RWT_OK) goto cleanup;

            total_payload += 12 + sz_ll[c] + sz_chf[c] + sz_fhf[c];
        } else {
            st = rwt_entropy_encode_coeffs(linear + ll_count, npix - ll_count, &enc_chf[c], &sz_chf[c]);
            if (st != RWT_OK) goto cleanup;

            total_payload += 8 + sz_ll[c] + sz_chf[c];
        }
    }

    buf = (uint8_t *)malloc(total_payload);
    if (!buf) {
        st = RWT_ERR_OOM;
        goto cleanup;
    }

    put_u16_le(buf + 0, (uint16_t)tw);
    put_u16_le(buf + 2, (uint16_t)th);
    put_u16_le(buf + 4, qstep_y);
    put_u16_le(buf + 6, qstep_c);
    buf[8] = levels;
    buf[9] = wavelet_type;
    put_u16_le(buf + 10, split_hf ? RWT_TILE_FLAG_SPLIT_HF : 0);

    pos = RWT_TILE_HEADER_SIZE;
    for (uint8_t c = 0; c < ch; c++) {
        put_u32_le(buf + pos, (uint32_t)sz_ll[c]);
        put_u32_le(buf + pos + 4, (uint32_t)sz_chf[c]);
        if (split_hf) {
            put_u32_le(buf + pos + 8, (uint32_t)sz_fhf[c]);
            pos += 12;
        } else {
            pos += 8;
        }
        if (sz_ll[c] > 0) {
            memcpy(buf + pos, enc_ll[c], sz_ll[c]);
            pos += sz_ll[c];
        }
        if (sz_chf[c] > 0) {
            memcpy(buf + pos, enc_chf[c], sz_chf[c]);
            pos += sz_chf[c];
        }
        if (split_hf && sz_fhf[c] > 0) {
            memcpy(buf + pos, enc_fhf[c], sz_fhf[c]);
            pos += sz_fhf[c];
        }
    }

    *out_data = buf;
    *out_size = (uint32_t)total_payload;

cleanup:
    for (uint8_t c = 0; c < ch; c++) {
        free(enc_ll[c]);
        free(enc_chf[c]);
        free(enc_fhf[c]);
    }
    return st;
}

static size_t compute_ll_count(uint32_t width, uint32_t height, uint8_t levels) {
    uint32_t w = width, h = height;
    if (width > 1 && height > 1) {
        for (uint8_t lv = 0; lv < levels && lv < 8; lv++) {
            if (w <= 1 && h <= 1) break;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }
    return (size_t)w * (size_t)h;
}

static rwt_status_t decode_single_tile_hbd(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t expected_w,
    uint32_t expected_h,
    int32_t *slab32)
{
    if (tile_size_bytes < RWT_TILE_HEADER_SIZE) return RWT_ERR_CORRUPT;

    uint32_t tw = get_u16_le(tile_buf + 0);
    uint32_t th = get_u16_le(tile_buf + 2);
    uint16_t qstep_y = get_u16_le(tile_buf + 4);
    uint16_t qstep_c = get_u16_le(tile_buf + 6);
    uint8_t levels = tile_buf[8];
    uint8_t wavelet_type = tile_buf[9];
    uint16_t tile_flags = get_u16_le(tile_buf + 10);

    if (tw != expected_w || th != expected_h || tw == 0 || th == 0) return RWT_ERR_CORRUPT;

    if (tile_flags & RWT_TILE_FLAG_PALETTE) {
        return decode_palette_tile_16(tile_buf, tile_size_bytes, img, tx, ty, tw, th, (int16_t *)(void *)slab32);
    }

    size_t npix = (size_t)tw * (size_t)th;
    size_t ll_count = compute_ll_count(tw, th, levels);
    uint8_t ch = img->channels;

    int32_t *planes[4] = {NULL, NULL, NULL, NULL};
    for (uint8_t c = 0; c < ch; c++) planes[c] = slab32 + (size_t)c * npix;
    int32_t *linear = slab32 + (size_t)ch * npix;

    size_t pos = RWT_TILE_HEADER_SIZE;
    rwt_status_t st = RWT_OK;

    bool split_hf = (tile_flags & RWT_TILE_FLAG_SPLIT_HF) != 0;
    size_t coarse_end = (size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2);
    if (split_hf && (coarse_end <= ll_count || coarse_end >= npix)) return RWT_ERR_CORRUPT;

    for (uint8_t c = 0; c < ch; c++) {
        if (split_hf) {
            if (pos + 12 > tile_size_bytes) return RWT_ERR_CORRUPT;
            uint32_t sz_ll = get_u32_le(tile_buf + pos);
            uint32_t sz_chf = get_u32_le(tile_buf + pos + 4);
            uint32_t sz_fhf = get_u32_le(tile_buf + pos + 8);
            pos += 12;

            if (sz_ll > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_ll, linear, ll_count);
            if (st != RWT_OK) return st;
            pos += sz_ll;

            if (sz_chf > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_chf, linear + ll_count, coarse_end - ll_count);
            if (st != RWT_OK) return st;
            pos += sz_chf;

            if (sz_fhf > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_fhf, linear + coarse_end, npix - coarse_end);
            if (st != RWT_OK) return st;
            pos += sz_fhf;
        } else {
            if (pos + 8 > tile_size_bytes) return RWT_ERR_CORRUPT;
            uint32_t sz_ll = get_u32_le(tile_buf + pos);
            uint32_t sz_hf = get_u32_le(tile_buf + pos + 4);
            pos += 8;

            if (sz_ll > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_ll, linear, ll_count);
            if (st != RWT_OK) return st;
            pos += sz_ll;

            if (sz_hf > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_hf, linear + ll_count, npix - ll_count);
            if (st != RWT_OK) return st;
            pos += sz_hf;
        }

        rwt_subband_unpack_with_med_i32(linear, tw, th, levels, planes[c]);
        uint16_t qs = (c == 1 || c == 2) ? qstep_c : qstep_y;
        if (qs > 1) {
            rwt_dequantize_plane_i32(planes[c], tw, th, levels, qs, c, wavelet_type, img->bit_depth);
        }
        st = rwt_wavelet_inverse_2d_i32(planes[c], tw, th, levels, wavelet_type);
        if (st != RWT_OK) return st;
    }

    uint32_t stride_samples = img->width * (uint32_t)ch;
    uint16_t *tile_dst = (uint16_t *)(void *)img->data + (size_t)ty * stride_samples + (size_t)tx * ch;
    uint8_t is_lossless = (qstep_y <= 1 && qstep_c <= 1) ? 1 : 0;
    rwt_ycocg_r_to_rgb16_i32(
        planes[0], planes[1], planes[2], ch == 4 ? planes[3] : NULL,
        tw, th, stride_samples, ch, img->bit_depth, img->is_float, is_lossless, tile_dst);
    return RWT_OK;
}

static rwt_status_t decode_single_tile(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t expected_w,
    uint32_t expected_h,
    int16_t *slab)
{
    if (img->bit_depth > 8) {
        return decode_single_tile_hbd(
            tile_buf, tile_size_bytes, img, tx, ty, expected_w, expected_h,
            (int32_t *)(void *)slab);
    }
    if (tile_size_bytes < RWT_TILE_HEADER_SIZE) return RWT_ERR_CORRUPT;

    uint32_t tw = get_u16_le(tile_buf + 0);
    uint32_t th = get_u16_le(tile_buf + 2);
    uint16_t qstep_y = get_u16_le(tile_buf + 4);
    uint16_t qstep_c = get_u16_le(tile_buf + 6);
    uint8_t levels = tile_buf[8];
    uint8_t wavelet_type = tile_buf[9];
    uint16_t tile_flags = get_u16_le(tile_buf + 10);

    if (tw != expected_w || th != expected_h || tw == 0 || th == 0) {
        return RWT_ERR_CORRUPT;
    }

    if (tile_flags & RWT_TILE_FLAG_PALETTE) {
        return decode_palette_tile(tile_buf, tile_size_bytes, img, tx, ty, tw, th, slab);
    }

    size_t npix = (size_t)tw * (size_t)th;
    size_t ll_count = compute_ll_count(tw, th, levels);
    uint8_t ch = img->channels;

    int16_t *planes[4] = {NULL, NULL, NULL, NULL};
    for (uint8_t c = 0; c < ch; c++) {
        planes[c] = slab + (size_t)c * npix;
    }
    int16_t *linear = slab + (size_t)ch * npix;

    size_t pos = RWT_TILE_HEADER_SIZE;
    rwt_status_t st = RWT_OK;

    bool split_hf = (tile_flags & RWT_TILE_FLAG_SPLIT_HF) != 0;
    size_t coarse_end = (size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2);
    if (split_hf && (coarse_end <= ll_count || coarse_end >= npix)) {
        return RWT_ERR_CORRUPT;
    }

    uint32_t stride = img->width * (uint32_t)ch;
    uint8_t *tile_dst = img->data + (size_t)ty * stride + (size_t)tx * ch;

    for (uint8_t c = 0; c < ch; c++) {
        if (split_hf) {
            if (pos + 12 > tile_size_bytes) {
                st = RWT_ERR_CORRUPT;
                goto cleanup;
            }
            uint32_t sz_ll = get_u32_le(tile_buf + pos);
            uint32_t sz_chf = get_u32_le(tile_buf + pos + 4);
            uint32_t sz_fhf = get_u32_le(tile_buf + pos + 8);
            pos += 12;

            if (sz_ll > tile_size_bytes - pos) { st = RWT_ERR_CORRUPT; goto cleanup; }
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_ll, linear, ll_count);
            if (st != RWT_OK) goto cleanup;
            pos += sz_ll;

            if (sz_chf > tile_size_bytes - pos) { st = RWT_ERR_CORRUPT; goto cleanup; }
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_chf, linear + ll_count, coarse_end - ll_count);
            if (st != RWT_OK) goto cleanup;
            pos += sz_chf;

            if (sz_fhf > tile_size_bytes - pos) { st = RWT_ERR_CORRUPT; goto cleanup; }
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_fhf, linear + coarse_end, npix - coarse_end);
            if (st != RWT_OK) goto cleanup;
            pos += sz_fhf;
        } else {
            if (pos + 8 > tile_size_bytes) {
                st = RWT_ERR_CORRUPT;
                goto cleanup;
            }
            uint32_t sz_ll = get_u32_le(tile_buf + pos);
            uint32_t sz_hf = get_u32_le(tile_buf + pos + 4);
            pos += 8;
            if (sz_ll > tile_size_bytes - pos) { st = RWT_ERR_CORRUPT; goto cleanup; }
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_ll, linear, ll_count);
            if (st != RWT_OK) goto cleanup;
            pos += sz_ll;

            if (sz_hf > tile_size_bytes - pos) { st = RWT_ERR_CORRUPT; goto cleanup; }
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_hf, linear + ll_count, npix - ll_count);
            if (st != RWT_OK) goto cleanup;
            pos += sz_hf;
        }

        rwt_subband_unpack_with_med(linear, tw, th, levels, planes[c]);

        bool is_chroma = (c == 1 || c == 2);
        uint16_t qs = is_chroma ? qstep_c : qstep_y;
        if (qs > 1) {
            rwt_dequantize_plane(planes[c], tw, th, levels, qs, c, wavelet_type);
        }
        st = rwt_wavelet_inverse_2d(planes[c], tw, th, levels, wavelet_type);
        if (st != RWT_OK) goto cleanup;
    }

    rwt_ycocg_r_to_rgb(
        planes[0], planes[1], planes[2], ch == 4 ? planes[3] : NULL,
        tw, th, stride, ch, tile_dst);

cleanup:
    return st;
}

/* === Parallel Full-Image Encode & Decode (SPEC §4) === */

typedef struct {
    const rwt_image_t *img;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t tile_size;
    uint32_t total_tiles;
    uint16_t qstep_y;
    uint16_t qstep_c;
    uint8_t levels;
    uint8_t wavelet_type;
    uint8_t **tile_bufs;
    uint32_t *tile_sizes;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} encode_ctx_t;

static RWT_THREAD_RET encode_worker(void *arg) {
    encode_ctx_t *ctx = (encode_ctx_t *)arg;
    size_t elem_scale = (ctx->img->bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->tile_size * (size_t)ctx->tile_size * ((size_t)ctx->img->channels + 1) * elem_scale;
    int16_t *heap_slab = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? tls_tile_slab_u.i16
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    if (!slab) {
        rwt_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_THREAD_RET_VAL;
    }
    for (;;) {
        if (rwt_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t idx = rwt_atomic_fetch_add_u32(&ctx->next_idx);
        if (idx >= ctx->total_tiles) break;

        uint32_t gy = idx / ctx->tiles_x;
        uint32_t gx = idx % ctx->tiles_x;
        uint32_t tx = gx * ctx->tile_size;
        uint32_t ty = gy * ctx->tile_size;
        uint32_t tw = ctx->img->width - tx;
        uint32_t th = ctx->img->height - ty;
        if (tw > ctx->tile_size) tw = ctx->tile_size;
        if (th > ctx->tile_size) th = ctx->tile_size;

        rwt_status_t st = encode_single_tile(
            ctx->img, tx, ty, tw, th,
            ctx->qstep_y, ctx->qstep_c, ctx->levels, ctx->wavelet_type,
            slab, &ctx->tile_bufs[idx], &ctx->tile_sizes[idx]);

        if (st != RWT_OK) {
            rwt_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }
    free(heap_slab);
    return RWT_THREAD_RET_VAL;
}

#if RWT_HAS_WIN32_TP
static VOID CALLBACK encode_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    encode_worker(context);
}
#endif

typedef struct {
    const rwt_raw_chunks_t *chunks;
    rwt_image_t *img;
    uint32_t tiles_x;
    uint32_t tile_size;
    uint32_t total_tiles;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} decode_ctx_t;

static RWT_THREAD_RET decode_worker(void *arg) {
    decode_ctx_t *ctx = (decode_ctx_t *)arg;
    size_t elem_scale = (ctx->img->bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->tile_size * (size_t)ctx->tile_size * ((size_t)ctx->img->channels + 1) * elem_scale;
    int16_t *heap_slab = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? tls_tile_slab_u.i16
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    if (!slab) {
        rwt_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_THREAD_RET_VAL;
    }
    for (;;) {
        if (rwt_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t idx = rwt_atomic_fetch_add_u32(&ctx->next_idx);
        if (idx >= ctx->total_tiles) break;

        uint32_t gy = idx / ctx->tiles_x;
        uint32_t gx = idx % ctx->tiles_x;
        uint32_t tx = gx * ctx->tile_size;
        uint32_t ty = gy * ctx->tile_size;
        uint32_t tw = ctx->img->width - tx;
        uint32_t th = ctx->img->height - ty;
        if (tw > ctx->tile_size) tw = ctx->tile_size;
        if (th > ctx->tile_size) th = ctx->tile_size;

        const uint8_t *ptr = NULL;
        uint32_t sz = 0;
        rwt_status_t st = raw_get_chunk(ctx->chunks, idx, ctx->chunks->verify_crc, &ptr, &sz);
        if (st == RWT_OK) {
            st = decode_single_tile(ptr, sz, ctx->img, tx, ty, tw, th, slab);
        }

        if (st != RWT_OK) {
            rwt_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }
    free(heap_slab);
    return RWT_THREAD_RET_VAL;
}

#if RWT_HAS_WIN32_TP
static VOID CALLBACK decode_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    decode_worker(context);
}
#endif

rwt_status_t rwt_encode_with_aux(
    const rwt_image_t *img,
    const rwt_encode_opts_t *opts_in,
    const rwt_aux_chunk_t *aux_chunks,
    uint32_t aux_count,
    uint8_t **out_buf,
    size_t *out_size)
{
    if (!img || !img->data || !out_buf || !out_size) return RWT_ERR_INVALID_ARG;
    if (aux_count > 0 && !aux_chunks) return RWT_ERR_INVALID_ARG;
    if (img->width == 0 || img->height == 0) return RWT_ERR_INVALID_ARG;
    if (!rwt_format_supported(img->channels, img->bit_depth, img->is_float)) return RWT_ERR_UNSUPPORTED;

    rwt_encode_opts_t opts = opts_in ? *opts_in : rwt_default_encode_opts();
    if (opts.tile_size < 64) opts.tile_size = 64;
    if (opts.tile_size > 512) opts.tile_size = 512;
    if (opts.wavelet_levels < 1) opts.wavelet_levels = 1;
    if (opts.wavelet_levels > 5) opts.wavelet_levels = 5;
    if (opts.quality >= 100) {
        opts.quality = 100;
        opts.wavelet_type = RWT_WAVELET_53;
    }

    uint16_t qstep_y = 1, qstep_c = 1;
    quality_to_qsteps_bd(opts.quality, img->bit_depth, &qstep_y, &qstep_c);

    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    if (!rwt_calc_tiles_and_bytes(img->width, img->height, opts.tile_size,
                                  img->channels, img->bit_depth,
                                  &tiles_x, &tiles_y, &total_tiles, NULL) ||
        aux_count > UINT32_MAX - total_tiles) {
        return RWT_ERR_INVALID_ARG;
    }

    uint8_t **tile_bufs = (uint8_t **)calloc(total_tiles, sizeof(uint8_t *));
    uint32_t *tile_sizes = (uint32_t *)calloc(total_tiles, sizeof(uint32_t));
    if (!tile_bufs || !tile_sizes) {
        free(tile_bufs);
        free(tile_sizes);
        return RWT_ERR_OOM;
    }

    encode_ctx_t ctx;
    ctx.img = img;
    ctx.tiles_x = tiles_x;
    ctx.tiles_y = tiles_y;
    ctx.tile_size = opts.tile_size;
    ctx.total_tiles = total_tiles;
    ctx.qstep_y = qstep_y;
    ctx.qstep_c = qstep_c;
    ctx.levels = opts.wavelet_levels;
    ctx.wavelet_type = opts.wavelet_type;
    ctx.tile_bufs = tile_bufs;
    ctx.tile_sizes = tile_sizes;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    uint32_t nthreads = select_threads(opts.threads, total_tiles);

    if (nthreads <= 1) {
        encode_worker(&ctx);
    }
#if RWT_HAS_GCD
    else if (opts.threads == 0) {
        encode_ctx_t *pctx = &ctx;
        size_t elem_scale = (img->bit_depth > 8) ? 2u : 1u;
        size_t need_elems = (size_t)opts.tile_size * (size_t)opts.tile_size * ((size_t)img->channels + 1) * elem_scale;
        dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx_s) {
            uint32_t idx = (uint32_t)idx_s;
            if (rwt_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? tls_tile_slab_u.i16
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            if (!slab) {
                rwt_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            uint32_t gy = idx / pctx->tiles_x;
            uint32_t gx = idx % pctx->tiles_x;
            uint32_t tx = gx * pctx->tile_size;
            uint32_t ty = gy * pctx->tile_size;
            uint32_t tw = pctx->img->width - tx;
            uint32_t th = pctx->img->height - ty;
            if (tw > pctx->tile_size) tw = pctx->tile_size;
            if (th > pctx->tile_size) th = pctx->tile_size;
            rwt_status_t st = encode_single_tile(
                pctx->img, tx, ty, tw, th,
                pctx->qstep_y, pctx->qstep_c, pctx->levels, pctx->wavelet_type,
                slab, &pctx->tile_bufs[idx], &pctx->tile_sizes[idx]);
            free(heap_slab);
            if (st != RWT_OK) {
                rwt_atomic_set_first_err(&pctx->err, st);
            }
        });
    }
#elif RWT_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(encode_tp_work, &ctx, NULL);
        if (!work) {
            encode_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            encode_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_thread_t *threads = (rwt_thread_t *)malloc(spawn * sizeof(rwt_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (rwt_thread_create(&threads[created], encode_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            encode_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) {
                rwt_thread_join(threads[i]);
            }
            free(threads);
        }
    }
    rwt_status_t st = ctx.err;
    if (st == RWT_OK) {
        uint32_t total_chunks = total_tiles + aux_count;
        uint32_t total_edges = total_tiles + aux_count;
        rwt_chunk_input_t *chunks = (rwt_chunk_input_t *)malloc(total_chunks * sizeof(rwt_chunk_input_t));
        rwt_dag_edge_t *edges = (rwt_dag_edge_t *)malloc(total_edges * sizeof(rwt_dag_edge_t));
        if (!chunks || !edges) {
            st = RWT_ERR_OOM;
        } else {
            for (uint32_t i = 0; i < total_tiles; i++) {
                chunks[i].chunk_id = i + 1;
                chunks[i].chunk_type = RWT_CHUNK_TILE;
                chunks[i].flags = 0;
                chunks[i].data = tile_bufs[i];
                chunks[i].size = tile_sizes[i];

                edges[i].src_chunk_id = RWT_CHUNK_ROOT;
                edges[i].dst_chunk_id = i + 1;
                edges[i].edge_type = RWT_EDGE_TILE_GRID;
                edges[i].param = (uint16_t)i;
            }
            for (uint32_t a = 0; a < aux_count; a++) {
                uint32_t ci = total_tiles + a;
                chunks[ci].chunk_id = ci + 1;
                chunks[ci].chunk_type = aux_chunks[a].chunk_type;
                chunks[ci].flags = 0;
                chunks[ci].data = aux_chunks[a].data;
                chunks[ci].size = aux_chunks[a].size;

                edges[ci].src_chunk_id = RWT_CHUNK_ROOT;
                edges[ci].dst_chunk_id = ci + 1;
                edges[ci].edge_type = aux_chunks[a].edge_type;
                edges[ci].param = aux_chunks[a].param;
            }

            rwt_info_t info;
            memset(&info, 0, sizeof(info));
            info.width = img->width;
            info.height = img->height;
            info.tile_size = opts.tile_size;
            info.channels = img->channels;
            info.bit_depth = img->bit_depth;
            info.wavelet_type = opts.wavelet_type;
            info.wavelet_levels = opts.wavelet_levels;
            info.quality = opts.quality;
            info.flags = (uint16_t)(((opts.quality >= 100) ? RWT_FLAG_LOSSLESS : 0) |
                                    (img->is_float ? RWT_FLAG_FLOAT : 0));
            info.chunk_count = total_chunks;
            info.edge_count = total_edges;

            st = rwt_container_pack(&info, chunks, total_chunks, edges, total_edges, out_buf, out_size);
        }
        free(chunks);
        free(edges);
    }

    for (uint32_t i = 0; i < total_tiles; i++) free(tile_bufs[i]);
    free(tile_bufs);
    free(tile_sizes);
    return st;
}

rwt_status_t rwt_encode(
    const rwt_image_t *img,
    const rwt_encode_opts_t *opts,
    uint8_t **out_buf,
    size_t *out_size)
{
    return rwt_encode_with_aux(img, opts, NULL, 0, out_buf, out_size);
}

/* === Container Probing & Auxiliary Chunk Lookup (SPEC §2, §4) === */

static rwt_status_t parse_header_only(
    const uint8_t *buf,
    size_t size,
    rwt_info_t *out_info,
    uint64_t *out_chunk_off,
    uint64_t *out_edge_off)
{
    if (size < RWT_HEADER_SIZE) return RWT_ERR_CORRUPT;
    if (buf[0] != RWT_MAGIC_0 || buf[1] != RWT_MAGIC_1 ||
        buf[2] != RWT_MAGIC_2 || buf[3] != RWT_MAGIC_3) {
        return RWT_ERR_BAD_MAGIC;
    }
    if (get_u16_le(buf + 4) != RWT_VERSION) return RWT_ERR_UNSUPPORTED;
    if (rwt_crc32(buf, 56) != get_u32_le(buf + 56)) return RWT_ERR_CRC_MISMATCH;

    rwt_info_t info;
    memset(&info, 0, sizeof(info));
    info.flags = get_u16_le(buf + 6);
    info.width = get_u32_le(buf + 8);
    info.height = get_u32_le(buf + 12);
    info.tile_size = get_u16_le(buf + 16);
    info.channels = buf[18];
    info.bit_depth = buf[19];
    info.wavelet_type = buf[20];
    info.wavelet_levels = buf[21];
    info.quality = buf[22];
    info.chunk_count = get_u32_le(buf + 24);
    info.edge_count = get_u32_le(buf + 28);

    uint64_t chunk_off = get_u64_le(buf + 32);
    uint64_t edge_off = get_u64_le(buf + 40);
    uint64_t chunk_bytes = (uint64_t)info.chunk_count * RWT_CHUNK_ENTRY_SIZE;
    uint64_t edge_bytes = (uint64_t)info.edge_count * RWT_EDGE_ENTRY_SIZE;
    if (chunk_off > size || chunk_bytes > size - chunk_off) return RWT_ERR_CORRUPT;
    if (edge_off > size || edge_bytes > size - edge_off) return RWT_ERR_CORRUPT;

    *out_info = info;
    if (out_chunk_off) *out_chunk_off = chunk_off;
    if (out_edge_off) *out_edge_off = edge_off;
    return RWT_OK;
}

rwt_status_t rwt_find_aux_chunk(
    const uint8_t *buf,
    size_t size,
    uint16_t edge_type,
    uint16_t param,
    const uint8_t **out_ptr,
    uint32_t *out_size)
{
    if (!buf || !out_ptr || !out_size) return RWT_ERR_INVALID_ARG;
    rwt_info_t info;
    uint64_t chunk_off = 0, edge_off = 0;
    rwt_status_t st = parse_header_only(buf, size, &info, &chunk_off, &edge_off);
    if (st != RWT_OK) return st;

    for (uint32_t e = info.edge_count; e > 0; e--) {
        const uint8_t *ee = buf + edge_off + (size_t)(e - 1) * RWT_EDGE_ENTRY_SIZE;
        if (get_u16_le(ee + 8) == edge_type && get_u16_le(ee + 10) == param) {
            uint32_t dst_id = get_u32_le(ee + 4);
            const uint8_t *found_ce = NULL;
            if (dst_id >= 1 && dst_id <= info.chunk_count) {
                const uint8_t *ce = buf + chunk_off + (size_t)(dst_id - 1) * RWT_CHUNK_ENTRY_SIZE;
                if (get_u32_le(ce + 0) == dst_id) found_ce = ce;
            }
            if (!found_ce) {
                for (uint32_t c = 0; c < info.chunk_count; c++) {
                    const uint8_t *ce = buf + chunk_off + (size_t)c * RWT_CHUNK_ENTRY_SIZE;
                    if (get_u32_le(ce + 0) == dst_id) {
                        found_ce = ce;
                        break;
                    }
                }
            }
            if (!found_ce) return RWT_ERR_UNSUPPORTED;
            uint64_t poff = get_u64_le(found_ce + 8);
            uint32_t psz = get_u32_le(found_ce + 16);
            uint32_t pcrc = get_u32_le(found_ce + 20);
            if (poff > size || psz > size - poff) return RWT_ERR_CORRUPT;
            if (rwt_crc32(buf + poff, psz) != pcrc) return RWT_ERR_CRC_MISMATCH;
            *out_ptr = buf + poff;
            *out_size = psz;
            return RWT_OK;
        }
    }
    return RWT_ERR_UNSUPPORTED;
}

rwt_status_t rwt_probe(
    const uint8_t *buf,
    size_t size,
    rwt_info_t *out_info)
{
    if (!buf || !out_info) return RWT_ERR_INVALID_ARG;
    return parse_header_only(buf, size, out_info, NULL, NULL);
}

rwt_status_t rwt_decode(
    const uint8_t *buf,
    size_t size,
    const rwt_decode_opts_t *opts_in,
    rwt_image_t *out_img)
{
    if (!buf || !out_img) return RWT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    rwt_info_t info_val;
    uint64_t chunk_off = 0;
    rwt_status_t st = parse_header_only(buf, size, &info_val, &chunk_off, NULL);
    if (st != RWT_OK) return st;

    const rwt_info_t *info = &info_val;
    if (info->width == 0 || info->height == 0 || info->tile_size == 0) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t is_float = (info->flags & RWT_FLAG_FLOAT) ? 1 : 0;
    if (!rwt_format_supported(info->channels, info->bit_depth, is_float)) {
        return RWT_ERR_UNSUPPORTED;
    }

    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    size_t img_bytes = 0;
    if (!rwt_calc_tiles_and_bytes(info->width, info->height, info->tile_size,
                                  info->channels, info->bit_depth,
                                  &tiles_x, &tiles_y, &total_tiles, &img_bytes) ||
        info->chunk_count < total_tiles) {
        return RWT_ERR_CORRUPT;
    }

    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) {
        return RWT_ERR_OOM;
    }

    out_img->width = info->width;
    out_img->height = info->height;
    out_img->channels = info->channels;
    out_img->bit_depth = info->bit_depth;
    out_img->data = pixels;
    out_img->is_float = is_float;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    rwt_raw_chunks_t raw = {buf, size, chunk_off, info->chunk_count, opts.verify_crc};
    uint32_t nthreads = select_threads(opts.threads, total_tiles);

    decode_ctx_t ctx;
    ctx.chunks = &raw;
    ctx.img = out_img;
    ctx.tiles_x = tiles_x;
    ctx.tile_size = info->tile_size;
    ctx.total_tiles = total_tiles;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        decode_worker(&ctx);
    }
#if RWT_HAS_GCD
    else if (opts.threads == 0) {
        decode_ctx_t *pctx = &ctx;
        size_t elem_scale = (info->bit_depth > 8) ? 2u : 1u;
        size_t need_elems = (size_t)info->tile_size * (size_t)info->tile_size * ((size_t)info->channels + 1) * elem_scale;
        dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx_s) {
            uint32_t idx = (uint32_t)idx_s;
            if (rwt_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? tls_tile_slab_u.i16
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            if (!slab) {
                rwt_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            uint32_t gy = idx / pctx->tiles_x;
            uint32_t gx = idx % pctx->tiles_x;
            uint32_t tx = gx * pctx->tile_size;
            uint32_t ty = gy * pctx->tile_size;
            uint32_t tw = pctx->img->width - tx;
            uint32_t th = pctx->img->height - ty;
            if (tw > pctx->tile_size) tw = pctx->tile_size;
            if (th > pctx->tile_size) th = pctx->tile_size;
            const uint8_t *ptr = NULL;
            uint32_t sz = 0;
            rwt_status_t tile_st = raw_get_chunk(pctx->chunks, idx, pctx->chunks->verify_crc, &ptr, &sz);
            if (tile_st == RWT_OK) {
                tile_st = decode_single_tile(ptr, sz, pctx->img, tx, ty, tw, th, slab);
            }
            free(heap_slab);
            if (tile_st != RWT_OK) {
                rwt_atomic_set_first_err(&pctx->err, tile_st);
            }
        });
    }
#elif RWT_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(decode_tp_work, &ctx, NULL);
        if (!work) {
            decode_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            decode_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_thread_t *threads = (rwt_thread_t *)malloc(spawn * sizeof(rwt_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (rwt_thread_create(&threads[created], decode_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            decode_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) {
                rwt_thread_join(threads[i]);
            }
            free(threads);
        }
    }
    uint8_t decoded_quality = info->quality;
    uint16_t decoded_tile_size = info->tile_size;
    uint16_t decoded_flags = info->flags;
    bool should_deblock = opts.deblock && info->bit_depth == 8 && info->channels >= 3 &&
                          !(decoded_flags & (RWT_FLAG_LOSSLESS | RWT_FLAG_FLOAT)) &&
                          any_wavelet_tile_raw(&raw, total_tiles);

    if (ctx.err != RWT_OK) {
        rwt_image_free(out_img);
        return ctx.err;
    }
    if (should_deblock) {
        deblock_tile_boundaries(out_img, 0, 0, decoded_tile_size, decoded_quality);
    }
    return RWT_OK;
}

/* === ROI Partial Decode (SPEC §4) === */

typedef struct {
    const rwt_raw_chunks_t *chunks;
    rwt_image_t *out_img;
    rwt_rect_t roi;
    uint32_t full_width;
    uint32_t full_height;
    uint32_t tiles_x;
    uint32_t tile_size;
    uint32_t gx0, gy0;
    uint32_t roi_tiles_x;
    uint32_t roi_total_tiles;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} decode_roi_ctx_t;

static rwt_status_t decode_roi_one_tile(
    const decode_roi_ctx_t *ctx,
    uint32_t local_idx,
    int16_t *slab,
    uint8_t *tile_pixels)
{
    uint32_t gy = ctx->gy0 + (local_idx / ctx->roi_tiles_x);
    uint32_t gx = ctx->gx0 + (local_idx % ctx->roi_tiles_x);
    uint32_t global_idx = gy * ctx->tiles_x + gx;

    uint32_t tx = gx * ctx->tile_size;
    uint32_t ty = gy * ctx->tile_size;
    uint32_t tw = ctx->full_width - tx;
    uint32_t th = ctx->full_height - ty;
    if (tw > ctx->tile_size) tw = ctx->tile_size;
    if (th > ctx->tile_size) th = ctx->tile_size;

    uint32_t rx0 = ctx->roi.x;
    uint32_t ry0 = ctx->roi.y;
    uint32_t rx1 = rx0 + ctx->roi.width;
    uint32_t ry1 = ry0 + ctx->roi.height;

    const uint8_t *ptr = NULL;
    uint32_t sz = 0;
    rwt_status_t st = raw_get_chunk(ctx->chunks, global_idx, ctx->chunks->verify_crc, &ptr, &sz);
    if (st != RWT_OK) return st;

    if (tx >= rx0 && ty >= ry0 && tx + tw <= rx1 && ty + th <= ry1) {
        return decode_single_tile(ptr, sz, ctx->out_img, tx - rx0, ty - ry0, tw, th, slab);
    }

    uint8_t ch = ctx->out_img->channels;
    size_t sample_bytes = (ctx->out_img->bit_depth > 8) ? 2u : 1u;
    rwt_image_t tile_img;
    tile_img.width = tw;
    tile_img.height = th;
    tile_img.channels = ch;
    tile_img.bit_depth = ctx->out_img->bit_depth;
    tile_img.data = tile_pixels;
    tile_img.is_float = ctx->out_img->is_float;
    st = decode_single_tile(ptr, sz, &tile_img, 0, 0, tw, th, slab);
    if (st != RWT_OK) return st;

    uint32_t ix0 = (tx > rx0) ? tx : rx0;
    uint32_t iy0 = (ty > ry0) ? ty : ry0;
    uint32_t ix1 = (tx + tw < rx1) ? (tx + tw) : rx1;
    uint32_t iy1 = (ty + th < ry1) ? (ty + th) : ry1;
    if (ix0 < ix1 && iy0 < iy1) {
        size_t px_bytes = (size_t)ch * sample_bytes;
        size_t copy_bytes = (size_t)(ix1 - ix0) * px_bytes;
        size_t src_stride = (size_t)tw * px_bytes;
        size_t dst_stride = (size_t)ctx->roi.width * px_bytes;
        for (uint32_t y = iy0; y < iy1; y++) {
            const uint8_t *src_row = tile_pixels + (size_t)(y - ty) * src_stride + (size_t)(ix0 - tx) * px_bytes;
            uint8_t *dst_row = ctx->out_img->data + (size_t)(y - ry0) * dst_stride + (size_t)(ix0 - rx0) * px_bytes;
            memcpy(dst_row, src_row, copy_bytes);
        }
    }
    return RWT_OK;
}

static RWT_THREAD_RET decode_roi_worker(void *arg) {
    decode_roi_ctx_t *ctx = (decode_roi_ctx_t *)arg;
    uint8_t ch = ctx->out_img->channels;
    size_t sample_bytes = (ctx->out_img->bit_depth > 8) ? 2u : 1u;
    size_t max_npix = (size_t)ctx->tile_size * (size_t)ctx->tile_size;
    size_t need_elems = max_npix * ((size_t)ch + 1) * sample_bytes;
    size_t need_px = max_npix * (size_t)ch * sample_bytes;
    int16_t *heap_slab = NULL;
    uint8_t *heap_px = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? tls_tile_slab_u.i16
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
        ? tls_roi_pixels_u.u8
        : (heap_px = (uint8_t *)malloc(need_px));
    if (!slab || !tile_pixels) {
        free(heap_slab);
        free(heap_px);
        rwt_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_THREAD_RET_VAL;
    }

    for (;;) {
        if (rwt_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t local_idx = rwt_atomic_fetch_add_u32(&ctx->next_idx);
        if (local_idx >= ctx->roi_total_tiles) break;

        rwt_status_t st = decode_roi_one_tile(ctx, local_idx, slab, tile_pixels);
        if (st != RWT_OK) {
            rwt_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }

    free(heap_slab);
    free(heap_px);
    return RWT_THREAD_RET_VAL;
}

#if RWT_HAS_WIN32_TP
static VOID CALLBACK decode_roi_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID ctx, PTP_WORK work) {
    (void)inst;
    (void)work;
    decode_roi_worker(ctx);
}
#endif

rwt_status_t rwt_decode_region(
    const uint8_t *buf,
    size_t size,
    rwt_rect_t roi,
    const rwt_decode_opts_t *opts_in,
    rwt_image_t *out_img)
{
    if (!buf || !out_img) return RWT_ERR_INVALID_ARG;
    if (roi.width == 0 || roi.height == 0) return RWT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    rwt_info_t info_val;
    uint64_t chunk_off = 0;
    rwt_status_t st = parse_header_only(buf, size, &info_val, &chunk_off, NULL);
    if (st != RWT_OK) return st;

    const rwt_info_t *info = &info_val;
    if (info->width == 0 || info->height == 0 || info->tile_size == 0) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t is_float = (info->flags & RWT_FLAG_FLOAT) ? 1 : 0;
    if (!rwt_format_supported(info->channels, info->bit_depth, is_float)) {
        return RWT_ERR_UNSUPPORTED;
    }
    if (roi.x >= info->width || roi.y >= info->height ||
        roi.width > info->width - roi.x || roi.height > info->height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    size_t img_bytes = 0;
    if (!rwt_calc_tiles_and_bytes(info->width, info->height, info->tile_size,
                                  info->channels, info->bit_depth,
                                  &tiles_x, &tiles_y, &total_tiles, NULL) ||
        !rwt_calc_tiles_and_bytes(roi.width, roi.height, info->tile_size,
                                  info->channels, info->bit_depth,
                                  NULL, NULL, NULL, &img_bytes) ||
        info->chunk_count < total_tiles) {
        return RWT_ERR_CORRUPT;
    }

    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) {
        return RWT_ERR_OOM;
    }

    out_img->width = roi.width;
    out_img->height = roi.height;
    out_img->channels = info->channels;
    out_img->bit_depth = info->bit_depth;
    out_img->data = pixels;
    out_img->is_float = is_float;

    uint32_t gx0 = roi.x / info->tile_size;
    uint32_t gy0 = roi.y / info->tile_size;
    uint32_t gx1 = (roi.x + roi.width - 1) / info->tile_size;
    uint32_t gy1 = (roi.y + roi.height - 1) / info->tile_size;
    uint32_t roi_tiles_x = gx1 - gx0 + 1;
    uint32_t roi_tiles_y = gy1 - gy0 + 1;
    uint32_t roi_total_tiles = roi_tiles_x * roi_tiles_y;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    rwt_raw_chunks_t raw = {buf, size, chunk_off, info->chunk_count, opts.verify_crc};
    uint32_t nthreads = select_threads(opts.threads, roi_total_tiles);

    decode_roi_ctx_t ctx;
    ctx.chunks = &raw;
    ctx.out_img = out_img;
    ctx.roi = roi;
    ctx.full_width = info->width;
    ctx.full_height = info->height;
    ctx.tiles_x = tiles_x;
    ctx.tile_size = info->tile_size;
    ctx.gx0 = gx0;
    ctx.gy0 = gy0;
    ctx.roi_tiles_x = roi_tiles_x;
    ctx.roi_total_tiles = roi_total_tiles;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        decode_roi_worker(&ctx);
    }
#if RWT_HAS_GCD
    else if (opts.threads == 0) {
        decode_roi_ctx_t *pctx = &ctx;
        uint8_t ch = out_img->channels;
        size_t sample_bytes = (info->bit_depth > 8) ? 2u : 1u;
        size_t max_npix = (size_t)info->tile_size * (size_t)info->tile_size;
        size_t need_elems = max_npix * ((size_t)ch + 1) * sample_bytes;
        size_t need_px = max_npix * (size_t)ch * sample_bytes;
        dispatch_apply(roi_total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t local_s) {
            uint32_t local_idx = (uint32_t)local_s;
            if (rwt_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            uint8_t *heap_px = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? tls_tile_slab_u.i16
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
                ? tls_roi_pixels_u.u8
                : (heap_px = (uint8_t *)malloc(need_px));
            if (!slab || !tile_pixels) {
                free(heap_slab);
                free(heap_px);
                rwt_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            rwt_status_t tile_st = decode_roi_one_tile(pctx, local_idx, slab, tile_pixels);
            if (tile_st != RWT_OK) {
                rwt_atomic_set_first_err(&pctx->err, tile_st);
            }
            free(heap_slab);
            free(heap_px);
        });
    }
#elif RWT_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(decode_roi_tp_work, &ctx, NULL);
        if (!work) {
            decode_roi_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            decode_roi_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_thread_t *threads = (rwt_thread_t *)malloc(spawn * sizeof(rwt_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (rwt_thread_create(&threads[created], decode_roi_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            decode_roi_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) {
                rwt_thread_join(threads[i]);
            }
            free(threads);
        }
    }
    uint8_t decoded_quality = info->quality;
    uint16_t decoded_tile_size = info->tile_size;
    uint16_t decoded_flags = info->flags;
    bool should_deblock = opts.deblock && info->bit_depth == 8 && info->channels >= 3 &&
                          !(decoded_flags & (RWT_FLAG_LOSSLESS | RWT_FLAG_FLOAT)) &&
                          any_wavelet_tile_raw_roi(&raw, tiles_x, gx0, gy0, gx1, gy1);

    if (ctx.err != RWT_OK) {
        rwt_image_free(out_img);
        return ctx.err;
    }
    if (should_deblock) {
        deblock_tile_boundaries(out_img, roi.x, roi.y, decoded_tile_size, decoded_quality);
    }
    return RWT_OK;
}

/* === Multi-Resolution / Scaled Thumbnail Decode (SPEC §4) === */

static inline uint32_t downscale_dim(uint32_t d, uint8_t shift) {
    for (uint8_t s = 0; s < shift; s++) d = (d + 1u) / 2u;
    return d;
}

static inline int32_t clamp_i64_to_i32_codec(int64_t v) {
    if (v < (int64_t)INT32_MIN) return INT32_MIN;
    if (v > (int64_t)INT32_MAX) return INT32_MAX;
    return (int32_t)v;
}

static rwt_status_t decode_single_tile_scaled_hbd(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *out_img,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    uint16_t tile_flags,
    uint8_t shift,
    int32_t *slab32)
{
    uint8_t ch = out_img->channels;
    uint32_t out_tw = downscale_dim(tw, shift);
    uint32_t out_th = downscale_dim(th, shift);

    if (tile_flags & RWT_TILE_FLAG_PALETTE) {
        size_t pos = RWT_TILE_HEADER_SIZE;
        if (pos + 1 > tile_size_bytes) return RWT_ERR_CORRUPT;
        uint8_t pal_count = tile_buf[pos++];
        if (pal_count == 0 || pal_count > RWT_PALETTE_MAX) return RWT_ERR_CORRUPT;
        size_t pal_bytes = (size_t)pal_count * (size_t)ch * 2u;
        if (pos + pal_bytes + 4 > tile_size_bytes) return RWT_ERR_CORRUPT;
        const uint8_t *pal = tile_buf + pos;
        pos += pal_bytes;
        uint32_t sz_idx = get_u32_le(tile_buf + pos);
        pos += 4;
        if (sz_idx > tile_size_bytes - pos) return RWT_ERR_CORRUPT;

        int16_t *deltas = (int16_t *)(void *)slab32;
        size_t full_npix = (size_t)tw * (size_t)th;
        rwt_status_t st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_idx, deltas, full_npix);
        if (st != RWT_OK) return st;

        int32_t prev_row_first = 0;
        for (uint32_t y = 0; y < th; y++) {
            int32_t prev = (y == 0) ? 0 : prev_row_first;
            int16_t *row = deltas + (size_t)y * tw;
            for (uint32_t x = 0; x < tw; x++) {
                int32_t idx = prev + (int32_t)row[x];
                if (idx < 0 || idx >= (int32_t)pal_count) return RWT_ERR_CORRUPT;
                if (x == 0) prev_row_first = idx;
                prev = idx;
                row[x] = (int16_t)idx;
            }
        }

        uint16_t pal16[RWT_PALETTE_MAX * 4];
        for (size_t i = 0; i < (size_t)pal_count * ch; i++) {
            pal16[i] = get_u16_le(pal + i * 2);
        }

        uint32_t stride_samples = out_img->width * (uint32_t)ch;
        uint16_t *tile_dst = (uint16_t *)(void *)out_img->data + (size_t)dst_y * stride_samples + (size_t)dst_x * ch;
        uint32_t step = 1u << shift;
        for (uint32_t y = 0; y < out_th; y++) {
            uint32_t sy = y * step;
            if (sy >= th) sy = th - 1;
            uint16_t *dst_row = tile_dst + (size_t)y * stride_samples;
            const int16_t *src_row = deltas + (size_t)sy * tw;
            for (uint32_t x = 0; x < out_tw; x++) {
                uint32_t sx = x * step;
                if (sx >= tw) sx = tw - 1;
                const uint16_t *c = pal16 + (size_t)src_row[sx] * ch;
                uint16_t *p = dst_row + (size_t)x * ch;
                p[0] = c[0];
                if (ch >= 3) {
                    p[1] = c[1];
                    p[2] = c[2];
                    if (ch == 4) p[3] = c[3];
                }
            }
        }
        return RWT_OK;
    }

    uint32_t ws[8], hs[8];
    uint8_t actual = 0;
    uint32_t w = tw, h = th;
    if (tw > 1 && th > 1) {
        for (uint8_t lv = 0; lv < levels && lv < 8; lv++) {
            if (w <= 1 && h <= 1) break;
            ws[actual] = w;
            hs[actual] = h;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }
    uint32_t ll_w = w, ll_h = h;
    size_t ll_count = (size_t)ll_w * (size_t)ll_h;
    size_t full_npix = (size_t)tw * (size_t)th;
    size_t coarse_end = (size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2);
    bool split_hf = (tile_flags & RWT_TILE_FLAG_SPLIT_HF) != 0;
    if (split_hf && (coarse_end <= ll_count || coarse_end >= full_npix)) {
        return RWT_ERR_CORRUPT;
    }

    uint8_t eff_shift = (shift <= actual) ? shift : actual;
    uint8_t rem_levels = (uint8_t)(actual - eff_shift);
    uint32_t target_w = (eff_shift == 0) ? tw : (eff_shift == actual ? ll_w : ws[eff_shift]);
    uint32_t target_h = (eff_shift == 0) ? th : (eff_shift == actual ? ll_h : hs[eff_shift]);
    size_t target_npix = (size_t)target_w * (size_t)target_h;

    int32_t *planes[4] = {NULL, NULL, NULL, NULL};
    for (uint8_t c = 0; c < ch; c++) {
        planes[c] = slab32 + (size_t)c * target_npix;
    }
    int32_t *linear = slab32 + (size_t)ch * target_npix;
    int32_t ll_thresh = 32 * (1 << (out_img->bit_depth - 8));

    size_t pos = RWT_TILE_HEADER_SIZE;
    for (uint8_t c = 0; c < ch; c++) {
        uint32_t sz_ll = 0, sz_chf = 0, sz_fhf = 0;
        if (split_hf) {
            if (pos + 12 > tile_size_bytes) return RWT_ERR_CORRUPT;
            sz_ll = get_u32_le(tile_buf + pos);
            sz_chf = get_u32_le(tile_buf + pos + 4);
            sz_fhf = get_u32_le(tile_buf + pos + 8);
            pos += 12;
            if ((uint64_t)sz_ll + (uint64_t)sz_chf + (uint64_t)sz_fhf > (uint64_t)(tile_size_bytes - pos)) {
                return RWT_ERR_CORRUPT;
            }
        } else {
            if (pos + 8 > tile_size_bytes) return RWT_ERR_CORRUPT;
            sz_ll = get_u32_le(tile_buf + pos);
            sz_chf = get_u32_le(tile_buf + pos + 4);
            pos += 8;
            if ((uint64_t)sz_ll + (uint64_t)sz_chf > (uint64_t)(tile_size_bytes - pos)) {
                return RWT_ERR_CORRUPT;
            }
        }

        rwt_status_t st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_ll, linear, ll_count);
        if (st != RWT_OK) return st;
        pos += sz_ll;

        uint16_t qs = (c == 1 || c == 2) ? qstep_c : qstep_y;
        if (rem_levels == 0) {
            pos += sz_chf + sz_fhf;
            rwt_subband_unpack_with_med_i32(linear, ll_w, ll_h, 0, planes[c]);
            if ((int32_t)qs >= ll_thresh) {
                for (size_t i = 0; i < ll_count; i++) {
                    planes[c][i] = clamp_i64_to_i32_codec((int64_t)planes[c][i] * 2);
                }
            }
        } else {
            if (split_hf) {
                st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_chf, linear + ll_count, coarse_end - ll_count);
                if (st != RWT_OK) return st;
                pos += sz_chf + sz_fhf;
            } else {
                st = rwt_entropy_decode_coeffs_i32(tile_buf + pos, sz_chf, linear + ll_count, full_npix - ll_count);
                pos += sz_chf;
                if (st != RWT_OK) return st;
            }

            rwt_subband_unpack_with_med_i32(linear, target_w, target_h, rem_levels, planes[c]);

            if (qs > 1) {
                uint32_t qw = target_w, qh = target_h;
                for (uint8_t rlv = 0; rlv < rem_levels; rlv++) {
                    uint8_t orig_lv = (uint8_t)(rlv + eff_shift);
                    uint32_t nw = (qw + 1) / 2, nh = (qh + 1) / 2;
                    double s_lh_hl, s_hh;
                    if (wavelet_type == RWT_WAVELET_97) {
                        if (orig_lv == 1)      { s_lh_hl = 0.506; s_hh = 1.045; }
                        else if (orig_lv == 2) { s_lh_hl = 0.242; s_hh = 0.486; }
                        else                   { s_lh_hl = 0.120; s_hh = 0.242; }
                    } else {
                        if (orig_lv == 1)      { s_lh_hl = 0.652; s_hh = 1.127; }
                        else if (orig_lv == 2) { s_lh_hl = 0.356; s_hh = 0.655; }
                        else                   { s_lh_hl = 0.193; s_hh = 0.356; }
                    }
                    double ch_mult = (c == 1) ? 2.45 : ((c == 2) ? 2.00 : 1.0);
                    int32_t q_lh = (int32_t)((double)qs * s_lh_hl * ch_mult + 0.5);
                    int32_t q_hh = (int32_t)((double)qs * s_hh * ch_mult + 0.5);
                    if (q_lh > 1) {
                        for (uint32_t y = 0; y < nh; y++) {
                            int32_t *r = planes[c] + (size_t)y * target_w;
                            for (uint32_t x = nw; x < qw; x++) {
                                r[x] = clamp_i64_to_i32_codec((int64_t)r[x] * (int64_t)q_lh);
                            }
                        }
                        for (uint32_t y = nh; y < qh; y++) {
                            int32_t *r = planes[c] + (size_t)y * target_w;
                            for (uint32_t x = 0; x < nw; x++) {
                                r[x] = clamp_i64_to_i32_codec((int64_t)r[x] * (int64_t)q_lh);
                            }
                        }
                    }
                    if (q_hh > 1) {
                        for (uint32_t y = nh; y < qh; y++) {
                            int32_t *r = planes[c] + (size_t)y * target_w;
                            for (uint32_t x = nw; x < qw; x++) {
                                r[x] = clamp_i64_to_i32_codec((int64_t)r[x] * (int64_t)q_hh);
                            }
                        }
                    }
                    qw = nw; qh = nh;
                }
                if ((int32_t)qs >= ll_thresh) {
                    for (uint32_t y = 0; y < qh; y++) {
                        int32_t *r = planes[c] + (size_t)y * target_w;
                        for (uint32_t x = 0; x < qw; x++) {
                            r[x] = clamp_i64_to_i32_codec((int64_t)r[x] * 2);
                        }
                    }
                }
            }

            st = rwt_wavelet_inverse_2d_i32(planes[c], target_w, target_h, rem_levels, wavelet_type);
            if (st != RWT_OK) return st;
        }
    }

    if (target_w != out_tw || target_h != out_th) {
        uint8_t extra_shift = (uint8_t)(shift - eff_shift);
        uint32_t step = 1u << extra_shift;
        for (uint8_t c = 0; c < ch; c++) {
            int32_t *p = planes[c];
            for (uint32_t y = 0; y < out_th; y++) {
                uint32_t sy = y * step;
                if (sy >= target_h) sy = target_h - 1;
                for (uint32_t x = 0; x < out_tw; x++) {
                    uint32_t sx = x * step;
                    if (sx >= target_w) sx = target_w - 1;
                    p[(size_t)y * out_tw + x] = p[(size_t)sy * target_w + sx];
                }
            }
        }
    }

    uint32_t stride_samples = out_img->width * (uint32_t)ch;
    uint16_t *tile_dst = (uint16_t *)(void *)out_img->data + (size_t)dst_y * stride_samples + (size_t)dst_x * ch;
    uint8_t is_lossless = (qstep_y <= 1 && qstep_c <= 1) ? 1 : 0;
    rwt_ycocg_r_to_rgb16_i32(
        planes[0], planes[1], planes[2], ch == 4 ? planes[3] : NULL,
        out_tw, out_th, stride_samples, ch, out_img->bit_depth, out_img->is_float, is_lossless, tile_dst);
    return RWT_OK;
}

static rwt_status_t decode_single_tile_scaled(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *out_img,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t expected_full_w,
    uint32_t expected_full_h,
    uint8_t shift,
    int16_t *slab)
{
    if (tile_size_bytes < RWT_TILE_HEADER_SIZE) return RWT_ERR_CORRUPT;

    uint32_t tw = get_u16_le(tile_buf + 0);
    uint32_t th = get_u16_le(tile_buf + 2);
    uint16_t qstep_y = get_u16_le(tile_buf + 4);
    uint16_t qstep_c = get_u16_le(tile_buf + 6);
    uint8_t levels = tile_buf[8];
    uint8_t wavelet_type = tile_buf[9];
    uint16_t tile_flags = get_u16_le(tile_buf + 10);

    if (tw != expected_full_w || th != expected_full_h || tw == 0 || th == 0) {
        return RWT_ERR_CORRUPT;
    }

    if (out_img->bit_depth > 8) {
        return decode_single_tile_scaled_hbd(
            tile_buf, tile_size_bytes, out_img, dst_x, dst_y,
            tw, th, qstep_y, qstep_c, levels, wavelet_type, tile_flags, shift,
            (int32_t *)(void *)slab);
    }

    uint8_t ch = out_img->channels;
    uint32_t out_tw = downscale_dim(tw, shift);
    uint32_t out_th = downscale_dim(th, shift);

    if (tile_flags & RWT_TILE_FLAG_PALETTE) {
        size_t pos = RWT_TILE_HEADER_SIZE;
        if (pos + 1 > tile_size_bytes) return RWT_ERR_CORRUPT;
        uint8_t pal_count = tile_buf[pos++];
        if (pal_count == 0 || pal_count > RWT_PALETTE_MAX) return RWT_ERR_CORRUPT;
        size_t pal_bytes = (size_t)pal_count * (size_t)ch;
        if (pos + pal_bytes + 4 > tile_size_bytes) return RWT_ERR_CORRUPT;
        const uint8_t *pal = tile_buf + pos;
        pos += pal_bytes;
        uint32_t sz_idx = get_u32_le(tile_buf + pos);
        pos += 4;
        if (sz_idx > tile_size_bytes - pos) return RWT_ERR_CORRUPT;

        size_t full_npix = (size_t)tw * (size_t)th;
        rwt_status_t st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_idx, slab, full_npix);
        if (st != RWT_OK) return st;

        int32_t prev_row_first = 0;
        for (uint32_t y = 0; y < th; y++) {
            int32_t prev = (y == 0) ? 0 : prev_row_first;
            int16_t *row = slab + (size_t)y * tw;
            for (uint32_t x = 0; x < tw; x++) {
                int32_t idx = prev + (int32_t)row[x];
                if (idx < 0 || idx >= (int32_t)pal_count) return RWT_ERR_CORRUPT;
                if (x == 0) prev_row_first = idx;
                prev = idx;
                row[x] = (int16_t)idx;
            }
        }

        uint32_t stride = out_img->width * (uint32_t)ch;
        uint8_t *tile_dst = out_img->data + (size_t)dst_y * stride + (size_t)dst_x * ch;
        uint32_t step = 1u << shift;
        for (uint32_t y = 0; y < out_th; y++) {
            uint32_t sy = y * step;
            if (sy >= th) sy = th - 1;
            uint8_t *dst_row = tile_dst + (size_t)y * stride;
            const int16_t *src_row = slab + (size_t)sy * tw;
            for (uint32_t x = 0; x < out_tw; x++) {
                uint32_t sx = x * step;
                if (sx >= tw) sx = tw - 1;
                const uint8_t *c = pal + (size_t)src_row[sx] * ch;
                uint8_t *p = dst_row + (size_t)x * ch;
                p[0] = c[0];
                if (ch >= 3) {
                    p[1] = c[1]; p[2] = c[2];
                    if (ch == 4) p[3] = c[3];
                }
            }
        }
        return RWT_OK;
    }

    uint32_t ws[8], hs[8];
    uint8_t actual = 0;
    uint32_t w = tw, h = th;
    if (tw > 1 && th > 1) {
        for (uint8_t lv = 0; lv < levels && lv < 8; lv++) {
            if (w <= 1 && h <= 1) break;
            ws[actual] = w;
            hs[actual] = h;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }
    uint32_t ll_w = w, ll_h = h;
    size_t ll_count = (size_t)ll_w * (size_t)ll_h;
    size_t full_npix = (size_t)tw * (size_t)th;
    size_t coarse_end = (size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2);
    bool split_hf = (tile_flags & RWT_TILE_FLAG_SPLIT_HF) != 0;
    if (split_hf && (coarse_end <= ll_count || coarse_end >= full_npix)) {
        return RWT_ERR_CORRUPT;
    }

    uint8_t eff_shift = (shift <= actual) ? shift : actual;
    uint8_t rem_levels = (uint8_t)(actual - eff_shift);
    uint32_t target_w = (eff_shift == 0) ? tw : (eff_shift == actual ? ll_w : ws[eff_shift]);
    uint32_t target_h = (eff_shift == 0) ? th : (eff_shift == actual ? ll_h : hs[eff_shift]);
    size_t target_npix = (size_t)target_w * (size_t)target_h;

    int16_t *planes[4] = {NULL, NULL, NULL, NULL};
    for (uint8_t c = 0; c < ch; c++) {
        planes[c] = slab + (size_t)c * target_npix;
    }
    int16_t *linear = slab + (size_t)ch * target_npix;

    size_t pos = RWT_TILE_HEADER_SIZE;
    for (uint8_t c = 0; c < ch; c++) {
        uint32_t sz_ll = 0, sz_chf = 0, sz_fhf = 0;
        if (split_hf) {
            if (pos + 12 > tile_size_bytes) return RWT_ERR_CORRUPT;
            sz_ll = get_u32_le(tile_buf + pos);
            sz_chf = get_u32_le(tile_buf + pos + 4);
            sz_fhf = get_u32_le(tile_buf + pos + 8);
            pos += 12;
            if ((uint64_t)sz_ll + (uint64_t)sz_chf + (uint64_t)sz_fhf > (uint64_t)(tile_size_bytes - pos)) {
                return RWT_ERR_CORRUPT;
            }
        } else {
            if (pos + 8 > tile_size_bytes) return RWT_ERR_CORRUPT;
            sz_ll = get_u32_le(tile_buf + pos);
            sz_chf = get_u32_le(tile_buf + pos + 4);
            pos += 8;
            if ((uint64_t)sz_ll + (uint64_t)sz_chf > (uint64_t)(tile_size_bytes - pos)) {
                return RWT_ERR_CORRUPT;
            }
        }

        rwt_status_t st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_ll, linear, ll_count);
        if (st != RWT_OK) return st;
        pos += sz_ll;

        if (rem_levels == 0) {
            pos += sz_chf + sz_fhf;
            rwt_subband_unpack_with_med(linear, ll_w, ll_h, 0, planes[c]);
            bool is_chroma = (c == 1 || c == 2);
            uint16_t qs = is_chroma ? qstep_c : qstep_y;
            if (qs >= 32) {
                for (size_t i = 0; i < ll_count; i++) {
                    int32_t v = (int32_t)planes[c][i] * 2;
                    if (v < -32768) v = -32768;
                    if (v > 32767) v = 32767;
                    planes[c][i] = (int16_t)v;
                }
            }
        } else {
            if (split_hf) {
                st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_chf, linear + ll_count, coarse_end - ll_count);
                if (st != RWT_OK) return st;
                pos += sz_chf + sz_fhf;
            } else {
                /* slab has (ch + 1) * full_npix elements and target_npix <= full_npix,
                 * so linear + ll_count has room for all (full_npix - ll_count) HF coeffs directly. */
                st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_chf, linear + ll_count, full_npix - ll_count);
                pos += sz_chf;
                if (st != RWT_OK) return st;
            }

            rwt_subband_unpack_with_med(linear, target_w, target_h, rem_levels, planes[c]);

            bool is_chroma = (c == 1 || c == 2);
            uint16_t qs = is_chroma ? qstep_c : qstep_y;
            if (qs > 1) {
                /* Original levels are shifted by eff_shift; dequantize subbands directly with orig_lv = rlv + eff_shift. */
                uint32_t qw = target_w, qh = target_h;
                for (uint8_t rlv = 0; rlv < rem_levels; rlv++) {
                    uint8_t orig_lv = (uint8_t)(rlv + eff_shift);
                    uint32_t nw = (qw + 1) / 2, nh = (qh + 1) / 2;
                    double s_lh_hl, s_hh;
                    if (wavelet_type == RWT_WAVELET_97) {
                        if (orig_lv == 1)      { s_lh_hl = 0.506; s_hh = 1.045; }
                        else if (orig_lv == 2) { s_lh_hl = 0.242; s_hh = 0.486; }
                        else                   { s_lh_hl = 0.120; s_hh = 0.242; }
                    } else {
                        if (orig_lv == 1)      { s_lh_hl = 0.652; s_hh = 1.127; }
                        else if (orig_lv == 2) { s_lh_hl = 0.356; s_hh = 0.655; }
                        else                   { s_lh_hl = 0.193; s_hh = 0.356; }
                    }
                    double ch_mult = (c == 1) ? 2.45 : ((c == 2) ? 2.00 : 1.0);
                    int32_t q_lh = (int32_t)((double)qs * s_lh_hl * ch_mult + 0.5);
                    int32_t q_hh = (int32_t)((double)qs * s_hh * ch_mult + 0.5);
                    if (q_lh > 1) {
                        for (uint32_t y = 0; y < nh; y++) {
                            int16_t *r = planes[c] + (size_t)y * target_w;
                            for (uint32_t x = nw; x < qw; x++) {
                                int64_t val = (int64_t)r[x] * (int64_t)q_lh;
                                if (val < -32768) val = -32768;
                                else if (val > 32767) val = 32767;
                                r[x] = (int16_t)val;
                            }
                        }
                        for (uint32_t y = nh; y < qh; y++) {
                            int16_t *r = planes[c] + (size_t)y * target_w;
                            for (uint32_t x = 0; x < nw; x++) {
                                int64_t val = (int64_t)r[x] * (int64_t)q_lh;
                                if (val < -32768) val = -32768;
                                else if (val > 32767) val = 32767;
                                r[x] = (int16_t)val;
                            }
                        }
                    }
                    if (q_hh > 1) {
                        for (uint32_t y = nh; y < qh; y++) {
                            int16_t *r = planes[c] + (size_t)y * target_w;
                            for (uint32_t x = nw; x < qw; x++) {
                                int64_t val = (int64_t)r[x] * (int64_t)q_hh;
                                if (val < -32768) val = -32768;
                                else if (val > 32767) val = 32767;
                                r[x] = (int16_t)val;
                            }
                        }
                    }
                    qw = nw; qh = nh;
                }
                if (qs >= 32) {
                    for (uint32_t y = 0; y < qh; y++) {
                        int16_t *r = planes[c] + (size_t)y * target_w;
                        for (uint32_t x = 0; x < qw; x++) {
                            int64_t val = (int64_t)r[x] * 2;
                            if (val < -32768) val = -32768;
                            else if (val > 32767) val = 32767;
                            r[x] = (int16_t)val;
                        }
                    }
                }
            }
            st = rwt_wavelet_inverse_2d(planes[c], target_w, target_h, rem_levels, wavelet_type);
            if (st != RWT_OK) return st;
        }
    }

    uint32_t stride = out_img->width * (uint32_t)ch;
    uint8_t *tile_dst = out_img->data + (size_t)dst_y * stride + (size_t)dst_x * ch;

    if (target_w == out_tw && target_h == out_th) {
        rwt_ycocg_r_to_rgb(
            planes[0], planes[1], planes[2], ch == 4 ? planes[3] : NULL,
            target_w, target_h, stride, ch, tile_dst);
    } else {
        uint8_t extra_shift = (uint8_t)(shift - eff_shift);
        uint32_t step = 1u << extra_shift;
        for (uint32_t y = 0; y < out_th; y++) {
            uint32_t sy = y * step;
            if (sy >= target_h) sy = target_h - 1;
            uint8_t *dst_row = tile_dst + (size_t)y * stride;
            for (uint32_t x = 0; x < out_tw; x++) {
                uint32_t sx = x * step;
                if (sx >= target_w) sx = target_w - 1;
                size_t si = (size_t)sy * target_w + sx;
                uint8_t *p = dst_row + (size_t)x * ch;
                if (ch == 1) {
                    p[0] = clamp_u8_i32(planes[0][si]);
                } else {
                    int32_t yv = planes[0][si], co = planes[1][si], cg = planes[2][si];
                    int32_t t = yv - (cg >> 1);
                    int32_t g = cg + t;
                    int32_t b = t - (co >> 1);
                    int32_t r = b + co;
                    p[0] = clamp_u8_i32(r);
                    p[1] = clamp_u8_i32(g);
                    p[2] = clamp_u8_i32(b);
                    if (ch == 4) p[3] = clamp_u8_i32(planes[3][si]);
                }
            }
        }
    }
    return RWT_OK;
}

typedef struct {
    const rwt_raw_chunks_t *chunks;
    rwt_image_t *out_img;
    uint32_t full_width;
    uint32_t full_height;
    uint32_t tiles_x;
    uint32_t tile_size;
    uint32_t scaled_tile_step;
    uint32_t total_tiles;
    uint8_t shift;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} decode_scaled_ctx_t;

static RWT_THREAD_RET decode_scaled_worker(void *arg) {
    decode_scaled_ctx_t *ctx = (decode_scaled_ctx_t *)arg;
    size_t elem_scale = (ctx->out_img->bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->tile_size * (size_t)ctx->tile_size * ((size_t)ctx->out_img->channels + 1) * elem_scale;
    int16_t *heap_slab = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? tls_tile_slab_u.i16
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    if (!slab) {
        rwt_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_THREAD_RET_VAL;
    }
    for (;;) {
        if (rwt_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t idx = rwt_atomic_fetch_add_u32(&ctx->next_idx);
        if (idx >= ctx->total_tiles) break;

        uint32_t gy = idx / ctx->tiles_x;
        uint32_t gx = idx % ctx->tiles_x;
        uint32_t tx = gx * ctx->tile_size;
        uint32_t ty = gy * ctx->tile_size;
        uint32_t tw = ctx->full_width - tx;
        uint32_t th = ctx->full_height - ty;
        if (tw > ctx->tile_size) tw = ctx->tile_size;
        if (th > ctx->tile_size) th = ctx->tile_size;

        const uint8_t *ptr = NULL;
        uint32_t sz = 0;
        rwt_status_t st = raw_get_chunk(ctx->chunks, idx, ctx->chunks->verify_crc, &ptr, &sz);
        if (st == RWT_OK) {
            st = decode_single_tile_scaled(
                ptr, sz, ctx->out_img,
                gx * ctx->scaled_tile_step, gy * ctx->scaled_tile_step,
                tw, th, ctx->shift, slab);
        }
        if (st != RWT_OK) {
            rwt_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }
    free(heap_slab);
    return RWT_THREAD_RET_VAL;
}

#if RWT_HAS_WIN32_TP
static VOID CALLBACK decode_scaled_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    decode_scaled_worker(context);
}
#endif

rwt_status_t rwt_decode_scaled(
    const uint8_t *buf,
    size_t size,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts_in,
    rwt_image_t *out_img)
{
    if (!buf || !out_img) return RWT_ERR_INVALID_ARG;
    if (downscale_shift == 0) {
        return rwt_decode(buf, size, opts_in, out_img);
    }
    if (downscale_shift > 5) return RWT_ERR_INVALID_ARG;
    memset(out_img, 0, sizeof(*out_img));

    rwt_info_t info_val;
    uint64_t chunk_off = 0;
    rwt_status_t st = parse_header_only(buf, size, &info_val, &chunk_off, NULL);
    if (st != RWT_OK) return st;

    const rwt_info_t *info = &info_val;
    if (info->width == 0 || info->height == 0 || info->tile_size == 0) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t is_float = (info->flags & RWT_FLAG_FLOAT) ? 1 : 0;
    if (!rwt_format_supported(info->channels, info->bit_depth, is_float)) {
        return RWT_ERR_UNSUPPORTED;
    }

    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    if (!rwt_calc_tiles_and_bytes(info->width, info->height, info->tile_size,
                                  info->channels, info->bit_depth,
                                  &tiles_x, &tiles_y, &total_tiles, NULL) ||
        info->chunk_count < total_tiles) {
        return RWT_ERR_CORRUPT;
    }

    uint32_t scaled_tile_step = downscale_dim(info->tile_size, downscale_shift);
    uint32_t last_tw = downscale_dim(info->width - (tiles_x - 1) * info->tile_size, downscale_shift);
    uint32_t last_th = downscale_dim(info->height - (tiles_y - 1) * info->tile_size, downscale_shift);
    uint32_t out_w = (tiles_x - 1) * scaled_tile_step + last_tw;
    uint32_t out_h = (tiles_y - 1) * scaled_tile_step + last_th;

    size_t img_bytes = 0;
    if (!rwt_calc_tiles_and_bytes(out_w, out_h, info->tile_size,
                                  info->channels, info->bit_depth,
                                  NULL, NULL, NULL, &img_bytes)) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) {
        return RWT_ERR_OOM;
    }

    out_img->width = out_w;
    out_img->height = out_h;
    out_img->channels = info->channels;
    out_img->bit_depth = info->bit_depth;
    out_img->data = pixels;
    out_img->is_float = is_float;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    rwt_raw_chunks_t raw = {buf, size, chunk_off, info->chunk_count, opts.verify_crc};
    uint32_t nthreads = select_threads(opts.threads, total_tiles);

    decode_scaled_ctx_t ctx;
    ctx.chunks = &raw;
    ctx.out_img = out_img;
    ctx.full_width = info->width;
    ctx.full_height = info->height;
    ctx.tiles_x = tiles_x;
    ctx.tile_size = info->tile_size;
    ctx.scaled_tile_step = scaled_tile_step;
    ctx.total_tiles = total_tiles;
    ctx.shift = downscale_shift;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        decode_scaled_worker(&ctx);
    }
#if RWT_HAS_GCD
    else if (opts.threads == 0) {
        decode_scaled_ctx_t *pctx = &ctx;
        size_t elem_scale = (info->bit_depth > 8) ? 2u : 1u;
        size_t need_elems = (size_t)info->tile_size * (size_t)info->tile_size * ((size_t)info->channels + 1) * elem_scale;
        dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx_s) {
            uint32_t idx = (uint32_t)idx_s;
            if (rwt_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? tls_tile_slab_u.i16
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            if (!slab) {
                rwt_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            uint32_t gy = idx / pctx->tiles_x;
            uint32_t gx = idx % pctx->tiles_x;
            uint32_t tx = gx * pctx->tile_size;
            uint32_t ty = gy * pctx->tile_size;
            uint32_t tw = pctx->full_width - tx;
            uint32_t th = pctx->full_height - ty;
            if (tw > pctx->tile_size) tw = pctx->tile_size;
            if (th > pctx->tile_size) th = pctx->tile_size;
            const uint8_t *ptr = NULL;
            uint32_t sz = 0;
            rwt_status_t tile_st = raw_get_chunk(pctx->chunks, idx, pctx->chunks->verify_crc, &ptr, &sz);
            if (tile_st == RWT_OK) {
                tile_st = decode_single_tile_scaled(
                    ptr, sz, pctx->out_img,
                    gx * pctx->scaled_tile_step, gy * pctx->scaled_tile_step,
                    tw, th, pctx->shift, slab);
            }
            free(heap_slab);
            if (tile_st != RWT_OK) {
                rwt_atomic_set_first_err(&pctx->err, tile_st);
            }
        });
    }
#elif RWT_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(decode_scaled_tp_work, &ctx, NULL);
        if (!work) {
            decode_scaled_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            decode_scaled_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_thread_t *threads = (rwt_thread_t *)malloc(spawn * sizeof(rwt_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (rwt_thread_create(&threads[created], decode_scaled_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            decode_scaled_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) {
                rwt_thread_join(threads[i]);
            }
            free(threads);
        }
    }
    if (ctx.err != RWT_OK) {
        rwt_image_free(out_img);
        return ctx.err;
    }
    return RWT_OK;
}

/* === Combined ROI + Scaled Partial Decode (SPEC §7) === */

typedef struct {
    const rwt_raw_chunks_t *chunks;
    rwt_image_t *out_img;
    uint32_t full_width;
    uint32_t full_height;
    uint32_t tiles_x;
    uint32_t tile_size;
    uint32_t scaled_tile_step;
    uint32_t gx0, gy0;
    uint32_t roi_tiles_x;
    uint32_t roi_total_tiles;
    uint32_t sx0, sy0, sx1, sy1;
    uint8_t shift;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} decode_region_scaled_ctx_t;

static rwt_status_t decode_region_scaled_one_tile(
    const decode_region_scaled_ctx_t *ctx,
    uint32_t local_idx,
    int16_t *slab,
    uint8_t *tile_pixels)
{
    uint32_t gy = ctx->gy0 + (local_idx / ctx->roi_tiles_x);
    uint32_t gx = ctx->gx0 + (local_idx % ctx->roi_tiles_x);
    uint32_t global_idx = gy * ctx->tiles_x + gx;

    uint32_t tx = gx * ctx->tile_size;
    uint32_t ty = gy * ctx->tile_size;
    uint32_t tw = ctx->full_width - tx;
    uint32_t th = ctx->full_height - ty;
    if (tw > ctx->tile_size) tw = ctx->tile_size;
    if (th > ctx->tile_size) th = ctx->tile_size;

    uint32_t stx = gx * ctx->scaled_tile_step;
    uint32_t sty = gy * ctx->scaled_tile_step;
    uint32_t stw = downscale_dim(tw, ctx->shift);
    uint32_t sth = downscale_dim(th, ctx->shift);

    const uint8_t *ptr = NULL;
    uint32_t sz = 0;
    rwt_status_t st = raw_get_chunk(ctx->chunks, global_idx, ctx->chunks->verify_crc, &ptr, &sz);
    if (st != RWT_OK) return st;

    if (stx >= ctx->sx0 && sty >= ctx->sy0 && stx + stw <= ctx->sx1 && sty + sth <= ctx->sy1) {
        return decode_single_tile_scaled(
            ptr, sz, ctx->out_img, stx - ctx->sx0, sty - ctx->sy0, tw, th, ctx->shift, slab);
    }

    uint8_t ch = ctx->out_img->channels;
    size_t sample_bytes = (ctx->out_img->bit_depth > 8) ? 2u : 1u;
    rwt_image_t tile_img;
    tile_img.width = stw;
    tile_img.height = sth;
    tile_img.channels = ch;
    tile_img.bit_depth = ctx->out_img->bit_depth;
    tile_img.data = tile_pixels;
    tile_img.is_float = ctx->out_img->is_float;

    st = decode_single_tile_scaled(ptr, sz, &tile_img, 0, 0, tw, th, ctx->shift, slab);
    if (st != RWT_OK) return st;

    uint32_t ix0 = (stx > ctx->sx0) ? stx : ctx->sx0;
    uint32_t iy0 = (sty > ctx->sy0) ? sty : ctx->sy0;
    uint32_t ix1 = (stx + stw < ctx->sx1) ? (stx + stw) : ctx->sx1;
    uint32_t iy1 = (sty + sth < ctx->sy1) ? (sty + sth) : ctx->sy1;
    if (ix0 < ix1 && iy0 < iy1) {
        size_t px_bytes = (size_t)ch * sample_bytes;
        size_t copy_bytes = (size_t)(ix1 - ix0) * px_bytes;
        size_t src_stride = (size_t)stw * px_bytes;
        size_t dst_stride = (size_t)ctx->out_img->width * px_bytes;
        for (uint32_t y = iy0; y < iy1; y++) {
            const uint8_t *src_row = tile_pixels + (size_t)(y - sty) * src_stride + (size_t)(ix0 - stx) * px_bytes;
            uint8_t *dst_row = ctx->out_img->data + (size_t)(y - ctx->sy0) * dst_stride + (size_t)(ix0 - ctx->sx0) * px_bytes;
            memcpy(dst_row, src_row, copy_bytes);
        }
    }
    return RWT_OK;
}

static RWT_THREAD_RET decode_region_scaled_worker(void *arg) {
    decode_region_scaled_ctx_t *ctx = (decode_region_scaled_ctx_t *)arg;
    uint8_t ch = ctx->out_img->channels;
    size_t sample_bytes = (ctx->out_img->bit_depth > 8) ? 2u : 1u;
    size_t need_elems = (size_t)ctx->tile_size * (size_t)ctx->tile_size * ((size_t)ch + 1) * sample_bytes;
    size_t need_px = (size_t)ctx->scaled_tile_step * (size_t)ctx->scaled_tile_step * (size_t)ch * sample_bytes;
    int16_t *heap_slab = NULL;
    uint8_t *heap_px = NULL;
    int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? tls_tile_slab_u.i16
        : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
        ? tls_roi_pixels_u.u8
        : (heap_px = (uint8_t *)malloc(need_px));
    if (!slab || !tile_pixels) {
        free(heap_slab);
        free(heap_px);
        rwt_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_THREAD_RET_VAL;
    }

    for (;;) {
        if (rwt_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t local_idx = rwt_atomic_fetch_add_u32(&ctx->next_idx);
        if (local_idx >= ctx->roi_total_tiles) break;

        rwt_status_t st = decode_region_scaled_one_tile(ctx, local_idx, slab, tile_pixels);
        if (st != RWT_OK) {
            rwt_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }

    free(heap_slab);
    free(heap_px);
    return RWT_THREAD_RET_VAL;
}

#if RWT_HAS_WIN32_TP
static VOID CALLBACK decode_region_scaled_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    decode_region_scaled_worker(context);
}
#endif

rwt_status_t rwt_decode_region_scaled(
    const uint8_t *buf,
    size_t size,
    rwt_rect_t roi,
    uint8_t downscale_shift,
    const rwt_decode_opts_t *opts_in,
    rwt_image_t *out_img)
{
    if (!buf || !out_img) return RWT_ERR_INVALID_ARG;
    if (downscale_shift == 0) {
        return rwt_decode_region(buf, size, roi, opts_in, out_img);
    }
    if (downscale_shift > 5 || roi.width == 0 || roi.height == 0) {
        return RWT_ERR_INVALID_ARG;
    }
    memset(out_img, 0, sizeof(*out_img));

    rwt_info_t info_val;
    uint64_t chunk_off = 0;
    rwt_status_t st = parse_header_only(buf, size, &info_val, &chunk_off, NULL);
    if (st != RWT_OK) return st;

    const rwt_info_t *info = &info_val;
    if (info->width == 0 || info->height == 0 || info->tile_size == 0) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t is_float = (info->flags & RWT_FLAG_FLOAT) ? 1 : 0;
    if (!rwt_format_supported(info->channels, info->bit_depth, is_float)) {
        return RWT_ERR_UNSUPPORTED;
    }
    if (roi.x >= info->width || roi.y >= info->height ||
        roi.width > info->width - roi.x || roi.height > info->height - roi.y) {
        return RWT_ERR_INVALID_ARG;
    }

    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    if (!rwt_calc_tiles_and_bytes(info->width, info->height, info->tile_size,
                                  info->channels, info->bit_depth,
                                  &tiles_x, &tiles_y, &total_tiles, NULL) ||
        info->chunk_count < total_tiles) {
        return RWT_ERR_CORRUPT;
    }

    uint32_t T = info->tile_size;
    uint32_t scaled_tile_step = downscale_dim(T, downscale_shift);
    uint32_t rx_last = roi.x + roi.width - 1u;
    uint32_t ry_last = roi.y + roi.height - 1u;
    uint32_t gx0 = roi.x / T;
    uint32_t gy0 = roi.y / T;
    uint32_t gx1 = rx_last / T;
    uint32_t gy1 = ry_last / T;

    uint32_t sx0 = gx0 * scaled_tile_step + ((roi.x % T) >> downscale_shift);
    uint32_t sy0 = gy0 * scaled_tile_step + ((roi.y % T) >> downscale_shift);
    uint32_t sx1 = gx1 * scaled_tile_step + ((rx_last % T) >> downscale_shift) + 1u;
    uint32_t sy1 = gy1 * scaled_tile_step + ((ry_last % T) >> downscale_shift) + 1u;
    uint32_t out_w = sx1 - sx0;
    uint32_t out_h = sy1 - sy0;

    size_t img_bytes = 0;
    if (!rwt_calc_tiles_and_bytes(out_w, out_h, info->tile_size,
                                  info->channels, info->bit_depth,
                                  NULL, NULL, NULL, &img_bytes)) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t *pixels = (uint8_t *)malloc(img_bytes);
    if (!pixels) {
        return RWT_ERR_OOM;
    }

    out_img->width = out_w;
    out_img->height = out_h;
    out_img->channels = info->channels;
    out_img->bit_depth = info->bit_depth;
    out_img->data = pixels;
    out_img->is_float = is_float;

    uint32_t roi_tiles_x = gx1 - gx0 + 1u;
    uint32_t roi_tiles_y = gy1 - gy0 + 1u;
    uint32_t roi_total_tiles = roi_tiles_x * roi_tiles_y;

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    rwt_raw_chunks_t raw = {buf, size, chunk_off, info->chunk_count, opts.verify_crc};
    uint32_t nthreads = select_threads(opts.threads, roi_total_tiles);

    decode_region_scaled_ctx_t ctx;
    ctx.chunks = &raw;
    ctx.out_img = out_img;
    ctx.full_width = info->width;
    ctx.full_height = info->height;
    ctx.tiles_x = tiles_x;
    ctx.tile_size = T;
    ctx.scaled_tile_step = scaled_tile_step;
    ctx.gx0 = gx0;
    ctx.gy0 = gy0;
    ctx.roi_tiles_x = roi_tiles_x;
    ctx.roi_total_tiles = roi_total_tiles;
    ctx.sx0 = sx0;
    ctx.sy0 = sy0;
    ctx.sx1 = sx1;
    ctx.sy1 = sy1;
    ctx.shift = downscale_shift;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        decode_region_scaled_worker(&ctx);
    }
#if RWT_HAS_GCD
    else if (opts.threads == 0) {
        decode_region_scaled_ctx_t *pctx = &ctx;
        uint8_t ch = out_img->channels;
        size_t sample_bytes = (info->bit_depth > 8) ? 2u : 1u;
        size_t need_elems = (size_t)T * (size_t)T * ((size_t)ch + 1) * sample_bytes;
        size_t need_px = (size_t)scaled_tile_step * (size_t)scaled_tile_step * (size_t)ch * sample_bytes;
        dispatch_apply(roi_total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t local_s) {
            uint32_t local_idx = (uint32_t)local_s;
            if (rwt_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_slab = NULL;
            uint8_t *heap_px = NULL;
            int16_t *slab = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? tls_tile_slab_u.i16
                : (heap_slab = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            uint8_t *tile_pixels = (need_px <= RWT_TLS_ROI_BYTES)
                ? tls_roi_pixels_u.u8
                : (heap_px = (uint8_t *)malloc(need_px));
            if (!slab || !tile_pixels) {
                free(heap_slab);
                free(heap_px);
                rwt_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            rwt_status_t tile_st = decode_region_scaled_one_tile(pctx, local_idx, slab, tile_pixels);
            if (tile_st != RWT_OK) {
                rwt_atomic_set_first_err(&pctx->err, tile_st);
            }
            free(heap_slab);
            free(heap_px);
        });
    }
#elif RWT_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(decode_region_scaled_tp_work, &ctx, NULL);
        if (!work) {
            decode_region_scaled_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            decode_region_scaled_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_thread_t *threads = (rwt_thread_t *)malloc(spawn * sizeof(rwt_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (rwt_thread_create(&threads[created], decode_region_scaled_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            decode_region_scaled_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) {
                rwt_thread_join(threads[i]);
            }
            free(threads);
        }
    }

    if (ctx.err != RWT_OK) {
        rwt_image_free(out_img);
        return ctx.err;
    }
    return RWT_OK;
}

/* === Internal Exports for SEQ1 Extension (src/seq.c) === */

RWT_INTERNAL_FUNC bool rwt_internal_format_supported(uint8_t ch, uint8_t bd, uint8_t is_float) {
    return rwt_format_supported(ch, bd, is_float);
}

RWT_INTERNAL_FUNC bool rwt_internal_calc_tiles_and_bytes(
    uint32_t w, uint32_t h, uint16_t tile_size,
    uint8_t ch, uint8_t bit_depth,
    uint32_t *out_tx, uint32_t *out_ty, uint32_t *out_total, size_t *out_bytes)
{
    return rwt_calc_tiles_and_bytes(w, h, tile_size, ch, bit_depth, out_tx, out_ty, out_total, out_bytes);
}

RWT_INTERNAL_FUNC void rwt_internal_quality_to_qsteps(
    uint8_t quality, uint8_t bit_depth,
    uint16_t *qstep_y, uint16_t *qstep_c)
{
    quality_to_qsteps_bd(quality, bit_depth, qstep_y, qstep_c);
}

RWT_INTERNAL_FUNC uint32_t rwt_internal_select_threads(uint32_t requested, uint32_t total_tiles) {
    return select_threads(requested, total_tiles);
}

RWT_INTERNAL_FUNC rwt_status_t rwt_internal_encode_tile(
    const rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t tw,
    uint32_t th,
    uint16_t qstep_y,
    uint16_t qstep_c,
    uint8_t levels,
    uint8_t wavelet_type,
    int16_t *slab,
    uint8_t **out_buf,
    uint32_t *out_size)
{
    return encode_single_tile(img, tx, ty, tw, th, qstep_y, qstep_c, levels, wavelet_type, slab, out_buf, out_size);
}

RWT_INTERNAL_FUNC rwt_status_t rwt_internal_decode_tile(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *img,
    uint32_t tx,
    uint32_t ty,
    uint32_t expected_w,
    uint32_t expected_h,
    int16_t *slab)
{
    return decode_single_tile(tile_buf, tile_size_bytes, img, tx, ty, expected_w, expected_h, slab);
}

RWT_INTERNAL_FUNC rwt_status_t rwt_internal_decode_tile_scaled(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    rwt_image_t *out_img,
    uint32_t dst_x,
    uint32_t dst_y,
    uint32_t expected_full_w,
    uint32_t expected_full_h,
    uint8_t shift,
    int16_t *slab)
{
    return decode_single_tile_scaled(
        tile_buf, tile_size_bytes, out_img, dst_x, dst_y, expected_full_w, expected_full_h, shift, slab);
}

RWT_INTERNAL_FUNC int16_t *rwt_internal_tls_slab(void) {
    return tls_tile_slab_u.i16;
}

RWT_INTERNAL_FUNC uint8_t *rwt_internal_tls_roi_pixels(void) {
    return tls_roi_pixels_u.u8;
}

/* === Hybrid UMA Subband-Only Decode (Skips CPU IDWT & YCoCg-R) === */

static rwt_status_t decode_single_tile_to_subbands(
    const uint8_t *tile_buf,
    uint32_t tile_size_bytes,
    uint8_t channels,
    uint32_t tx,
    uint32_t ty,
    uint32_t expected_w,
    uint32_t expected_h,
    int16_t *tile_planes_base,
    size_t plane_stride_elems,
    rwt_tile_subband_meta_t *out_meta,
    int16_t *linear)
{
    if (tile_size_bytes < RWT_TILE_HEADER_SIZE) return RWT_ERR_CORRUPT;

    uint32_t tw = get_u16_le(tile_buf + 0);
    uint32_t th = get_u16_le(tile_buf + 2);
    uint16_t qstep_y = get_u16_le(tile_buf + 4);
    uint16_t qstep_c = get_u16_le(tile_buf + 6);
    uint8_t levels = tile_buf[8];
    uint8_t wavelet_type = tile_buf[9];
    uint16_t tile_flags = get_u16_le(tile_buf + 10);

    if (tw != expected_w || th != expected_h || tw == 0 || th == 0) {
        return RWT_ERR_CORRUPT;
    }
    if (wavelet_type > RWT_WAVELET_97) {
        return RWT_ERR_CORRUPT;
    }

    out_meta->tx = tx;
    out_meta->ty = ty;
    out_meta->tw = tw;
    out_meta->th = th;
    out_meta->wavelet_type = wavelet_type;
    out_meta->reserved = 0;

    size_t npix = (size_t)tw * (size_t)th;

    if (tile_flags & RWT_TILE_FLAG_PALETTE) {
        size_t pos = RWT_TILE_HEADER_SIZE;
        if (pos + 1 > tile_size_bytes) return RWT_ERR_CORRUPT;
        uint8_t pal_count = tile_buf[pos++];
        if (pal_count == 0 || pal_count > RWT_PALETTE_MAX) return RWT_ERR_CORRUPT;

        size_t pal_bytes = (size_t)pal_count * (size_t)channels;
        if (pos + pal_bytes + 4 > tile_size_bytes) return RWT_ERR_CORRUPT;
        const uint8_t *pal = tile_buf + pos;
        pos += pal_bytes;

        uint32_t sz_idx = get_u32_le(tile_buf + pos);
        pos += 4;
        if (sz_idx > tile_size_bytes - pos) return RWT_ERR_CORRUPT;

        rwt_status_t st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_idx, linear, npix);
        if (st != RWT_OK) return st;

        int16_t *planes[4] = {NULL, NULL, NULL, NULL};
        for (uint8_t c = 0; c < channels; c++) {
            planes[c] = tile_planes_base + (size_t)c * plane_stride_elems;
        }

        int32_t prev_row_first = 0;
        for (uint32_t y = 0; y < th; y++) {
            int32_t prev = (y == 0) ? 0 : prev_row_first;
            const int16_t *drow = linear + (size_t)y * tw;
            size_t row_off = (size_t)y * tw;
            for (uint32_t x = 0; x < tw; x++) {
                int32_t idx = prev + (int32_t)drow[x];
                if (idx < 0 || idx >= (int32_t)pal_count) return RWT_ERR_CORRUPT;
                if (x == 0) prev_row_first = idx;
                prev = idx;
                const uint8_t *col = pal + (size_t)idx * channels;
                for (uint8_t c = 0; c < channels; c++) {
                    planes[c][row_off + x] = (int16_t)col[c];
                }
            }
        }

        out_meta->levels = 0;
        out_meta->flags = RWT_TILE_FLAG_PALETTE;
        return RWT_OK;
    }

    uint8_t actual = 0;
    if (tw > 1 && th > 1) {
        uint32_t w = tw, h = th;
        for (uint8_t lv = 0; lv < levels && lv < 8; lv++) {
            if (w <= 1 && h <= 1) break;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }
    out_meta->levels = actual;
    out_meta->flags = (uint32_t)(tile_flags & ~RWT_TILE_FLAG_PALETTE);

    size_t ll_count = compute_ll_count(tw, th, levels);
    bool split_hf = (tile_flags & RWT_TILE_FLAG_SPLIT_HF) != 0;
    size_t coarse_end = (size_t)((tw + 1) / 2) * (size_t)((th + 1) / 2);
    if (split_hf && (coarse_end <= ll_count || coarse_end >= npix)) {
        return RWT_ERR_CORRUPT;
    }

    size_t pos = RWT_TILE_HEADER_SIZE;
    for (uint8_t c = 0; c < channels; c++) {
        rwt_status_t st;
        if (split_hf) {
            if (pos + 12 > tile_size_bytes) return RWT_ERR_CORRUPT;
            uint32_t sz_ll = get_u32_le(tile_buf + pos);
            uint32_t sz_chf = get_u32_le(tile_buf + pos + 4);
            uint32_t sz_fhf = get_u32_le(tile_buf + pos + 8);
            pos += 12;

            if (sz_ll > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_ll, linear, ll_count);
            if (st != RWT_OK) return st;
            pos += sz_ll;

            if (sz_chf > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_chf, linear + ll_count, coarse_end - ll_count);
            if (st != RWT_OK) return st;
            pos += sz_chf;

            if (sz_fhf > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_fhf, linear + coarse_end, npix - coarse_end);
            if (st != RWT_OK) return st;
            pos += sz_fhf;
        } else {
            if (pos + 8 > tile_size_bytes) return RWT_ERR_CORRUPT;
            uint32_t sz_ll = get_u32_le(tile_buf + pos);
            uint32_t sz_hf = get_u32_le(tile_buf + pos + 4);
            pos += 8;

            if (sz_ll > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_ll, linear, ll_count);
            if (st != RWT_OK) return st;
            pos += sz_ll;

            if (sz_hf > tile_size_bytes - pos) return RWT_ERR_CORRUPT;
            st = rwt_entropy_decode_coeffs(tile_buf + pos, sz_hf, linear + ll_count, npix - ll_count);
            if (st != RWT_OK) return st;
            pos += sz_hf;
        }

        int16_t *plane_c = tile_planes_base + (size_t)c * plane_stride_elems;
        rwt_subband_unpack_with_med(linear, tw, th, levels, plane_c);

        bool is_chroma = (c == 1 || c == 2);
        uint16_t qs = is_chroma ? qstep_c : qstep_y;
        if (qs > 1) {
            rwt_dequantize_plane(plane_c, tw, th, levels, qs, c, wavelet_type);
        }
    }

    return RWT_OK;
}

typedef struct {
    const rwt_raw_chunks_t *chunks;
    uint32_t full_width;
    uint32_t full_height;
    uint8_t channels;
    uint32_t tiles_x;
    uint32_t tile_size;
    uint32_t total_tiles;
    int16_t *out_planes;
    size_t plane_stride_elems;
    rwt_tile_subband_meta_t *out_meta;
    uint32_t next_idx;
    char pad_err[64];
    rwt_status_t err;
} decode_subbands_ctx_t;

static RWT_THREAD_RET decode_subbands_worker(void *arg) {
    decode_subbands_ctx_t *ctx = (decode_subbands_ctx_t *)arg;
    size_t need_elems = (size_t)ctx->tile_size * (size_t)ctx->tile_size;
    int16_t *heap_linear = NULL;
    int16_t *linear = (need_elems <= RWT_TLS_SLAB_ELEMS)
        ? tls_tile_slab_u.i16
        : (heap_linear = (int16_t *)malloc(need_elems * sizeof(int16_t)));
    if (!linear) {
        rwt_atomic_set_first_err(&ctx->err, RWT_ERR_OOM);
        return RWT_THREAD_RET_VAL;
    }

    for (;;) {
        if (rwt_atomic_load_err(&ctx->err) != RWT_OK) break;
        uint32_t idx = rwt_atomic_fetch_add_u32(&ctx->next_idx);
        if (idx >= ctx->total_tiles) break;

        uint32_t gy = idx / ctx->tiles_x;
        uint32_t gx = idx % ctx->tiles_x;
        uint32_t tx = gx * ctx->tile_size;
        uint32_t ty = gy * ctx->tile_size;
        uint32_t tw = ctx->full_width - tx;
        uint32_t th = ctx->full_height - ty;
        if (tw > ctx->tile_size) tw = ctx->tile_size;
        if (th > ctx->tile_size) th = ctx->tile_size;

        const uint8_t *ptr = NULL;
        uint32_t sz = 0;
        rwt_status_t st = raw_get_chunk(ctx->chunks, idx, ctx->chunks->verify_crc, &ptr, &sz);
        if (st == RWT_OK) {
            int16_t *tile_base = ctx->out_planes + ((size_t)idx * (size_t)ctx->channels) * ctx->plane_stride_elems;
            st = decode_single_tile_to_subbands(
                ptr, sz, ctx->channels, tx, ty, tw, th,
                tile_base, ctx->plane_stride_elems, &ctx->out_meta[idx], linear);
        }
        if (st != RWT_OK) {
            rwt_atomic_set_first_err(&ctx->err, st);
            break;
        }
    }

    free(heap_linear);
    return RWT_THREAD_RET_VAL;
}

#if RWT_HAS_WIN32_TP
static VOID CALLBACK decode_subbands_tp_work(PTP_CALLBACK_INSTANCE inst, PVOID context, PTP_WORK work) {
    (void)inst;
    (void)work;
    decode_subbands_worker(context);
}
#endif

rwt_status_t rwt_decode_tiles_to_subbands(
    const uint8_t *buf,
    size_t size,
    const rwt_decode_opts_t *opts_in,
    int16_t *out_planes,
    size_t out_planes_elems,
    size_t plane_stride_elems,
    rwt_tile_subband_meta_t *out_meta,
    uint32_t max_tiles,
    rwt_info_t *out_info)
{
    if (!buf || !out_planes || !out_meta) return RWT_ERR_INVALID_ARG;

    rwt_info_t info;
    uint64_t chunk_off = 0;
    rwt_status_t st = parse_header_only(buf, size, &info, &chunk_off, NULL);
    if (st != RWT_OK) return st;

    if (info.width == 0 || info.height == 0 || info.tile_size == 0) {
        return RWT_ERR_CORRUPT;
    }
    uint8_t is_float = (info.flags & RWT_FLAG_FLOAT) ? 1 : 0;
    if (info.bit_depth != 8 || is_float || !rwt_format_supported(info.channels, info.bit_depth, 0)) {
        return RWT_ERR_UNSUPPORTED;
    }

    uint32_t tiles_x = 0, tiles_y = 0, total_tiles = 0;
    if (!rwt_calc_tiles_and_bytes(info.width, info.height, info.tile_size,
                                  info.channels, info.bit_depth,
                                  &tiles_x, &tiles_y, &total_tiles, NULL) ||
        info.chunk_count < total_tiles) {
        return RWT_ERR_CORRUPT;
    }

    size_t min_plane_stride = (size_t)info.tile_size * (size_t)info.tile_size;
    if (max_tiles < total_tiles || plane_stride_elems < min_plane_stride) {
        return RWT_ERR_BUFFER_TOO_SMALL;
    }
    size_t total_planes = (size_t)total_tiles * (size_t)info.channels;
    if (plane_stride_elems > SIZE_MAX / total_planes ||
        out_planes_elems < total_planes * plane_stride_elems) {
        return RWT_ERR_BUFFER_TOO_SMALL;
    }

    rwt_decode_opts_t opts = opts_in ? *opts_in : rwt_default_decode_opts();
    rwt_raw_chunks_t raw = {buf, size, chunk_off, info.chunk_count, opts.verify_crc};
    uint32_t nthreads = select_threads(opts.threads, total_tiles);

    decode_subbands_ctx_t ctx;
    ctx.chunks = &raw;
    ctx.full_width = info.width;
    ctx.full_height = info.height;
    ctx.channels = info.channels;
    ctx.tiles_x = tiles_x;
    ctx.tile_size = info.tile_size;
    ctx.total_tiles = total_tiles;
    ctx.out_planes = out_planes;
    ctx.plane_stride_elems = plane_stride_elems;
    ctx.out_meta = out_meta;
    ctx.next_idx = 0;
    ctx.err = RWT_OK;

    if (nthreads <= 1) {
        decode_subbands_worker(&ctx);
    }
#if RWT_HAS_GCD
    else if (opts.threads == 0) {
        decode_subbands_ctx_t *pctx = &ctx;
        size_t need_elems = (size_t)info.tile_size * (size_t)info.tile_size;
        dispatch_apply(total_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx_s) {
            uint32_t idx = (uint32_t)idx_s;
            if (rwt_atomic_load_err(&pctx->err) != RWT_OK) return;
            int16_t *heap_linear = NULL;
            int16_t *linear = (need_elems <= RWT_TLS_SLAB_ELEMS)
                ? tls_tile_slab_u.i16
                : (heap_linear = (int16_t *)malloc(need_elems * sizeof(int16_t)));
            if (!linear) {
                rwt_atomic_set_first_err(&pctx->err, RWT_ERR_OOM);
                return;
            }
            uint32_t gy = idx / pctx->tiles_x;
            uint32_t gx = idx % pctx->tiles_x;
            uint32_t tx = gx * pctx->tile_size;
            uint32_t ty = gy * pctx->tile_size;
            uint32_t tw = pctx->full_width - tx;
            uint32_t th = pctx->full_height - ty;
            if (tw > pctx->tile_size) tw = pctx->tile_size;
            if (th > pctx->tile_size) th = pctx->tile_size;
            const uint8_t *ptr = NULL;
            uint32_t sz = 0;
            rwt_status_t tile_st = raw_get_chunk(pctx->chunks, idx, pctx->chunks->verify_crc, &ptr, &sz);
            if (tile_st == RWT_OK) {
                int16_t *tile_base = pctx->out_planes + ((size_t)idx * (size_t)pctx->channels) * pctx->plane_stride_elems;
                tile_st = decode_single_tile_to_subbands(
                    ptr, sz, pctx->channels, tx, ty, tw, th,
                    tile_base, pctx->plane_stride_elems, &pctx->out_meta[idx], linear);
            }
            free(heap_linear);
            if (tile_st != RWT_OK) {
                rwt_atomic_set_first_err(&pctx->err, tile_st);
            }
        });
    }
#elif RWT_HAS_WIN32_TP
    else if (opts.threads == 0) {
        PTP_WORK work = CreateThreadpoolWork(decode_subbands_tp_work, &ctx, NULL);
        if (!work) {
            decode_subbands_worker(&ctx);
        } else {
            for (uint32_t i = 1; i < nthreads; i++) {
                SubmitThreadpoolWork(work);
            }
            decode_subbands_worker(&ctx);
            WaitForThreadpoolWorkCallbacks(work, FALSE);
            CloseThreadpoolWork(work);
        }
    }
#endif
    else {
        uint32_t spawn = nthreads - 1u;
        rwt_thread_t *threads = (rwt_thread_t *)malloc(spawn * sizeof(rwt_thread_t));
        if (!threads) {
            ctx.err = RWT_ERR_OOM;
        } else {
            uint32_t created = 0;
            for (uint32_t i = 0; i < spawn; i++) {
                if (rwt_thread_create(&threads[created], decode_subbands_worker, &ctx) == 0) {
                    created++;
                } else {
                    break;
                }
            }
            decode_subbands_worker(&ctx);
            for (uint32_t i = 0; i < created; i++) {
                rwt_thread_join(threads[i]);
            }
            free(threads);
        }
    }

    if (ctx.err == RWT_OK && out_info) {
        *out_info = info;
    }
    return ctx.err;
}
