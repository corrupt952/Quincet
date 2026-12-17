/* SPDX-License-Identifier: Apache-2.0 OR MIT */

#ifndef QUINCET_H
#define QUINCET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QUINCET_MAGIC      0x31434E51u
#define QUINCET_TILE_SIZE  32
#define QUINCET_DIR_FLAT32 0u
#define QUINCET_DIR_DICT8  1u
#define QUINCET_DIR_DICT16 2u
#define QUINCET_DIR_D8U16  3u

typedef struct {
    int width;
    int height;
    int channels;
    int bit_depth;
    int tiles_x;
    int tiles_y;
    uint8_t dir_mode;
    uint8_t gpal_count;
} QuincetInfo;

typedef struct {
    int      n_solid;
    int      n_dup;
    int      n_os_rowxor;
    int      n_rgb_rowxor;
    int      n_ycocg3;
    int      n_fracsl3z;
    int      n_edgerb_8b;
    int      n_cubicrb_16b;
    uint8_t  dir_mode;
    uint32_t dir_bytes;
} QuincetStats;

void   quincet_init(void);
size_t quincet_max_compressed_size(int width, int height, int channels, int bit_depth);
int    quincet_get_info(const uint8_t *in, size_t in_len, QuincetInfo *info);

size_t quincet_encode(const uint8_t *raw, int width, int height, int channels, int bit_depth,
                      uint8_t *out, size_t out_cap, QuincetStats *stats);

int    quincet_decode(const uint8_t *in, size_t in_len, uint8_t *out_raw, size_t out_cap);

int    quincet_decode_tile(const uint8_t *in, size_t in_len, int tx, int ty, uint8_t *tile_out);

int    quincet_decode_crop(const uint8_t *in, size_t in_len, int cx, int cy, int cw, int ch, uint8_t *crop_out);

#ifdef __cplusplus
}
#endif

#endif

#ifdef QUINCET_IMPLEMENTATION
#ifndef QUINCET_IMPLEMENTATION_INCLUDED
#define QUINCET_IMPLEMENTATION_INCLUDED

#if defined(__ARM_BIG_ENDIAN) || defined(__AARCH64EB__) || defined(__ARMEB__) || \
    (defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#error "Quincet requires a little-endian target (big-endian is unsupported)"
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Native MSVC assumes BMI2 under /arch:AVX2 but lacks __BMI2__. */
#if !defined(QUINCET_NO_SIMD) && !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__BMI2__) || (defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)))
#include <immintrin.h>
#define QUINCET_USE_BMI2 1
#else
#define QUINCET_USE_BMI2 0
#endif

#if defined(__AVX2__) && QUINCET_USE_BMI2
#define QUINCET_USE_AVX2 1
#else
#define QUINCET_USE_AVX2 0
#endif

/* These A64 kernels are unvalidated on native MSVC ARM64 and ARM64EC. */
#if !defined(QUINCET_NO_SIMD) && !defined(_M_ARM64EC) && defined(__aarch64__) && defined(__ARM_NEON) && \
    (!defined(_MSC_VER) || defined(__clang__))
#include <arm_neon.h>
#define QUINCET_USE_NEON 1
#else
#define QUINCET_USE_NEON 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t magic;
    uint16_t width;
    uint16_t height;
    uint8_t  channels;
    uint8_t  bit_depth;
    uint8_t  dir_mode;
    uint8_t  gpal_count;
    uint32_t dict_size;
    uint32_t payload_offset;
} QncHeader;

typedef enum {
    QNC_COLOR_YCOCG3         = 0,
    QNC_COLOR_FRACSL3Z       = 1,
    QNC_COLOR_OS_MONOID      = 2,
    QNC_COLOR_RGB_ROWXOR     = 3,
    QNC_COLOR_OS_MONOID_GPAL = 4
} QncColorMode;

typedef enum {
    QNC_RGBA_OPAQUE     = 0,
    QNC_RGBA_FULL       = 1,
    QNC_RGBA_SOLID_RGBA = 2
} QncRgbaMode;

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#if defined(_M_X64) && !defined(_M_ARM64EC) && (defined(__AVX__) || defined(__AVX2__))
static inline int qnc_popcnt32(uint32_t x) { return (int)__popcnt(x); }
static inline int qnc_popcnt64(uint64_t x) { return (int)__popcnt64(x); }
#else
/* Baseline x86-64 does not guarantee POPCNT. */
static inline int qnc_popcnt32(uint32_t x) {
    x -= (x >> 1) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    return (int)((x * 0x01010101u) >> 24);
}
static inline int qnc_popcnt64(uint64_t x) {
    return qnc_popcnt32((uint32_t)x) + qnc_popcnt32((uint32_t)(x >> 32));
}
#endif
#if defined(_M_X64) && !defined(_M_ARM64EC)
static inline int qnc_ctz32(uint32_t x) { unsigned long i = 0; _BitScanForward(&i, x); return (int)i; }
static inline int qnc_clz32(uint32_t x) { unsigned long i = 0; _BitScanReverse(&i, x); return 31 - (int)i; }
static inline int qnc_ctz64(uint64_t x) { unsigned long i = 0; _BitScanForward64(&i, x); return (int)i; }
#else
static inline int qnc_ctz32(uint32_t x) { return qnc_popcnt32(~x & (x - 1u)); }
static inline int qnc_ctz64(uint64_t x) { return qnc_popcnt64(~x & (x - 1u)); }
static inline int qnc_clz32(uint32_t x) {
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return qnc_popcnt32(~x);
}
#endif
#else
static inline int qnc_ctz32(uint32_t x) { return __builtin_ctz(x); }
static inline int qnc_clz32(uint32_t x) { return __builtin_clz(x); }
static inline int qnc_popcnt32(uint32_t x) { return __builtin_popcount(x); }
static inline int qnc_ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int qnc_popcnt64(uint64_t x) { return __builtin_popcountll(x); }
#endif
static inline uint64_t qnc_pext_u64(uint64_t x, uint64_t m) {
#if QUINCET_USE_BMI2
    return _pext_u64(x, m);
#else
    uint64_t r = 0, b = 1;
    while (m) { uint64_t l = m & (0ULL - m); if (x & l) r |= b; b <<= 1; m ^= l; }
    return r;
#endif
}
static inline uint64_t qnc_pdep_u64(uint64_t x, uint64_t m) {
#if QUINCET_USE_BMI2
    return _pdep_u64(x, m);
#else
    uint64_t r = 0;
    while (m) { uint64_t l = m & (0ULL - m); if (x & 1ULL) r |= l; x >>= 1; m ^= l; }
    return r;
#endif
}
static inline uint64_t qnc_bzhi_u64(uint64_t x, unsigned n) {
#if QUINCET_USE_BMI2
    return _bzhi_u64(x, n);
#else
    return (n >= 64u) ? x : (x & ((1ULL << n) - 1ULL));
#endif
}
static inline uint32_t qnc_bzhi_u32(uint32_t x, unsigned n) {
#if QUINCET_USE_BMI2
    return _bzhi_u32(x, n);
#else
    return (n >= 32u) ? x : (x & ((1u << n) - 1u));
#endif
}
static inline uint32_t qnc_pext_u32(uint32_t x, uint32_t mask) {
#if QUINCET_USE_BMI2
    return _pext_u32(x, mask);
#else
    uint32_t res = 0u, bit = 1u;
    while (mask) {
        uint32_t lsb = mask & (0u - mask);
        if (x & lsb) res |= bit;
        bit <<= 1; mask ^= lsb;
    }
    return res;
#endif
}
static inline uint32_t qnc_pdep_u32(uint32_t x, uint32_t mask) {
#if QUINCET_USE_BMI2
    return _pdep_u32(x, mask);
#else
    uint32_t res = 0u;
    while (mask) {
        uint32_t lsb = mask & (0u - mask);
        if (x & 1u) res |= lsb;
        x >>= 1; mask ^= lsb;
    }
    return res;
#endif
}
typedef struct {
    uint8_t *buf; size_t   pos; uint64_t acc; int      bits;
} QncBitWriter;
static inline void qnc_bw_init(QncBitWriter *bw, uint8_t *buf) { bw->buf = buf; bw->pos = 0; bw->acc = 0; bw->bits = 0; }
static inline void qnc_bw_put(QncBitWriter *bw, uint64_t val, int nbits) {
    if (nbits == 0) return;
    if (bw->bits + nbits >= 64) {
        int lo = 64 - bw->bits; bw->acc |= (val << bw->bits); memcpy(bw->buf + bw->pos, &bw->acc, 8); bw->pos += 8;
        bw->acc = (lo < 64) ? (val >> lo) : 0; bw->bits = nbits - lo;
    } else { bw->acc |= (val << bw->bits); bw->bits += nbits; }
}
static inline size_t qnc_bw_finish(QncBitWriter *bw) {
    if (bw->bits > 0) {
        int nbytes = (bw->bits + 7) >> 3; memcpy(bw->buf + bw->pos, &bw->acc, (size_t)nbytes); bw->pos += (size_t)nbytes;
        bw->acc = 0; bw->bits = 0;
    }
    return bw->pos;
}
typedef struct {
    const uint8_t *buf; size_t         bitpos;
} QncBitReader;
static inline void qnc_br_init(QncBitReader *br, const uint8_t *buf) { br->buf = buf; br->bitpos = 0; }
static inline uint64_t qnc_br_peek(const QncBitReader *br) {
    uint64_t w; memcpy(&w, br->buf + (br->bitpos >> 3), 8);
    return w >> (br->bitpos & 7u);
}
static inline uint64_t qnc_br_get(QncBitReader *br, int nbits) {
    uint64_t v = qnc_bzhi_u64(qnc_br_peek(br), (unsigned)nbits); br->bitpos += (size_t)nbits;
    return v;
}
static inline size_t qnc_br_bytes_consumed(const QncBitReader *br) { return (br->bitpos + 7u) >> 3; }
static inline void qnc_bw_put_bounded(QncBitWriter *bw, uint32_t val, uint32_t range) {
    if (range <= 1u) return;
    int b = 31 - qnc_clz32(range); uint32_t t = (2u << b) - range;
    if (val < t) {
        qnc_bw_put(bw, val, b);
    } else { uint32_t x = val + t; qnc_bw_put(bw, x >> 1, b); qnc_bw_put(bw, x & 1u, 1); }
}
static inline uint32_t qnc_br_get_bounded(QncBitReader *br, uint32_t range) {
    if (range <= 1u) return 0u;
    int b = 31 - qnc_clz32(range); uint32_t t = (2u << b) - range; uint32_t pk = (uint32_t)qnc_br_peek(br);
    uint32_t v = qnc_bzhi_u32(pk, (unsigned)b);
    if (v < t) { br->bitpos += (size_t)b; return v; } uint32_t extra = (pk >> b) & 1u; br->bitpos += (size_t)(b + 1);
    return ((v << 1) | extra) - t;
}
static uint8_t  g_qnc_comb_sp_cost[256];
static uint16_t g_qnc_comb_sp_code[256];
static uint16_t g_qnc_comb_sp_dec[4096];
static uint8_t  g_qnc_comb_dn_cost[256];
static uint16_t g_qnc_comb_dn_code[256];
static uint16_t g_qnc_comb_dn_dec[512];
static int8_t g_qnc_ds_lut[16];
static int8_t g_qnc_maxq_lut[16];

/* READY must publish all table writes to readers. */
enum { QNC_TABLES_EMPTY = 0, QNC_TABLES_BUILDING = 1, QNC_TABLES_READY = 2 };
#if defined(_MSC_VER) && !defined(__clang__)
static volatile long g_qnc_tables_state = QNC_TABLES_EMPTY;
static inline int qnc_tables_ready(void) {
    return _InterlockedOr(&g_qnc_tables_state, 0) == QNC_TABLES_READY;
}
static inline int qnc_try_begin_init(void) {
    return _InterlockedCompareExchange(&g_qnc_tables_state, QNC_TABLES_BUILDING, QNC_TABLES_EMPTY) == QNC_TABLES_EMPTY;
}
static inline void qnc_publish_tables(void) {
    _InterlockedExchange(&g_qnc_tables_state, QNC_TABLES_READY);
}
#else
static int g_qnc_tables_state = QNC_TABLES_EMPTY;
static inline int qnc_tables_ready(void) {
    return __atomic_load_n(&g_qnc_tables_state, __ATOMIC_ACQUIRE) == QNC_TABLES_READY;
}
static inline int qnc_try_begin_init(void) {
    int expected = QNC_TABLES_EMPTY;
    return __atomic_compare_exchange_n(&g_qnc_tables_state, &expected, QNC_TABLES_BUILDING,
                                       0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
static inline void qnc_publish_tables(void) {
    __atomic_store_n(&g_qnc_tables_state, QNC_TABLES_READY, __ATOMIC_RELEASE);
}
#endif

void quincet_init(void) {
    if (qnc_tables_ready()) return;
    if (!qnc_try_begin_init()) {
        while (!qnc_tables_ready()) {}
        return;
    }
    static const uint8_t tb_b[9] = {0, 3, 4, 5, 6, 5, 4, 3, 0};
    static const uint8_t tb_t[9] = {0, 8, 4, 8, 58, 8, 4, 8, 0};
    static const uint8_t dn_pcode[9] = {0x0Bu, 0x03u, 0x06u, 0x00u, 0x01u, 0x02u, 0x0Eu, 0x13u, 0x2Bu};
    static const uint8_t dn_plen[9]  = {6, 5, 4, 2, 2, 3, 4, 5, 6};
    uint8_t cnt[9] = {0};
    for (int m = 0; m < 256; m++) {
        int p = qnc_popcnt32((uint32_t)m); uint8_t r = cnt[p]++; uint32_t rcode = 0; int rlen = 0;
        if (p > 0 && p < 8) {
            int b = tb_b[p]; uint32_t t = tb_t[p];
            if (r < t) { rcode = r; rlen = b; }
            else { uint32_t x = (uint32_t)r + t; rcode = (x >> 1) | ((x & 1u) << b); rlen = b + 1; }
        }
        uint32_t spc = 0; int spl = 0;
        if (p == 0)      { spc = 0x00u; spl = 1; }
        else if (p == 1) { spc = 0x01u; spl = 2; }
        else if (p == 2) { spc = 0x03u; spl = 3; }
        else if (p == 3) { spc = 0x07u; spl = 5; }
        else if (p == 4) { spc = 0x17u; spl = 5; }
        else             { spc = 0x0Fu | ((uint32_t)(p - 5) << 4); spl = 6; }
        uint32_t sc = spc | (rcode << spl); int sl = spl + rlen; g_qnc_comb_sp_code[m] = (uint16_t)sc;
        g_qnc_comb_sp_cost[m] = (uint8_t)sl; uint16_t se = (uint16_t)((uint32_t)m | ((uint32_t)sl << 8));
        for (uint32_t idx = sc; idx < 4096u; idx += (1u << sl)) g_qnc_comb_sp_dec[idx] = se;
        uint32_t dc = (uint32_t)dn_pcode[p] | (rcode << dn_plen[p]); int dl = (int)dn_plen[p] + rlen;
        g_qnc_comb_dn_code[m] = (uint16_t)dc; g_qnc_comb_dn_cost[m] = (uint8_t)dl;
        uint16_t de = (uint16_t)((uint32_t)m | ((uint32_t)dl << 8));
        for (uint32_t idx = dc; idx < 512u; idx += (1u << dl)) g_qnc_comb_dn_dec[idx] = de;
    }
    for (int pk = 0; pk < 16; pk++) {
        if ((pk & 1) == 0)      g_qnc_ds_lut[pk] = (int8_t)((0 << 3) | 1);
        else if ((pk & 7) == 1) g_qnc_ds_lut[pk] = (int8_t)((1 << 3) | 3);
        else if ((pk & 7) == 5) g_qnc_ds_lut[pk] = (int8_t)((-8) | 3);
        else if ((pk & 7) == 3) g_qnc_ds_lut[pk] = (int8_t)((0 << 3) | 7);
        else if (pk == 7)       g_qnc_ds_lut[pk] = (int8_t)((2 << 3) | 4);
        else                    g_qnc_ds_lut[pk] = (int8_t)((-16) | 4);
    }
    for (int pk = 0; pk < 16; pk++) {
        if ((pk & 1) == 0)      g_qnc_maxq_lut[pk] = (int8_t)((0 << 4) | 1);
        else if ((pk & 3) == 1) g_qnc_maxq_lut[pk] = (int8_t)((-16) | 2);
        else if ((pk & 7) == 3) g_qnc_maxq_lut[pk] = (int8_t)((1 << 4) | 3);
        else if (pk == 7)       g_qnc_maxq_lut[pk] = (int8_t)((2 << 4) | 4);
        else                    g_qnc_maxq_lut[pk] = (int8_t)((3 << 4) | 4);
    }
    qnc_publish_tables();
}
static inline void qnc_bw_put_comb8_sp(QncBitWriter *bw, uint8_t m) { qnc_bw_put(bw, g_qnc_comb_sp_code[m], g_qnc_comb_sp_cost[m]); }
static inline void qnc_bw_put_comb8_dn(QncBitWriter *bw, uint8_t m) { qnc_bw_put(bw, g_qnc_comb_dn_code[m], g_qnc_comb_dn_cost[m]); }
static inline uint8_t qnc_br_get_comb8_sp(QncBitReader *br) {
    uint16_t e = g_qnc_comb_sp_dec[qnc_br_peek(br) & 4095u]; br->bitpos += (size_t)(e >> 8);
    return (uint8_t)(e & 0xFFu);
}
static inline uint8_t qnc_br_get_comb8_dn(QncBitReader *br) {
    uint16_t e = g_qnc_comb_dn_dec[qnc_br_peek(br) & 511u]; br->bitpos += (size_t)(e >> 8);
    return (uint8_t)(e & 0xFFu);
}
static inline void qnc_bw_put_delta_s(QncBitWriter *bw, int s, int s_prev) {
    int ds = s - s_prev;
    if (ds == 0)       qnc_bw_put(bw, 0x0u, 1);
    else if (ds ==  1) qnc_bw_put(bw, 0x1u, 3);
    else if (ds == -1) qnc_bw_put(bw, 0x5u, 3);
    else if (ds ==  2) qnc_bw_put(bw, 0x7u, 4);
    else if (ds == -2) qnc_bw_put(bw, 0xFu, 4);
    else               qnc_bw_put(bw, 0x3u | ((uint64_t)(s & 0xF) << 3), 7);
}
static inline int qnc_br_get_delta_s(QncBitReader *br, int s_prev) {
    uint32_t pk = (uint32_t)qnc_br_peek(br); int8_t e = g_qnc_ds_lut[pk & 15u]; int len = e & 7; br->bitpos += (size_t)len;
    if (len == 7) return (int)((pk >> 3) & 0xFu);
    return s_prev + (e >> 3);
}
static void qnc_dyadic_comp_enc(QncBitWriter *bw, const uint32_t *e, int m, uint32_t E) {
    if (m <= 1 || E == 0u) return;
    int half = m >> 1; uint32_t EL = 0u;
    for (int i = 0; i < half; i++) EL += e[i];
    qnc_bw_put_bounded(bw, EL, E + 1u); qnc_dyadic_comp_enc(bw, e, half, EL); qnc_dyadic_comp_enc(bw, e + half, m - half, E - EL);
}
static void qnc_dyadic_comp_dec(QncBitReader *br, uint32_t *e, int m, uint32_t E) {
    if (m <= 0) return;
    if (E == 0u) { for (int i = 0; i < m; i++) e[i] = 0u; return; }
    if (m == 1)  { e[0] = E; return; }
    int half = m >> 1; uint32_t EL = qnc_br_get_bounded(br, E + 1u); qnc_dyadic_comp_dec(br, e, half, EL);
    qnc_dyadic_comp_dec(br, e + half, m - half, E - EL);
}

static inline int16_t qnc_ediv3_i16_scalar(int16_t cg) {
    uint32_t u = (uint32_t)(uint16_t)(cg + 1023);
    return (int16_t)(((u * 21846u) >> 16) - 341u);
}
#if QUINCET_USE_AVX2
static inline __m256i qnc_ediv3_i16_avx2(__m256i cg) {
    const __m256i c1023  = _mm256_set1_epi16(1023);
    const __m256i c21846 = _mm256_set1_epi16(21846);
    const __m256i c341   = _mm256_set1_epi16(341);
    return _mm256_sub_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(cg, c1023), c21846), c341);
}
static inline int64_t qnc_hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return (int64_t)_mm_cvtsi128_si32(s);
}
#elif QUINCET_USE_NEON
static inline int16x8_t qnc_ediv3_i16_neon(int16x8_t cg) {
    uint16x8_t u = vreinterpretq_u16_s16(vaddq_s16(cg, vdupq_n_s16(1023)));
    uint32x4_t lo = vmull_u16(vget_low_u16(u), vdup_n_u16(21846));
    uint32x4_t hi = vmull_high_u16(u, vdupq_n_u16(21846));
    uint16x8_t q = vcombine_u16(vshrn_n_u32(lo, 16), vshrn_n_u32(hi, 16));
    return vsubq_s16(vreinterpretq_s16_u16(q), vdupq_n_s16(341));
}
#endif

static void qnc_color_ycocg3_fwd(const int16_t *r, const int16_t *g, const int16_t *b,
                                 int16_t *y, int16_t *co, int16_t *cg) {
#if QUINCET_USE_AVX2
    for (int i = 0; i < 1024; i += 16) {
        __m256i vr = _mm256_loadu_si256((const __m256i *)(r + i));
        __m256i vg = _mm256_loadu_si256((const __m256i *)(g + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i vco = _mm256_sub_epi16(vr, vb);
        __m256i vt  = _mm256_add_epi16(vb, _mm256_srai_epi16(vco, 1));
        __m256i vcg = _mm256_sub_epi16(vg, vt);
        __m256i vy  = _mm256_add_epi16(vt, qnc_ediv3_i16_avx2(vcg));
        _mm256_storeu_si256((__m256i *)(y + i), vy);
        _mm256_storeu_si256((__m256i *)(co + i), vco);
        _mm256_storeu_si256((__m256i *)(cg + i), vcg);
    }
#elif QUINCET_USE_NEON
    for (int i = 0; i < 1024; i += 8) {
        int16x8_t vr = vld1q_s16(r + i);
        int16x8_t vg = vld1q_s16(g + i);
        int16x8_t vb = vld1q_s16(b + i);
        int16x8_t vco = vsubq_s16(vr, vb);
        int16x8_t vt  = vaddq_s16(vb, vshrq_n_s16(vco, 1));
        int16x8_t vcg = vsubq_s16(vg, vt);
        int16x8_t vy  = vaddq_s16(vt, qnc_ediv3_i16_neon(vcg));
        vst1q_s16(y + i, vy);
        vst1q_s16(co + i, vco);
        vst1q_s16(cg + i, vcg);
    }
#else
    for (int i = 0; i < 1024; i++) {
        int16_t vco = (int16_t)(r[i] - b[i]);
        int16_t vt  = (int16_t)(b[i] + (vco >> 1));
        int16_t vcg = (int16_t)(g[i] - vt);
        y[i]  = (int16_t)(vt + qnc_ediv3_i16_scalar(vcg));
        co[i] = vco;
        cg[i] = vcg;
    }
#endif
}

static void qnc_fit_fracsl3z_1pass(const int16_t *r, const int16_t *g, const int16_t *b,
                                   int8_t *out_a, int8_t *out_bc, int8_t *out_cc) {
    int64_t igg = 0, irr = 0, irg = 0, ibg = 0, ibr = 0;
#if QUINCET_USE_AVX2
    __m256i v_gg = _mm256_setzero_si256(), v_rr = _mm256_setzero_si256();
    __m256i v_rg = _mm256_setzero_si256(), v_bg = _mm256_setzero_si256(), v_br = _mm256_setzero_si256();
    for (int row = 0; row < 32; row += 2) {
        const int16_t *rp = r + row * 32, *gp = g + row * 32, *bp = b + row * 32;
        for (int off = 0; off <= 15; off += 15) {
            __m256i dr = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(rp + off + 1)),
                                          _mm256_loadu_si256((const __m256i *)(rp + off)));
            __m256i dg = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(gp + off + 1)),
                                          _mm256_loadu_si256((const __m256i *)(gp + off)));
            __m256i db = _mm256_sub_epi16(_mm256_loadu_si256((const __m256i *)(bp + off + 1)),
                                          _mm256_loadu_si256((const __m256i *)(bp + off)));
            v_gg = _mm256_add_epi32(v_gg, _mm256_madd_epi16(dg, dg));
            v_rr = _mm256_add_epi32(v_rr, _mm256_madd_epi16(dr, dr));
            v_rg = _mm256_add_epi32(v_rg, _mm256_madd_epi16(dr, dg));
            v_bg = _mm256_add_epi32(v_bg, _mm256_madd_epi16(db, dg));
            v_br = _mm256_add_epi32(v_br, _mm256_madd_epi16(db, dr));
        }
    }
    igg = qnc_hsum_epi32(v_gg); irr = qnc_hsum_epi32(v_rr);
    irg = qnc_hsum_epi32(v_rg); ibg = qnc_hsum_epi32(v_bg); ibr = qnc_hsum_epi32(v_br);
#elif QUINCET_USE_NEON
    int32x4_t v_gg = vdupq_n_s32(0), v_rr = vdupq_n_s32(0);
    int32x4_t v_rg = vdupq_n_s32(0), v_bg = vdupq_n_s32(0), v_br = vdupq_n_s32(0);
    for (int row = 0; row < 32; row += 2) {
        const int16_t *rp = r + row * 32, *gp = g + row * 32, *bp = b + row * 32;
        for (int off = 0; off <= 15; off += 15) {
            for (int k = 0; k < 16; k += 8) {
                int16x8_t dr = vsubq_s16(vld1q_s16(rp + off + k + 1), vld1q_s16(rp + off + k));
                int16x8_t dg = vsubq_s16(vld1q_s16(gp + off + k + 1), vld1q_s16(gp + off + k));
                int16x8_t db = vsubq_s16(vld1q_s16(bp + off + k + 1), vld1q_s16(bp + off + k));
                v_gg = vmlal_s16(v_gg, vget_low_s16(dg), vget_low_s16(dg));
                v_gg = vmlal_high_s16(v_gg, dg, dg);
                v_rr = vmlal_s16(v_rr, vget_low_s16(dr), vget_low_s16(dr));
                v_rr = vmlal_high_s16(v_rr, dr, dr);
                v_rg = vmlal_s16(v_rg, vget_low_s16(dr), vget_low_s16(dg));
                v_rg = vmlal_high_s16(v_rg, dr, dg);
                v_bg = vmlal_s16(v_bg, vget_low_s16(db), vget_low_s16(dg));
                v_bg = vmlal_high_s16(v_bg, db, dg);
                v_br = vmlal_s16(v_br, vget_low_s16(db), vget_low_s16(dr));
                v_br = vmlal_high_s16(v_br, db, dr);
            }
        }
    }
    igg = (int64_t)vaddvq_s32(v_gg); irr = (int64_t)vaddvq_s32(v_rr);
    irg = (int64_t)vaddvq_s32(v_rg); ibg = (int64_t)vaddvq_s32(v_bg); ibr = (int64_t)vaddvq_s32(v_br);
#else
    for (int row = 0; row < 32; row += 2) {
        const int16_t *rp = r + row * 32, *gp = g + row * 32, *bp = b + row * 32;
        for (int off = 0; off <= 15; off += 15) {
            for (int k = 0; k < 16; k++) {
                int32_t dr = rp[off + k + 1] - rp[off + k];
                int32_t dg = gp[off + k + 1] - gp[off + k];
                int32_t db = bp[off + k + 1] - bp[off + k];
                igg += (int64_t)(dg * dg); irr += (int64_t)(dr * dr);
                irg += (int64_t)(dr * dg); ibg += (int64_t)(db * dg); ibr += (int64_t)(db * dr);
            }
        }
    }
#endif
    double sgg = (double)igg, srr = (double)irr, srg = (double)irg, sbg = (double)ibg, sbr = (double)ibr;
    int a = 16;
    if (sgg > 64.0) {
        a = (int)llround(16.0 * srg / sgg);
        if (a < -24) a = -24; else if (a > 24) a = 24;
    }
    double af = (double)a * (1.0 / 16.0);
    double sr1r1 = srr - 2.0 * af * srg + af * af * sgg;
    double sbr1  = sbr - af * sbg;
    double sgr1  = srg - af * sgg;
    int bc = 16, cc = 0;
    double det = sgg * sr1r1 - sgr1 * sgr1;
    if (det > 1024.0) {
        bc = (int)llround(16.0 * (sbg * sr1r1 - sbr1 * sgr1) / det);
        cc = (int)llround(16.0 * (sgg * sbr1  - sgr1 * sbg)  / det);
    } else if (sgg > 64.0) {
        bc = (int)llround(16.0 * sbg / sgg);
    }
    if (bc < -24) bc = -24; else if (bc > 24) bc = 24;
    if (cc < -24) cc = -24; else if (cc > 24) cc = 24;
    *out_a = (int8_t)a; *out_bc = (int8_t)bc; *out_cc = (int8_t)cc;
}

static void qnc_color_fracsl3z_fwd(const int16_t *r, const int16_t *g, const int16_t *b,
                                   int8_t a, int8_t bc, int8_t cc,
                                   int16_t *p0, int16_t *p1, int16_t *p2) {
#if QUINCET_USE_AVX2
    const __m256i va = _mm256_set1_epi16(a), vbc = _mm256_set1_epi16(bc);
    const __m256i vcc = _mm256_set1_epi16(cc), v8 = _mm256_set1_epi16(8);
    for (int i = 0; i < 1024; i += 16) {
        __m256i vr = _mm256_loadu_si256((const __m256i *)(r + i));
        __m256i vg = _mm256_loadu_si256((const __m256i *)(g + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i vr1 = _mm256_sub_epi16(vr, _mm256_srai_epi16(_mm256_add_epi16(_mm256_mullo_epi16(va, vg), v8), 4));
        __m256i t2  = _mm256_add_epi16(_mm256_mullo_epi16(vbc, vg), _mm256_mullo_epi16(vcc, vr1));
        __m256i vb1 = _mm256_sub_epi16(vb, _mm256_srai_epi16(_mm256_add_epi16(t2, v8), 4));
        _mm256_storeu_si256((__m256i *)(p0 + i), vg);
        _mm256_storeu_si256((__m256i *)(p1 + i), vr1);
        _mm256_storeu_si256((__m256i *)(p2 + i), vb1);
    }
#elif QUINCET_USE_NEON
    const int16x8_t va = vdupq_n_s16(a), vbc = vdupq_n_s16(bc);
    const int16x8_t vcc = vdupq_n_s16(cc), v8 = vdupq_n_s16(8);
    for (int i = 0; i < 1024; i += 8) {
        int16x8_t vr = vld1q_s16(r + i);
        int16x8_t vg = vld1q_s16(g + i);
        int16x8_t vb = vld1q_s16(b + i);
        int16x8_t vr1 = vsubq_s16(vr, vshrq_n_s16(vaddq_s16(vmulq_s16(va, vg), v8), 4));
        int16x8_t t2  = vmlaq_s16(vmulq_s16(vbc, vg), vcc, vr1);
        int16x8_t vb1 = vsubq_s16(vb, vshrq_n_s16(vaddq_s16(t2, v8), 4));
        vst1q_s16(p0 + i, vg);
        vst1q_s16(p1 + i, vr1);
        vst1q_s16(p2 + i, vb1);
    }
#else
    for (int i = 0; i < 1024; i++) {
        int16_t vg = g[i];
        int16_t vr1 = (int16_t)(r[i] - (((int32_t)a * vg + 8) >> 4));
        int16_t vb1 = (int16_t)(b[i] - (((int32_t)bc * vg + (int32_t)cc * vr1 + 8) >> 4));
        p0[i] = vg; p1[i] = vr1; p2[i] = vb1;
    }
#endif
}

static void qnc_color_inv_store_rgb8(QncColorMode cmode, int8_t a, int8_t bc, int8_t cc,
                                     const int16_t *p0, const int16_t *p1, const int16_t *p2,
                                     uint8_t *tile_out) {
#if QUINCET_USE_AVX2
    const __m128i sh_r0 = _mm_setr_epi8( 0,-1,-1,  1,-1,-1,  2,-1,-1,  3,-1,-1,  4,-1,-1,  5);
    const __m128i sh_g0 = _mm_setr_epi8(-1, 0,-1, -1, 1,-1, -1, 2,-1, -1, 3,-1, -1, 4,-1, -1);
    const __m128i sh_b0 = _mm_setr_epi8(-1,-1, 0, -1,-1, 1, -1,-1, 2, -1,-1, 3, -1,-1, 4, -1);
    const __m128i sh_r1 = _mm_setr_epi8(-1,-1, 6, -1,-1, 7, -1,-1, 8, -1,-1, 9, -1,-1,10, -1);
    const __m128i sh_g1 = _mm_setr_epi8( 5,-1,-1,  6,-1,-1,  7,-1,-1,  8,-1,-1,  9,-1,-1, 10);
    const __m128i sh_b1 = _mm_setr_epi8(-1, 5,-1, -1, 6,-1, -1, 7,-1, -1, 8,-1, -1, 9,-1, -1);
    const __m128i sh_r2 = _mm_setr_epi8(-1,11,-1, -1,12,-1, -1,13,-1, -1,14,-1, -1,15,-1, -1);
    const __m128i sh_g2 = _mm_setr_epi8(-1,-1,11, -1,-1,12, -1,-1,13, -1,-1,14, -1,-1,15, -1);
    const __m128i sh_b2 = _mm_setr_epi8(10,-1,-1, 11,-1,-1, 12,-1,-1, 13,-1,-1, 14,-1,-1, 15);
    const __m256i vz = _mm256_setzero_si256();
    if (cmode == QNC_COLOR_FRACSL3Z) {
        const __m256i va = _mm256_set1_epi16(a), vb = _mm256_set1_epi16(bc);
        const __m256i vc = _mm256_set1_epi16(cc), v8 = _mm256_set1_epi16(8);
        for (int i = 0; i < 1024; i += 16) {
            __m256i vg  = _mm256_loadu_si256((const __m256i *)(p0 + i));
            __m256i vd1 = _mm256_loadu_si256((const __m256i *)(p1 + i));
            __m256i vd2 = _mm256_loadu_si256((const __m256i *)(p2 + i));
            __m256i vr  = _mm256_add_epi16(vd1, _mm256_srai_epi16(_mm256_add_epi16(_mm256_mullo_epi16(va, vg), v8), 4));
            __m256i t2  = _mm256_add_epi16(_mm256_mullo_epi16(vb, vg), _mm256_mullo_epi16(vc, vd1));
            __m256i vbl = _mm256_add_epi16(vd2, _mm256_srai_epi16(_mm256_add_epi16(t2, v8), 4));
            __m128i r8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vr, vz), 0xD8));
            __m128i g8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vg, vz), 0xD8));
            __m128i b8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vbl, vz), 0xD8));
            uint8_t *dst = tile_out + i * 3;
            _mm_storeu_si128((__m128i *)(dst +  0), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, sh_r0), _mm_shuffle_epi8(g8, sh_g0)), _mm_shuffle_epi8(b8, sh_b0)));
            _mm_storeu_si128((__m128i *)(dst + 16), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, sh_r1), _mm_shuffle_epi8(g8, sh_g1)), _mm_shuffle_epi8(b8, sh_b1)));
            _mm_storeu_si128((__m128i *)(dst + 32), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, sh_r2), _mm_shuffle_epi8(g8, sh_g2)), _mm_shuffle_epi8(b8, sh_b2)));
        }
    } else {
        for (int i = 0; i < 1024; i += 16) {
            __m256i vy  = _mm256_loadu_si256((const __m256i *)(p0 + i));
            __m256i vco = _mm256_loadu_si256((const __m256i *)(p1 + i));
            __m256i vcg = _mm256_loadu_si256((const __m256i *)(p2 + i));
            __m256i vt  = _mm256_sub_epi16(vy, qnc_ediv3_i16_avx2(vcg));
            __m256i vg  = _mm256_add_epi16(vcg, vt);
            __m256i vb  = _mm256_sub_epi16(vt, _mm256_srai_epi16(vco, 1));
            __m256i vr  = _mm256_add_epi16(vb, vco);
            __m128i r8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vr, vz), 0xD8));
            __m128i g8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vg, vz), 0xD8));
            __m128i b8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vb, vz), 0xD8));
            uint8_t *dst = tile_out + i * 3;
            _mm_storeu_si128((__m128i *)(dst +  0), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, sh_r0), _mm_shuffle_epi8(g8, sh_g0)), _mm_shuffle_epi8(b8, sh_b0)));
            _mm_storeu_si128((__m128i *)(dst + 16), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, sh_r1), _mm_shuffle_epi8(g8, sh_g1)), _mm_shuffle_epi8(b8, sh_b1)));
            _mm_storeu_si128((__m128i *)(dst + 32), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, sh_r2), _mm_shuffle_epi8(g8, sh_g2)), _mm_shuffle_epi8(b8, sh_b2)));
        }
    }
#elif QUINCET_USE_NEON
    if (cmode == QNC_COLOR_FRACSL3Z) {
        const int16x8_t va = vdupq_n_s16(a), vb = vdupq_n_s16(bc);
        const int16x8_t vc = vdupq_n_s16(cc), v8 = vdupq_n_s16(8);
        for (int i = 0; i < 1024; i += 16) {
            int16x8_t vg0 = vld1q_s16(p0 + i), vd10 = vld1q_s16(p1 + i), vd20 = vld1q_s16(p2 + i);
            int16x8_t vr0 = vaddq_s16(vd10, vshrq_n_s16(vaddq_s16(vmulq_s16(va, vg0), v8), 4));
            int16x8_t t20 = vmlaq_s16(vmulq_s16(vb, vg0), vc, vd10);
            int16x8_t vb0 = vaddq_s16(vd20, vshrq_n_s16(vaddq_s16(t20, v8), 4));

            int16x8_t vg1 = vld1q_s16(p0 + i + 8), vd11 = vld1q_s16(p1 + i + 8), vd21 = vld1q_s16(p2 + i + 8);
            int16x8_t vr1 = vaddq_s16(vd11, vshrq_n_s16(vaddq_s16(vmulq_s16(va, vg1), v8), 4));
            int16x8_t t21 = vmlaq_s16(vmulq_s16(vb, vg1), vc, vd11);
            int16x8_t vb1 = vaddq_s16(vd21, vshrq_n_s16(vaddq_s16(t21, v8), 4));

            uint8x16x3_t rgb;
            rgb.val[0] = vcombine_u8(vqmovun_s16(vr0), vqmovun_s16(vr1));
            rgb.val[1] = vcombine_u8(vqmovun_s16(vg0), vqmovun_s16(vg1));
            rgb.val[2] = vcombine_u8(vqmovun_s16(vb0), vqmovun_s16(vb1));
            vst3q_u8(tile_out + i * 3, rgb);
        }
    } else {
        for (int i = 0; i < 1024; i += 16) {
            int16x8_t vy0 = vld1q_s16(p0 + i), vco0 = vld1q_s16(p1 + i), vcg0 = vld1q_s16(p2 + i);
            int16x8_t vt0 = vsubq_s16(vy0, qnc_ediv3_i16_neon(vcg0));
            int16x8_t vg0 = vaddq_s16(vcg0, vt0);
            int16x8_t vb0 = vsubq_s16(vt0, vshrq_n_s16(vco0, 1));
            int16x8_t vr0 = vaddq_s16(vb0, vco0);

            int16x8_t vy1 = vld1q_s16(p0 + i + 8), vco1 = vld1q_s16(p1 + i + 8), vcg1 = vld1q_s16(p2 + i + 8);
            int16x8_t vt1 = vsubq_s16(vy1, qnc_ediv3_i16_neon(vcg1));
            int16x8_t vg1 = vaddq_s16(vcg1, vt1);
            int16x8_t vb1 = vsubq_s16(vt1, vshrq_n_s16(vco1, 1));
            int16x8_t vr1 = vaddq_s16(vb1, vco1);

            uint8x16x3_t rgb;
            rgb.val[0] = vcombine_u8(vqmovun_s16(vr0), vqmovun_s16(vr1));
            rgb.val[1] = vcombine_u8(vqmovun_s16(vg0), vqmovun_s16(vg1));
            rgb.val[2] = vcombine_u8(vqmovun_s16(vb0), vqmovun_s16(vb1));
            vst3q_u8(tile_out + i * 3, rgb);
        }
    }
#else
    if (cmode == QNC_COLOR_FRACSL3Z) {
        for (int i = 0; i < 1024; i++) {
            int16_t vg = p0[i], vd1 = p1[i], vd2 = p2[i];
            int16_t vr = (int16_t)(vd1 + (((int32_t)a * vg + 8) >> 4));
            int16_t vb = (int16_t)(vd2 + (((int32_t)bc * vg + (int32_t)cc * vd1 + 8) >> 4));
            tile_out[i * 3 + 0] = (uint8_t)vr;
            tile_out[i * 3 + 1] = (uint8_t)vg;
            tile_out[i * 3 + 2] = (uint8_t)vb;
        }
    } else {
        for (int i = 0; i < 1024; i++) {
            int16_t vy = p0[i], vco = p1[i], vcg = p2[i];
            int16_t vt = (int16_t)(vy - qnc_ediv3_i16_scalar(vcg));
            int16_t vg = (int16_t)(vcg + vt);
            int16_t vb = (int16_t)(vt - (vco >> 1));
            int16_t vr = (int16_t)(vb + vco);
            tile_out[i * 3 + 0] = (uint8_t)vr;
            tile_out[i * 3 + 1] = (uint8_t)vg;
            tile_out[i * 3 + 2] = (uint8_t)vb;
        }
    }
#endif
}

static int qnc_try_os_monoid_rgb8(const uint8_t *tile, uint32_t pal_out[64], uint8_t ranks[1024], int *out_diff_rows) {
    uint32_t pal[64], ht_col[128]; uint16_t freq[64]; uint8_t  raw_idx[1024], ht_idx[128];
    memset(ht_idx, 0xFF, sizeof(ht_idx)); int k = 0, diff_rows = 1; uint32_t prev_c = 0xFFFFFFFFu; uint8_t  prev_i = 0;
#if QUINCET_USE_AVX2
    __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256(), p2 = _mm256_setzero_si256();
#endif
    for (int y = 0; y < 32; y++) {
        const uint8_t *row = tile + y * 96;
#if QUINCET_USE_AVX2
        __m256i r0 = _mm256_loadu_si256((const __m256i *)(row +  0)); __m256i r1 = _mm256_loadu_si256((const __m256i *)(row + 32));
        __m256i r2 = _mm256_loadu_si256((const __m256i *)(row + 64));
        if (y > 0) {
            __m256i d = _mm256_or_si256(_mm256_or_si256(_mm256_xor_si256(r0, p0), _mm256_xor_si256(r1, p1)), _mm256_xor_si256(r2, p2));
            if (_mm256_testz_si256(d, d)) {
                _mm256_storeu_si256((__m256i *)(raw_idx + y * 32), _mm256_loadu_si256((const __m256i *)(raw_idx + (y - 1) * 32)));
                continue;
            }
            diff_rows++;
        }
        p0 = r0; p1 = r1; p2 = r2;
#else
        if (y > 0 && memcmp(row, row - 96, 96) == 0) { memcpy(raw_idx + y * 32, raw_idx + (y - 1) * 32, 32); continue; }
        if (y > 0) diff_rows++;
#endif
        int base = y * 32, x_end = (y == 31) ? 31 : 32;
        for (int x = 0; x < 32; x++) {
            int i = base + x; uint32_t c;
            if (x < x_end) { uint32_t w; memcpy(&w, tile + i * 3, 4); c = w & 0x00FFFFFFu; }
            else c = (uint32_t)tile[3069] | ((uint32_t)tile[3070] << 8) | ((uint32_t)tile[3071] << 16);
            if (c == prev_c) { freq[prev_i]++; raw_idx[i] = prev_i; continue; }
            uint32_t h = (c * 2654435761u) >> 25; uint8_t found = 0xFFu;
            while (ht_idx[h] != 0xFFu) {
                if (ht_col[h] == c) { found = ht_idx[h]; break; } h = (h + 1u) & 127u;
            }
            if (found == 0xFFu) {
                if (k == 64) return 0;
                found = (uint8_t)k; ht_col[h] = c; ht_idx[h] = found;
                pal[k] = ((c & 0xFFu) << 16) | (c & 0xFF00u) | ((c >> 16) & 0xFFu); freq[k] = 0; k++;
            }
            freq[found]++; raw_idx[i] = found; prev_c = c; prev_i = found;
        }
    }
    if (out_diff_rows) *out_diff_rows = diff_rows;
    int order[64];
    for (int j = 0; j < k; j++) order[j] = j;
    for (int i = 1; i < k; i++) {
        int oi = order[i], j = i - 1;
        while (j >= 0 && freq[order[j]] < freq[oi]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = oi;
    }
    uint8_t remap[64] = {0};
    for (int j = 0; j < k; j++) { pal_out[j] = pal[order[j]]; remap[order[j]] = (uint8_t)j; }
#if QUINCET_USE_AVX2
    __m256i vr0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)remap));
    if (k <= 16) {
        for (int i = 0; i < 1024; i += 32) _mm256_storeu_si256((__m256i *)(ranks + i), _mm256_shuffle_epi8(vr0, _mm256_loadu_si256((const __m256i *)(raw_idx + i))));
    } else {
        __m256i vr1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(remap + 16)));
        __m256i vr2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(remap + 32)));
        __m256i vr3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(remap + 48)));
        for (int i = 0; i < 1024; i += 32) {
            __m256i vi = _mm256_loadu_si256((const __m256i *)(raw_idx + i)), lo = _mm256_and_si256(vi, _mm256_set1_epi8(0x0F));
            __m256i b4 = _mm256_slli_epi16(vi, 3), b5 = _mm256_slli_epi16(vi, 2);
            __m256i r01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(vr0, lo), _mm256_shuffle_epi8(vr1, lo), b4);
            __m256i r23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(vr2, lo), _mm256_shuffle_epi8(vr3, lo), b4);
            _mm256_storeu_si256((__m256i *)(ranks + i), _mm256_blendv_epi8(r01, r23, b5));
        }
    }
#else
    for (int i = 0; i < 1024; i++) ranks[i] = remap[raw_idx[i]];
#endif
    return k;
}
static size_t qnc_encode_os_rowxor(const uint8_t *ranks, int k_os, uint8_t *out) {
    uint8_t rx[32][32]; uint32_t row_nz_mask = 0u;
#if QUINCET_USE_AVX2
    __m256i vp = _mm256_setzero_si256();
    for (int y = 0; y < 32; y++) {
        __m256i vc = _mm256_loadu_si256((const __m256i *)(ranks + y * 32)), vd = _mm256_xor_si256(vc, vp);
        _mm256_storeu_si256((__m256i *)rx[y], vd); vp = vc;
        if (!_mm256_testz_si256(vd, vd)) row_nz_mask |= (1u << y);
    }
#else
    uint8_t prev[32]; memset(prev, 0, 32);
    for (int y = 0; y < 32; y++) {
        const uint8_t *cur = ranks + y * 32; uint8_t nz = 0;
        for (int x = 0; x < 32; x++) { uint8_t d = (uint8_t)(cur[x] ^ prev[x]); rx[y][x] = d; nz |= d; prev[x] = cur[x]; }
        if (nz) row_nz_mask |= (1u << y);
    }
#endif
    memcpy(out, &row_nz_mask, 4);
    if (row_nz_mask == 0u) return 4;
    int bits_k = (k_os <= 2) ? 1 : (k_os <= 4) ? 2 : (k_os <= 8) ? 3
               : (k_os <= 16) ? 4 : (k_os <= 32) ? 5 : 6;
    QncBitWriter bw; qnc_bw_init(&bw, out + 4); uint32_t rm = row_nz_mask;
    while (rm) {
        int y = qnc_ctz32(rm); rm &= rm - 1u; const uint8_t *r0 = rx[y]; uint8_t rh[32]; uint32_t m_raw = 0u, m_hx = 0u;
#if QUINCET_USE_AVX2
        __m256i vr = _mm256_loadu_si256((const __m256i *)r0), vz = _mm256_setzero_si256();
        __m256i vsh = _mm256_alignr_epi8(vr, _mm256_permute2x128_si256(vz, vr, 0x21), 15);
        __m256i vh = _mm256_xor_si256(vr, vsh);
        _mm256_storeu_si256((__m256i *)rh, vh);
        m_raw = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vr, vz));
        m_hx  = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vh, vz));
#else
        uint8_t p = 0;
        for (int x = 0; x < 32; x++) {
            uint8_t v = r0[x]; uint8_t h = (uint8_t)(v ^ p); rh[x] = h; p = v;
            if (v) m_raw |= (1u << x);
            if (h) m_hx  |= (1u << x);
        }
#endif
        int use_hx = (qnc_popcnt32(m_hx) < qnc_popcnt32(m_raw)) ? 1 : 0; const uint8_t *src = use_hx ? rh : r0;
        uint32_t m32 = use_hx ? m_hx : m_raw; qnc_bw_put(&bw, (uint64_t)use_hx, 1);
        int ccost = g_qnc_comb_sp_cost[(m32 >>  0) & 0xFFu] + g_qnc_comb_sp_cost[(m32 >>  8) & 0xFFu]
                  + g_qnc_comb_sp_cost[(m32 >> 16) & 0xFFu] + g_qnc_comb_sp_cost[(m32 >> 24) & 0xFFu];
        if (ccost < 32) {
            qnc_bw_put(&bw, 0u, 1); qnc_bw_put_comb8_sp(&bw, (uint8_t)((m32 >>  0) & 0xFFu));
            qnc_bw_put_comb8_sp(&bw, (uint8_t)((m32 >>  8) & 0xFFu)); qnc_bw_put_comb8_sp(&bw, (uint8_t)((m32 >> 16) & 0xFFu));
            qnc_bw_put_comb8_sp(&bw, (uint8_t)((m32 >> 24) & 0xFFu));
        } else { qnc_bw_put(&bw, 1u, 1); qnc_bw_put(&bw, m32, 32); }
        if (k_os > 2) {
            int cnt = qnc_popcnt32(m32); uint8_t v0 = src[qnc_ctz32(m32)];
            if (cnt == 1) {
                qnc_bw_put(&bw, v0, bits_k);
            } else {
                int uniform = 1; uint32_t tm = m32 & (m32 - 1u);
                while (tm) {
                    int x = qnc_ctz32(tm);
                    if (src[x] != v0) { uniform = 0; break; } tm &= tm - 1u;
                }
                if (uniform) {
                    qnc_bw_put(&bw, 1u, 1); qnc_bw_put(&bw, v0, bits_k);
                } else {
                    qnc_bw_put(&bw, 0u, 1); tm = m32;
                    while (tm) { int x = qnc_ctz32(tm); qnc_bw_put(&bw, src[x], bits_k); tm &= tm - 1u; }
                }
            }
        }
    }
    return 4 + qnc_bw_finish(&bw);
}
static void qnc_decode_os_rowxor_rgb8(const uint8_t *in, int k_os,
                                     const uint8_t pal_r[64], const uint8_t pal_g[64], const uint8_t pal_b[64],
                                     uint8_t *tile_out) {
    uint32_t row_nz_mask = 0u; memcpy(&row_nz_mask, in, 4);
    int bits_k = (k_os <= 2) ? 1 : (k_os <= 4) ? 2 : (k_os <= 8) ? 3 : (k_os <= 16) ? 4 : (k_os <= 32) ? 5 : 6;
    QncBitReader br; qnc_br_init(&br, in + 4);
#if QUINCET_USE_AVX2
    __m256i vpr0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_r + 0)));
    __m256i vpg0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_g + 0)));
    __m256i vpb0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_b + 0)));
    __m256i vpr1 = _mm256_setzero_si256(), vpg1 = _mm256_setzero_si256(), vpb1 = _mm256_setzero_si256();
    __m256i vpr2 = _mm256_setzero_si256(), vpg2 = _mm256_setzero_si256(), vpb2 = _mm256_setzero_si256();
    __m256i vpr3 = _mm256_setzero_si256(), vpg3 = _mm256_setzero_si256(), vpb3 = _mm256_setzero_si256();
    if (k_os > 16) {
        vpr1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_r + 16)));
        vpg1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_g + 16)));
        vpb1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_b + 16)));
        if (k_os > 32) {
            vpr2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_r + 32)));
            vpg2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_g + 32)));
            vpb2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_b + 32)));
            vpr3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_r + 48)));
            vpg3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_g + 48)));
            vpb3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pal_b + 48)));
        }
    }
    const __m128i sr0 = _mm_setr_epi8( 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1, 5);
    const __m128i sg0 = _mm_setr_epi8(-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1);
    const __m128i sb0 = _mm_setr_epi8(-1,-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1);
    const __m128i sr1 = _mm_setr_epi8(-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10,-1);
    const __m128i sg1 = _mm_setr_epi8( 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10);
    const __m128i sb1 = _mm_setr_epi8(-1, 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1);
    const __m128i sr2 = _mm_setr_epi8(-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1,-1);
    const __m128i sg2 = _mm_setr_epi8(-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1);
    const __m128i sb2 = _mm_setr_epi8(10,-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15); __m256i vprev = _mm256_setzero_si256();
#else
    uint8_t prev[32]; memset(prev, 0, 32);
#endif
    for (int y = 0; y < 32; y++) {
        uint8_t *dst = tile_out + y * 96;
        if (!(row_nz_mask & (1u << y))) {
            if (y == 0) {
                uint8_t r0 = pal_r[0], g0 = pal_g[0], b0 = pal_b[0];
                for (int i = 0; i < 32; i++) { dst[i*3] = r0; dst[i*3+1] = g0; dst[i*3+2] = b0; }
            } else { memcpy(dst, dst - 96, 96); }
            continue;
        }
        int use_hx = (int)qnc_br_get(&br, 1); uint32_t m32 = 0u;
        if (qnc_br_get(&br, 1) == 0u) {
            m32  = (uint32_t)qnc_br_get_comb8_sp(&br); m32 |= (uint32_t)qnc_br_get_comb8_sp(&br) << 8;
            m32 |= (uint32_t)qnc_br_get_comb8_sp(&br) << 16; m32 |= (uint32_t)qnc_br_get_comb8_sp(&br) << 24;
        } else { m32 = (uint32_t)qnc_br_get(&br, 32); }
        uint8_t row[32]; memset(row, 0, 32); uint32_t tm = m32;
        if (k_os == 2) {
            while (tm) { int x = qnc_ctz32(tm); row[x] = 1; tm &= tm - 1u; }
        } else {
            int cnt = qnc_popcnt32(m32);
            if (cnt == 1) {
                row[qnc_ctz32(m32)] = (uint8_t)qnc_br_get(&br, bits_k);
            } else if (qnc_br_get(&br, 1) == 1u) {
                uint8_t v0 = (uint8_t)qnc_br_get(&br, bits_k);
                while (tm) { int x = qnc_ctz32(tm); row[x] = v0; tm &= tm - 1u; }
            } else {
                while (tm) { int x = qnc_ctz32(tm); row[x] = (uint8_t)qnc_br_get(&br, bits_k); tm &= tm - 1u; }
            }
        }
        if (use_hx) { uint8_t acc = 0; for (int x = 0; x < 32; x++) { acc ^= row[x]; row[x] = acc; } }
#if QUINCET_USE_AVX2
        vprev = _mm256_xor_si256(vprev, _mm256_loadu_si256((const __m256i *)row));
        __m256i lo4 = _mm256_and_si256(vprev, _mm256_set1_epi8(0x0F));
        __m256i rr = _mm256_shuffle_epi8(vpr0, lo4), gg = _mm256_shuffle_epi8(vpg0, lo4), bb = _mm256_shuffle_epi8(vpb0, lo4);
        if (k_os > 16) {
            __m256i b4 = _mm256_slli_epi16(vprev, 3); rr = _mm256_blendv_epi8(rr, _mm256_shuffle_epi8(vpr1, lo4), b4);
            gg = _mm256_blendv_epi8(gg, _mm256_shuffle_epi8(vpg1, lo4), b4);
            bb = _mm256_blendv_epi8(bb, _mm256_shuffle_epi8(vpb1, lo4), b4);
            if (k_os > 32) {
                __m256i r23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(vpr2, lo4), _mm256_shuffle_epi8(vpr3, lo4), b4);
                __m256i g23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(vpg2, lo4), _mm256_shuffle_epi8(vpg3, lo4), b4);
                __m256i b23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(vpb2, lo4), _mm256_shuffle_epi8(vpb3, lo4), b4);
                __m256i b5 = _mm256_slli_epi16(vprev, 2);
                rr = _mm256_blendv_epi8(rr, r23, b5); gg = _mm256_blendv_epi8(gg, g23, b5); bb = _mm256_blendv_epi8(bb, b23, b5);
            }
        }
        for (int h = 0; h < 2; h++) {
            __m128i rl = (h == 0) ? _mm256_castsi256_si128(rr) : _mm256_extracti128_si256(rr, 1);
            __m128i gl = (h == 0) ? _mm256_castsi256_si128(gg) : _mm256_extracti128_si256(gg, 1);
            __m128i bl = (h == 0) ? _mm256_castsi256_si128(bb) : _mm256_extracti128_si256(bb, 1);
            _mm_storeu_si128((__m128i *)(dst + h*48 +  0), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(rl, sr0), _mm_shuffle_epi8(gl, sg0)), _mm_shuffle_epi8(bl, sb0)));
            _mm_storeu_si128((__m128i *)(dst + h*48 + 16), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(rl, sr1), _mm_shuffle_epi8(gl, sg1)), _mm_shuffle_epi8(bl, sb1)));
            _mm_storeu_si128((__m128i *)(dst + h*48 + 32), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(rl, sr2), _mm_shuffle_epi8(gl, sg2)), _mm_shuffle_epi8(bl, sb2)));
        }
#else
        for (int x = 0; x < 32; x++) {
            uint8_t idx = (uint8_t)(prev[x] ^ row[x]); prev[x] = idx;
            dst[x*3+0] = pal_r[idx]; dst[x*3+1] = pal_g[idx]; dst[x*3+2] = pal_b[idx];
        }
#endif
    }
}
static int qnc_try_rgb_rowxor_mask(const uint8_t *tile, uint32_t *out_mask) {
    uint32_t mask = 1u; int cnt = 1;
    for (int y = 1; y < 32; y++) {
        if (memcmp(tile + (y - 1) * 96, tile + y * 96, 96) != 0) {
            mask |= (1u << y);
            if (++cnt > 4) return 0;
        }
    }
    *out_mask = mask;
    return cnt;
}
static size_t qnc_encode_rgb_rowxor(const uint8_t *tile, uint32_t row_mask, uint8_t *out) {
    size_t pos = 0; memcpy(out + pos, &row_mask, 4); pos += 4; uint32_t m = row_mask;
    while (m) {
        int y = qnc_ctz32(m); m &= m - 1u; const uint8_t *xrow = tile + y * 96;
        for (int c = 0; c < 3; c++) {
            out[pos++] = xrow[c]; int8_t d[31]; int max_abs = 0;
            for (int x = 0; x < 31; x++) {
                int8_t dv = (int8_t)(xrow[(x + 1) * 3 + c] - xrow[x * 3 + c]); d[x] = dv; int av = dv < 0 ? -dv : dv;
                if (av > max_abs) max_abs = av;
            }
            if (max_abs == 0) { out[pos++] = 0; }
            else if (max_abs <= 1) {
                out[pos++] = 1; uint64_t bits = 0;
                for (int x = 0; x < 31; x++) bits |= ((uint64_t)((d[x] + 1) & 3) << (2 * x));
                memcpy(out + pos, &bits, 8); pos += 8;
            } else if (max_abs <= 3) {
                out[pos++] = 2; uint64_t lo = 0, hi = 0;
                for (int x = 0; x < 21; x++) lo |= ((uint64_t)((d[x] + 3) & 7) << (3 * x));
                for (int x = 21; x < 31; x++) hi |= ((uint64_t)((d[x] + 3) & 7) << (3 * (x - 21)));
                memcpy(out + pos, &lo, 8); pos += 8; memcpy(out + pos, &hi, 4); pos += 4;
            } else if (max_abs <= 7) {
                out[pos++] = 3; uint64_t lo = 0, hi = 0;
                for (int x = 0; x < 16; x++) lo |= ((uint64_t)((d[x] + 7) & 15) << (4 * x));
                for (int x = 16; x < 31; x++) hi |= ((uint64_t)((d[x] + 7) & 15) << (4 * (x - 16)));
                memcpy(out + pos, &lo, 8); pos += 8; memcpy(out + pos, &hi, 8); pos += 8;
            } else { out[pos++] = 4; memcpy(out + pos, d, 31); pos += 31; }
        }
    }
    return pos;
}
static int qnc_decode_rgb_rowxor(const uint8_t *in, uint8_t *tile_out) {
    size_t pos = 0; uint32_t row_mask = 0; memcpy(&row_mask, in + pos, 4); pos += 4;
    if (!(row_mask & 1u)) return 0;
    for (int y = 0; y < 32; y++) {
        uint8_t *dst = tile_out + y * 96;
        if (!(row_mask & (1u << y))) { memcpy(dst, tile_out + (y - 1) * 96, 96); continue; }
        for (int c = 0; c < 3; c++) {
            uint8_t v = in[pos++]; dst[c] = v; uint8_t mode = in[pos++];
            if (mode == 0) {
                for (int x = 0; x < 31; x++) dst[(x + 1) * 3 + c] = v;
            } else if (mode == 1) {
                uint64_t bits = 0; memcpy(&bits, in + pos, 8); pos += 8;
                for (int x = 0; x < 31; x++) { v = (uint8_t)(v + (int)((bits >> (2 * x)) & 3u) - 1); dst[(x + 1) * 3 + c] = v; }
            } else if (mode == 2) {
                uint64_t lo = 0, hi = 0; memcpy(&lo, in + pos, 8); pos += 8; memcpy(&hi, in + pos, 4); pos += 4;
                for (int x = 0; x < 21; x++) { v = (uint8_t)(v + (int)((lo >> (3 * x)) & 7u) - 3); dst[(x + 1) * 3 + c] = v; }
                for (int x = 21; x < 31; x++) { v = (uint8_t)(v + (int)((hi >> (3 * (x - 21))) & 7u) - 3); dst[(x + 1) * 3 + c] = v; }
            } else if (mode == 3) {
                uint64_t lo = 0, hi = 0; memcpy(&lo, in + pos, 8); pos += 8; memcpy(&hi, in + pos, 8); pos += 8;
                for (int x = 0; x < 16; x++) { v = (uint8_t)(v + (int)((lo >> (4 * x)) & 15u) - 7); dst[(x + 1) * 3 + c] = v; }
                for (int x = 16; x < 31; x++) { v = (uint8_t)(v + (int)((hi >> (4 * (x - 16))) & 15u) - 7); dst[(x + 1) * 3 + c] = v; }
            } else {
                for (int x = 0; x < 31; x++) { v = (uint8_t)(v + (int8_t)in[pos++]); dst[(x + 1) * 3 + c] = v; }
            }
        }
    }
    return 1;
}

static inline void qnc_rwht4_1d_fwd(int32_t a, int32_t b, int32_t c, int32_t d,
                                   int32_t *o0, int32_t *o1, int32_t *o2, int32_t *o3) {
    int32_t a1 = a + d, b1 = b - c, t = (a1 - b1) >> 1; int32_t c1 = t - c, d1 = t - d;
    *o0 = a1 - c1; *o1 = d1; *o2 = b1 + d1; *o3 = c1;
}
static inline void qnc_rwht4_1d_inv(int32_t a2, int32_t d1, int32_t b2, int32_t c1,
                                   int32_t *a, int32_t *b, int32_t *c, int32_t *d) {
    uint32_t a1 = (uint32_t)a2 + (uint32_t)c1, b1 = (uint32_t)b2 - (uint32_t)d1;
    int32_t t = (int32_t)(a1 - b1) >> 1; uint32_t vc = (uint32_t)t - (uint32_t)c1, vd = (uint32_t)t - (uint32_t)d1;
    *a = (int32_t)(a1 - vd); *b = (int32_t)(b1 + vc); *c = (int32_t)vc; *d = (int32_t)vd;
}
static inline int32_t qnc_add_wrap(int32_t a, int32_t b) { return (int32_t)((uint32_t)a + (uint32_t)b); }
static inline int32_t qnc_sub_wrap(int32_t a, int32_t b) { return (int32_t)((uint32_t)a - (uint32_t)b); }
static inline int32_t qnc_pred_med4_i16_scalar(int32_t n, int32_t s, int32_t w, int32_t e) {
    int32_t mn1 = n < s ? n : s, mx1 = n < s ? s : n; int32_t mn2 = w < e ? w : e, mx2 = w < e ? e : w;
    int32_t mid1 = mn1 > mn2 ? mn1 : mn2, mid2 = mx1 < mx2 ? mx1 : mx2;
    return (mid1 + mid2 + 1) >> 1;
}
#if QUINCET_USE_AVX2
static inline __m256i qnc_pred_med4_i16(__m256i n, __m256i s, __m256i w, __m256i e) {
    __m256i mn1 = _mm256_min_epi16(n, s), mx1 = _mm256_max_epi16(n, s);
    __m256i mn2 = _mm256_min_epi16(w, e), mx2 = _mm256_max_epi16(w, e);
    __m256i mid1 = _mm256_max_epi16(mn1, mn2), mid2 = _mm256_min_epi16(mx1, mx2);
    return _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(mid1, mid2), _mm256_set1_epi16(1)), 1);
}
static inline __m128i qnc_pred_med4_i16_128(__m128i n, __m128i s, __m128i w, __m128i e) {
    __m128i mn1 = _mm_min_epi16(n, s), mx1 = _mm_max_epi16(n, s); __m128i mn2 = _mm_min_epi16(w, e), mx2 = _mm_max_epi16(w, e);
    __m128i mid1 = _mm_max_epi16(mn1, mn2), mid2 = _mm_min_epi16(mx1, mx2);
    return _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(mid1, mid2), _mm_set1_epi16(1)), 1);
}
static inline void qnc_deinterleave_32_i16(const int16_t *src, __m256i *even, __m256i *odd) {
    const __m256i shuf = _mm256_setr_epi8(
        0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15, 0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
    __m256i a = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(src +  0)), shuf);
    __m256i b = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(src + 16)), shuf);
    *even = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(a, b), 0xD8);
    *odd  = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(a, b), 0xD8);
}
static inline void qnc_interleave_32_i16(__m256i even, __m256i odd, int16_t *dst) {
    __m256i ep = _mm256_permute4x64_epi64(even, 0xD8), op = _mm256_permute4x64_epi64(odd, 0xD8);
    _mm256_storeu_si256((__m256i *)(dst +  0), _mm256_unpacklo_epi16(ep, op));
    _mm256_storeu_si256((__m256i *)(dst + 16), _mm256_unpackhi_epi16(ep, op));
}
static inline __m256i qnc_shift_r1_i16(__m256i v) {
    const __m256i shuf = _mm256_setr_epi8(0,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
                                          14,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    return _mm256_alignr_epi8(_mm256_shuffle_epi8(_mm256_permute2x128_si256(v, v, 0x11), shuf), v, 2);
}
static inline __m256i qnc_shift_l1_i16(__m256i v) {
    const __m256i shuf = _mm256_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,1,
                                          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,14,15);
    return _mm256_alignr_epi8(v, _mm256_shuffle_epi8(_mm256_permute2x128_si256(v, v, 0x00), shuf), 14);
}
static inline __m128i qnc_shift_r1_i16_128(__m128i v) {
    return _mm_shuffle_epi8(v, _mm_setr_epi8(2,3,4,5,6,7,8,9,10,11,12,13,14,15,14,15));
}
static inline __m128i qnc_shift_l1_i16_128(__m128i v) { return _mm_shuffle_epi8(v, _mm_setr_epi8(0,1,0,1,2,3,4,5,6,7,8,9,10,11,12,13)); }
static inline void qnc_pack_4x16_i16(const __m256i rows[4], int16_t *dst) {
    __m256i t0 = _mm256_unpacklo_epi64(rows[0], rows[1]), t1 = _mm256_unpackhi_epi64(rows[0], rows[1]);
    __m256i t2 = _mm256_unpacklo_epi64(rows[2], rows[3]), t3 = _mm256_unpackhi_epi64(rows[2], rows[3]);
    _mm256_storeu_si256((__m256i *)(dst +  0), _mm256_permute2x128_si256(t0, t2, 0x20));
    _mm256_storeu_si256((__m256i *)(dst + 16), _mm256_permute2x128_si256(t1, t3, 0x20));
    _mm256_storeu_si256((__m256i *)(dst + 32), _mm256_permute2x128_si256(t0, t2, 0x31));
    _mm256_storeu_si256((__m256i *)(dst + 48), _mm256_permute2x128_si256(t1, t3, 0x31));
}
static inline void qnc_unpack_4x16_i16(const int16_t *src, __m256i rows[4]) {
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(src +  0)), v1 = _mm256_loadu_si256((const __m256i *)(src + 16));
    __m256i v2 = _mm256_loadu_si256((const __m256i *)(src + 32)), v3 = _mm256_loadu_si256((const __m256i *)(src + 48));
    __m256i t0 = _mm256_unpacklo_epi64(v0, v1), t1 = _mm256_unpackhi_epi64(v0, v1);
    __m256i t2 = _mm256_unpacklo_epi64(v2, v3), t3 = _mm256_unpackhi_epi64(v2, v3);
    rows[0] = _mm256_permute2x128_si256(t0, t2, 0x20); rows[1] = _mm256_permute2x128_si256(t1, t3, 0x20);
    rows[2] = _mm256_permute2x128_si256(t0, t2, 0x31); rows[3] = _mm256_permute2x128_si256(t1, t3, 0x31);
}
static inline void qnc_pack_4x8_i16(const __m128i rows[4], int16_t *dst) {
    _mm_storeu_si128((__m128i *)(dst +  0), _mm_unpacklo_epi64(rows[0], rows[1]));
    _mm_storeu_si128((__m128i *)(dst +  8), _mm_unpacklo_epi64(rows[2], rows[3]));
    _mm_storeu_si128((__m128i *)(dst + 16), _mm_unpackhi_epi64(rows[0], rows[1]));
    _mm_storeu_si128((__m128i *)(dst + 24), _mm_unpackhi_epi64(rows[2], rows[3]));
}
static inline void qnc_unpack_4x8_i16(const int16_t *src, __m128i rows[4]) {
    __m128i b0a = _mm_loadu_si128((const __m128i *)(src +  0)), b0b = _mm_loadu_si128((const __m128i *)(src +  8));
    __m128i b1a = _mm_loadu_si128((const __m128i *)(src + 16)), b1b = _mm_loadu_si128((const __m128i *)(src + 24));
    rows[0] = _mm_unpacklo_epi64(b0a, b1a); rows[1] = _mm_unpackhi_epi64(b0a, b1a);
    rows[2] = _mm_unpacklo_epi64(b0b, b1b); rows[3] = _mm_unpackhi_epi64(b0b, b1b);
}
#elif QUINCET_USE_NEON
typedef struct { int16x8_t lo, hi; } QncI16x16;
static inline int16x8_t qnc_pred_med4_neon8(int16x8_t n, int16x8_t s, int16x8_t w, int16x8_t e) {
    int16x8_t mn1 = vminq_s16(n, s), mx1 = vmaxq_s16(n, s);
    int16x8_t mn2 = vminq_s16(w, e), mx2 = vmaxq_s16(w, e);
    int16x8_t mid1 = vmaxq_s16(mn1, mn2), mid2 = vminq_s16(mx1, mx2);
    return vrhaddq_s16(mid1, mid2);
}
static inline QncI16x16 qnc_pred_med4_neon16(QncI16x16 n, QncI16x16 s, QncI16x16 w, QncI16x16 e) {
    QncI16x16 r;
    r.lo = qnc_pred_med4_neon8(n.lo, s.lo, w.lo, e.lo);
    r.hi = qnc_pred_med4_neon8(n.hi, s.hi, w.hi, e.hi);
    return r;
}
static inline QncI16x16 qnc_sub_neon16(QncI16x16 a, QncI16x16 b) {
    QncI16x16 r = { vsubq_s16(a.lo, b.lo), vsubq_s16(a.hi, b.hi) }; return r;
}
static inline QncI16x16 qnc_add_neon16(QncI16x16 a, QncI16x16 b) {
    QncI16x16 r = { vaddq_s16(a.lo, b.lo), vaddq_s16(a.hi, b.hi) }; return r;
}
static inline QncI16x16 qnc_shift_r1_neon16(QncI16x16 v) {
    QncI16x16 r;
    r.lo = vextq_s16(v.lo, v.hi, 1);
    r.hi = vextq_s16(v.hi, vdupq_n_s16(vgetq_lane_s16(v.hi, 7)), 1);
    return r;
}
static inline QncI16x16 qnc_shift_l1_neon16(QncI16x16 v) {
    QncI16x16 r;
    r.lo = vextq_s16(vdupq_n_s16(vgetq_lane_s16(v.lo, 0)), v.lo, 7);
    r.hi = vextq_s16(v.lo, v.hi, 7);
    return r;
}
static inline int16x8_t qnc_shift_r1_neon8(int16x8_t v) {
    return vextq_s16(v, vdupq_n_s16(vgetq_lane_s16(v, 7)), 1);
}
static inline int16x8_t qnc_shift_l1_neon8(int16x8_t v) {
    return vextq_s16(vdupq_n_s16(vgetq_lane_s16(v, 0)), v, 7);
}
static inline void qnc_pack_4x16_neon(const QncI16x16 rows[4], int16_t *dst) {
    vst1_s16(dst +  0, vget_low_s16(rows[0].lo));  vst1_s16(dst +  4, vget_low_s16(rows[1].lo));
    vst1_s16(dst +  8, vget_low_s16(rows[2].lo));  vst1_s16(dst + 12, vget_low_s16(rows[3].lo));
    vst1_s16(dst + 16, vget_high_s16(rows[0].lo)); vst1_s16(dst + 20, vget_high_s16(rows[1].lo));
    vst1_s16(dst + 24, vget_high_s16(rows[2].lo)); vst1_s16(dst + 28, vget_high_s16(rows[3].lo));
    vst1_s16(dst + 32, vget_low_s16(rows[0].hi));  vst1_s16(dst + 36, vget_low_s16(rows[1].hi));
    vst1_s16(dst + 40, vget_low_s16(rows[2].hi));  vst1_s16(dst + 44, vget_low_s16(rows[3].hi));
    vst1_s16(dst + 48, vget_high_s16(rows[0].hi)); vst1_s16(dst + 52, vget_high_s16(rows[1].hi));
    vst1_s16(dst + 56, vget_high_s16(rows[2].hi)); vst1_s16(dst + 60, vget_high_s16(rows[3].hi));
}
static inline void qnc_unpack_4x16_neon(const int16_t *src, QncI16x16 rows[4]) {
    rows[0].lo = vcombine_s16(vld1_s16(src +  0), vld1_s16(src + 16));
    rows[1].lo = vcombine_s16(vld1_s16(src +  4), vld1_s16(src + 20));
    rows[2].lo = vcombine_s16(vld1_s16(src +  8), vld1_s16(src + 24));
    rows[3].lo = vcombine_s16(vld1_s16(src + 12), vld1_s16(src + 28));
    rows[0].hi = vcombine_s16(vld1_s16(src + 32), vld1_s16(src + 48));
    rows[1].hi = vcombine_s16(vld1_s16(src + 36), vld1_s16(src + 52));
    rows[2].hi = vcombine_s16(vld1_s16(src + 40), vld1_s16(src + 56));
    rows[3].hi = vcombine_s16(vld1_s16(src + 44), vld1_s16(src + 60));
}
static inline void qnc_pack_4x8_neon(const int16x8_t rows[4], int16_t *dst) {
    vst1_s16(dst +  0, vget_low_s16(rows[0]));  vst1_s16(dst +  4, vget_low_s16(rows[1]));
    vst1_s16(dst +  8, vget_low_s16(rows[2]));  vst1_s16(dst + 12, vget_low_s16(rows[3]));
    vst1_s16(dst + 16, vget_high_s16(rows[0])); vst1_s16(dst + 20, vget_high_s16(rows[1]));
    vst1_s16(dst + 24, vget_high_s16(rows[2])); vst1_s16(dst + 28, vget_high_s16(rows[3]));
}
static inline void qnc_unpack_4x8_neon(const int16_t *src, int16x8_t rows[4]) {
    rows[0] = vcombine_s16(vld1_s16(src +  0), vld1_s16(src + 16));
    rows[1] = vcombine_s16(vld1_s16(src +  4), vld1_s16(src + 20));
    rows[2] = vcombine_s16(vld1_s16(src +  8), vld1_s16(src + 24));
    rows[3] = vcombine_s16(vld1_s16(src + 12), vld1_s16(src + 28));
}
#endif
static void qnc_med4rb_3l_fwd_i16(const int16_t *src, int16_t *out, int16_t *out_dc) {
    static const uint8_t slot_map[4][4] = {{0,12,1,5},{13,15,7,10},{2,8,3,6},{4,11,9,14}};
    int16_t ev8[8][4], od8[8][4];
#if QUINCET_USE_AVX2
    __m256i ev[32], od[32];
    for (int r = 0; r < 32; r++) qnc_deinterleave_32_i16(src + r * 32, &ev[r], &od[r]);
    for (int by = 0; by < 8; by++) {
        __m256i blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            if ((r & 1) == 0) blk[dr] = _mm256_sub_epi16(od[r], qnc_pred_med4_i16(od[ru], od[rd], ev[r], qnc_shift_r1_i16(ev[r])));
            else              blk[dr] = _mm256_sub_epi16(ev[r], qnc_pred_med4_i16(ev[ru], ev[rd], qnc_shift_l1_i16(od[r]), od[r]));
        }
        qnc_pack_4x16_i16(blk, out + 512 + by * 64);
    }
    for (int by = 0; by < 4; by++) {
        __m256i blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 15 ? 2 * rr + 2 : 2 * rr;
            blk[dr] = _mm256_sub_epi16(od[2 * rr + 1], qnc_pred_med4_i16(ev[ru], qnc_shift_r1_i16(ev[rd]), qnc_shift_r1_i16(ev[ru]), ev[rd]));
        }
        qnc_pack_4x16_i16(blk, out + 256 + by * 64);
    }
    const __m256i shuf16 = _mm256_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15, 0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15);
    __m128i ev16[16], od16[16];
    for (int r = 0; r < 16; r++) {
        __m256i s = _mm256_shuffle_epi8(ev[2 * r], shuf16);
        ev16[r] = _mm_unpacklo_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        od16[r] = _mm_unpackhi_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    }
    for (int by = 0; by < 4; by++) {
        __m128i blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            if ((r & 1) == 0) blk[dr] = _mm_sub_epi16(od16[r], qnc_pred_med4_i16_128(od16[ru], od16[rd], ev16[r], qnc_shift_r1_i16_128(ev16[r])));
            else              blk[dr] = _mm_sub_epi16(ev16[r], qnc_pred_med4_i16_128(ev16[ru], ev16[rd], qnc_shift_l1_i16_128(od16[r]), od16[r]));
        }
        qnc_pack_4x8_i16(blk, out + 128 + by * 32);
    }
    for (int by = 0; by < 2; by++) {
        __m128i blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 7 ? 2 * rr + 2 : 2 * rr;
            int16_t row8[8]; _mm_storeu_si128((__m128i *)row8, ev16[ru]);
            for (int c = 0; c < 4; c++) { ev8[rr][c] = row8[2 * c]; od8[rr][c] = row8[2 * c + 1]; }
            blk[dr] = _mm_sub_epi16(od16[2 * rr + 1], qnc_pred_med4_i16_128(ev16[ru], qnc_shift_r1_i16_128(ev16[rd]), qnc_shift_r1_i16_128(ev16[ru]), ev16[rd]));
        }
        qnc_pack_4x8_i16(blk, out + 64 + by * 32);
    }
#elif QUINCET_USE_NEON
    QncI16x16 ev[32], od[32];
    for (int r = 0; r < 32; r++) {
        int16x8x2_t p0 = vld2q_s16(src + r * 32);
        int16x8x2_t p1 = vld2q_s16(src + r * 32 + 16);
        ev[r].lo = p0.val[0]; ev[r].hi = p1.val[0];
        od[r].lo = p0.val[1]; od[r].hi = p1.val[1];
    }
    for (int by = 0; by < 8; by++) {
        QncI16x16 blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            if ((r & 1) == 0) blk[dr] = qnc_sub_neon16(od[r], qnc_pred_med4_neon16(od[ru], od[rd], ev[r], qnc_shift_r1_neon16(ev[r])));
            else              blk[dr] = qnc_sub_neon16(ev[r], qnc_pred_med4_neon16(ev[ru], ev[rd], qnc_shift_l1_neon16(od[r]), od[r]));
        }
        qnc_pack_4x16_neon(blk, out + 512 + by * 64);
    }
    for (int by = 0; by < 4; by++) {
        QncI16x16 blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 15 ? 2 * rr + 2 : 2 * rr;
            blk[dr] = qnc_sub_neon16(od[2 * rr + 1], qnc_pred_med4_neon16(ev[ru], qnc_shift_r1_neon16(ev[rd]), qnc_shift_r1_neon16(ev[ru]), ev[rd]));
        }
        qnc_pack_4x16_neon(blk, out + 256 + by * 64);
    }
    int16x8_t ev16[16], od16[16];
    for (int r = 0; r < 16; r++) {
        ev16[r] = vuzp1q_s16(ev[2 * r].lo, ev[2 * r].hi);
        od16[r] = vuzp2q_s16(ev[2 * r].lo, ev[2 * r].hi);
    }
    for (int by = 0; by < 4; by++) {
        int16x8_t blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            if ((r & 1) == 0) blk[dr] = vsubq_s16(od16[r], qnc_pred_med4_neon8(od16[ru], od16[rd], ev16[r], qnc_shift_r1_neon8(ev16[r])));
            else              blk[dr] = vsubq_s16(ev16[r], qnc_pred_med4_neon8(ev16[ru], ev16[rd], qnc_shift_l1_neon8(od16[r]), od16[r]));
        }
        qnc_pack_4x8_neon(blk, out + 128 + by * 32);
    }
    for (int by = 0; by < 2; by++) {
        int16x8_t blk[4];
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 7 ? 2 * rr + 2 : 2 * rr;
            int16_t row8[8]; vst1q_s16(row8, ev16[ru]);
            for (int c = 0; c < 4; c++) { ev8[rr][c] = row8[2 * c]; od8[rr][c] = row8[2 * c + 1]; }
            blk[dr] = vsubq_s16(od16[2 * rr + 1], qnc_pred_med4_neon8(ev16[ru], qnc_shift_r1_neon8(ev16[rd]), qnc_shift_r1_neon8(ev16[ru]), ev16[rd]));
        }
        qnc_pack_4x8_neon(blk, out + 64 + by * 32);
    }
#else
    int16_t ev[32][16], od[32][16];
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < 16; c++) { ev[r][c] = src[r * 32 + 2 * c]; od[r][c] = src[r * 32 + 2 * c + 1]; }
    for (int by = 0; by < 8; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            for (int c = 0; c < 16; c++) {
                int16_t d;
                if ((r & 1) == 0) d = (int16_t)(od[r][c] - qnc_pred_med4_i16_scalar(od[ru][c], od[rd][c], ev[r][c], ev[r][c < 15 ? c + 1 : 15]));
                else              d = (int16_t)(ev[r][c] - qnc_pred_med4_i16_scalar(ev[ru][c], ev[rd][c], od[r][c > 0 ? c - 1 : 0], od[r][c]));
                out[512 + by * 64 + (c >> 2) * 16 + dr * 4 + (c & 3)] = d;
            }
        }
    }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 15 ? 2 * rr + 2 : 2 * rr;
            for (int c = 0; c < 16; c++) {
                int cn = c < 15 ? c + 1 : 15;
                int16_t d = (int16_t)(od[2 * rr + 1][c] - qnc_pred_med4_i16_scalar(ev[ru][c], ev[rd][cn], ev[ru][cn], ev[rd][c]));
                out[256 + by * 64 + (c >> 2) * 16 + dr * 4 + (c & 3)] = d;
            }
        }
    }
    int16_t ev16[16][8], od16[16][8];
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 8; c++) { ev16[r][c] = ev[2 * r][2 * c]; od16[r][c] = ev[2 * r][2 * c + 1]; }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            for (int c = 0; c < 8; c++) {
                int16_t d;
                if ((r & 1) == 0) d = (int16_t)(od16[r][c] - qnc_pred_med4_i16_scalar(od16[ru][c], od16[rd][c], ev16[r][c], ev16[r][c < 7 ? c + 1 : 7]));
                else              d = (int16_t)(ev16[r][c] - qnc_pred_med4_i16_scalar(ev16[ru][c], ev16[rd][c], od16[r][c > 0 ? c - 1 : 0], od16[r][c]));
                out[128 + by * 32 + (c >> 2) * 16 + dr * 4 + (c & 3)] = d;
            }
        }
    }
    for (int by = 0; by < 2; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 7 ? 2 * rr + 2 : 2 * rr;
            for (int c = 0; c < 4; c++) { ev8[rr][c] = ev16[ru][2 * c]; od8[rr][c] = ev16[ru][2 * c + 1]; }
            for (int c = 0; c < 8; c++) {
                int cn = c < 7 ? c + 1 : 7;
                int16_t d = (int16_t)(od16[2 * rr + 1][c] - qnc_pred_med4_i16_scalar(ev16[ru][c], ev16[rd][cn], ev16[ru][cn], ev16[rd][c]));
                out[64 + by * 32 + (c >> 2) * 16 + dr * 4 + (c & 3)] = d;
            }
        }
    }
#endif
    for (int r = 0; r < 8; r++) {
        int ru = r > 0 ? r - 1 : 1, rd = r < 7 ? r + 1 : 6; int16_t *dst = out + 32 + r * 4;
        if ((r & 1) == 0) {
            for (int c = 0; c < 4; c++) dst[c] = (int16_t)(od8[r][c] - qnc_pred_med4_i16_scalar(od8[ru][c], od8[rd][c], ev8[r][c], ev8[r][c < 3 ? c + 1 : 3]));
        } else {
            for (int c = 0; c < 4; c++) dst[c] = (int16_t)(ev8[r][c] - qnc_pred_med4_i16_scalar(ev8[ru][c], ev8[rd][c], od8[r][c > 0 ? c - 1 : 0], od8[r][c]));
        }
    }
    for (int rr = 0; rr < 4; rr++) {
        int ru = 2 * rr, rd = rr < 3 ? 2 * rr + 2 : 2 * rr; int16_t *dst = out + 16 + rr * 4;
        for (int c = 0; c < 4; c++) {
            int cn = c < 3 ? c + 1 : 3;
            dst[c] = (int16_t)(od8[2 * rr + 1][c] - qnc_pred_med4_i16_scalar(ev8[ru][c], ev8[rd][cn], ev8[ru][cn], ev8[rd][c]));
        }
    }
    int32_t vt[4][4], ht[4][4];
    for (int c = 0; c < 4; c++) qnc_rwht4_1d_fwd(ev8[0][c], ev8[2][c], ev8[4][c], ev8[6][c], &vt[0][c], &vt[1][c], &vt[2][c], &vt[3][c]);
    for (int u = 0; u < 4; u++) qnc_rwht4_1d_fwd(vt[u][0], vt[u][1], vt[u][2], vt[u][3], &ht[u][0], &ht[u][1], &ht[u][2], &ht[u][3]);
    *out_dc = (int16_t)ht[0][0]; out[0] = 0;
    for (int u = 0; u < 4; u++)
        for (int v = 0; v < 4; v++) if (u || v) out[slot_map[v][u]] = (int16_t)ht[u][v];
}
static void qnc_med4rb_3l_inv_i16(const int16_t *in, int16_t dc, int16_t *dst) {
    static const uint8_t slot_map[4][4] = {{0,12,1,5},{13,15,7,10},{2,8,3,6},{4,11,9,14}};
    int32_t ht[4][4], vt[4][4]; ht[0][0] = dc;
    for (int u = 0; u < 4; u++)
        for (int v = 0; v < 4; v++) if (u || v) ht[u][v] = in[slot_map[v][u]];
    for (int u = 0; u < 4; u++) qnc_rwht4_1d_inv(ht[u][0], ht[u][1], ht[u][2], ht[u][3], &vt[u][0], &vt[u][1], &vt[u][2], &vt[u][3]);
    int16_t ev8[8][4], od8[8][4];
    for (int c = 0; c < 4; c++) {
        int32_t a, b, cc, d; qnc_rwht4_1d_inv(vt[0][c], vt[1][c], vt[2][c], vt[3][c], &a, &b, &cc, &d);
        ev8[0][c] = (int16_t)a; ev8[2][c] = (int16_t)b; ev8[4][c] = (int16_t)cc; ev8[6][c] = (int16_t)d;
    }
    for (int rr = 0; rr < 4; rr++) {
        int ru = 2 * rr, rd = rr < 3 ? 2 * rr + 2 : 2 * rr; const int16_t *s = in + 16 + rr * 4;
        for (int c = 0; c < 4; c++) {
            int cn = c < 3 ? c + 1 : 3;
            od8[2 * rr + 1][c] = (int16_t)(s[c] + qnc_pred_med4_i16_scalar(ev8[ru][c], ev8[rd][cn], ev8[ru][cn], ev8[rd][c]));
        }
    }
    for (int r = 0; r < 8; r++) {
        int ru = r > 0 ? r - 1 : 1, rd = r < 7 ? r + 1 : 6; const int16_t *s = in + 32 + r * 4;
        if ((r & 1) == 0) {
            for (int c = 0; c < 4; c++) od8[r][c] = (int16_t)(s[c] + qnc_pred_med4_i16_scalar(od8[ru][c], od8[rd][c], ev8[r][c], ev8[r][c < 3 ? c + 1 : 3]));
        } else {
            for (int c = 0; c < 4; c++) ev8[r][c] = (int16_t)(s[c] + qnc_pred_med4_i16_scalar(ev8[ru][c], ev8[rd][c], od8[r][c > 0 ? c - 1 : 0], od8[r][c]));
        }
    }
#if QUINCET_USE_AVX2
    __m128i ev16[16], od16[16];
    for (int rr = 0; rr < 8; rr++) {
        int16_t row8[8];
        for (int c = 0; c < 4; c++) { row8[2 * c] = ev8[rr][c]; row8[2 * c + 1] = od8[rr][c]; }
        ev16[2 * rr] = _mm_loadu_si128((const __m128i *)row8);
    }
    for (int by = 0; by < 2; by++) {
        __m128i blk[4]; qnc_unpack_4x8_i16(in + 64 + by * 32, blk);
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 7 ? 2 * rr + 2 : 2 * rr;
            od16[2 * rr + 1] = _mm_add_epi16(blk[dr], qnc_pred_med4_i16_128(ev16[ru], qnc_shift_r1_i16_128(ev16[rd]), qnc_shift_r1_i16_128(ev16[ru]), ev16[rd]));
        }
    }
    for (int by = 0; by < 4; by++) {
        __m128i blk[4]; qnc_unpack_4x8_i16(in + 128 + by * 32, blk);
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            if ((r & 1) == 0) od16[r] = _mm_add_epi16(blk[dr], qnc_pred_med4_i16_128(od16[ru], od16[rd], ev16[r], qnc_shift_r1_i16_128(ev16[r])));
            else              ev16[r] = _mm_add_epi16(blk[dr], qnc_pred_med4_i16_128(ev16[ru], ev16[rd], qnc_shift_l1_i16_128(od16[r]), od16[r]));
        }
    }
    __m256i ev[32], od[32];
    for (int r = 0; r < 16; r++) {
        ev[2 * r] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(ev16[r], od16[r])), _mm_unpackhi_epi16(ev16[r], od16[r]), 1);
    }
    for (int by = 0; by < 4; by++) {
        __m256i blk[4]; qnc_unpack_4x16_i16(in + 256 + by * 64, blk);
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 15 ? 2 * rr + 2 : 2 * rr;
            od[2 * rr + 1] = _mm256_add_epi16(blk[dr], qnc_pred_med4_i16(ev[ru], qnc_shift_r1_i16(ev[rd]), qnc_shift_r1_i16(ev[ru]), ev[rd]));
        }
    }
    for (int by = 0; by < 8; by++) {
        __m256i blk[4]; qnc_unpack_4x16_i16(in + 512 + by * 64, blk);
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            if ((r & 1) == 0) od[r] = _mm256_add_epi16(blk[dr], qnc_pred_med4_i16(od[ru], od[rd], ev[r], qnc_shift_r1_i16(ev[r])));
            else              ev[r] = _mm256_add_epi16(blk[dr], qnc_pred_med4_i16(ev[ru], ev[rd], qnc_shift_l1_i16(od[r]), od[r]));
        }
    }
    for (int r = 0; r < 32; r++) qnc_interleave_32_i16(ev[r], od[r], dst + r * 32);
#elif QUINCET_USE_NEON
    int16x8_t ev16[16], od16[16];
    for (int rr = 0; rr < 8; rr++) {
        int16_t row8[8];
        for (int c = 0; c < 4; c++) { row8[2 * c] = ev8[rr][c]; row8[2 * c + 1] = od8[rr][c]; }
        ev16[2 * rr] = vld1q_s16(row8);
    }
    for (int by = 0; by < 2; by++) {
        int16x8_t blk[4]; qnc_unpack_4x8_neon(in + 64 + by * 32, blk);
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 7 ? 2 * rr + 2 : 2 * rr;
            od16[2 * rr + 1] = vaddq_s16(blk[dr], qnc_pred_med4_neon8(ev16[ru], qnc_shift_r1_neon8(ev16[rd]), qnc_shift_r1_neon8(ev16[ru]), ev16[rd]));
        }
    }
    for (int by = 0; by < 4; by++) {
        int16x8_t blk[4]; qnc_unpack_4x8_neon(in + 128 + by * 32, blk);
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            if ((r & 1) == 0) od16[r] = vaddq_s16(blk[dr], qnc_pred_med4_neon8(od16[ru], od16[rd], ev16[r], qnc_shift_r1_neon8(ev16[r])));
            else              ev16[r] = vaddq_s16(blk[dr], qnc_pred_med4_neon8(ev16[ru], ev16[rd], qnc_shift_l1_neon8(od16[r]), od16[r]));
        }
    }
    QncI16x16 ev[32], od[32];
    for (int r = 0; r < 16; r++) {
        ev[2 * r].lo = vzip1q_s16(ev16[r], od16[r]);
        ev[2 * r].hi = vzip2q_s16(ev16[r], od16[r]);
    }
    for (int by = 0; by < 4; by++) {
        QncI16x16 blk[4]; qnc_unpack_4x16_neon(in + 256 + by * 64, blk);
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 15 ? 2 * rr + 2 : 2 * rr;
            od[2 * rr + 1] = qnc_add_neon16(blk[dr], qnc_pred_med4_neon16(ev[ru], qnc_shift_r1_neon16(ev[rd]), qnc_shift_r1_neon16(ev[ru]), ev[rd]));
        }
    }
    for (int by = 0; by < 8; by++) {
        QncI16x16 blk[4]; qnc_unpack_4x16_neon(in + 512 + by * 64, blk);
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            if ((r & 1) == 0) od[r] = qnc_add_neon16(blk[dr], qnc_pred_med4_neon16(od[ru], od[rd], ev[r], qnc_shift_r1_neon16(ev[r])));
            else              ev[r] = qnc_add_neon16(blk[dr], qnc_pred_med4_neon16(ev[ru], ev[rd], qnc_shift_l1_neon16(od[r]), od[r]));
        }
    }
    for (int r = 0; r < 32; r++) {
        int16x8x2_t p0 = {{ ev[r].lo, od[r].lo }};
        int16x8x2_t p1 = {{ ev[r].hi, od[r].hi }};
        vst2q_s16(dst + r * 32, p0);
        vst2q_s16(dst + r * 32 + 16, p1);
    }
#else
    int16_t ev16[16][8], od16[16][8];
    for (int rr = 0; rr < 8; rr++)
        for (int c = 0; c < 4; c++) { ev16[2 * rr][2 * c] = ev8[rr][c]; ev16[2 * rr][2 * c + 1] = od8[rr][c]; }
    for (int by = 0; by < 2; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 7 ? 2 * rr + 2 : 2 * rr;
            for (int c = 0; c < 8; c++) {
                int cn = c < 7 ? c + 1 : 7; int16_t d = in[64 + by * 32 + (c >> 2) * 16 + dr * 4 + (c & 3)];
                od16[2 * rr + 1][c] = (int16_t)(d + qnc_pred_med4_i16_scalar(ev16[ru][c], ev16[rd][cn], ev16[ru][cn], ev16[rd][c]));
            }
        }
    }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            for (int c = 0; c < 8; c++) {
                int16_t d = in[128 + by * 32 + (c >> 2) * 16 + dr * 4 + (c & 3)];
                if ((r & 1) == 0) od16[r][c] = (int16_t)(d + qnc_pred_med4_i16_scalar(od16[ru][c], od16[rd][c], ev16[r][c], ev16[r][c < 7 ? c + 1 : 7]));
                else              ev16[r][c] = (int16_t)(d + qnc_pred_med4_i16_scalar(ev16[ru][c], ev16[rd][c], od16[r][c > 0 ? c - 1 : 0], od16[r][c]));
            }
        }
    }
    int16_t ev[32][16], od[32][16];
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 8; c++) { ev[2 * r][2 * c] = ev16[r][c]; ev[2 * r][2 * c + 1] = od16[r][c]; }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr, ru = 2 * rr, rd = rr < 15 ? 2 * rr + 2 : 2 * rr;
            for (int c = 0; c < 16; c++) {
                int cn = c < 15 ? c + 1 : 15; int16_t d = in[256 + by * 64 + (c >> 2) * 16 + dr * 4 + (c & 3)];
                od[2 * rr + 1][c] = (int16_t)(d + qnc_pred_med4_i16_scalar(ev[ru][c], ev[rd][cn], ev[ru][cn], ev[rd][c]));
            }
        }
    }
    for (int by = 0; by < 8; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            for (int c = 0; c < 16; c++) {
                int16_t d = in[512 + by * 64 + (c >> 2) * 16 + dr * 4 + (c & 3)];
                if ((r & 1) == 0) od[r][c] = (int16_t)(d + qnc_pred_med4_i16_scalar(od[ru][c], od[rd][c], ev[r][c], ev[r][c < 15 ? c + 1 : 15]));
                else              ev[r][c] = (int16_t)(d + qnc_pred_med4_i16_scalar(ev[ru][c], ev[rd][c], od[r][c > 0 ? c - 1 : 0], od[r][c]));
            }
        }
    }
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < 16; c++) { dst[r * 32 + 2 * c] = ev[r][c]; dst[r * 32 + 2 * c + 1] = od[r][c]; }
#endif
}

static inline int32_t qnc_pred_med4_i32_scalar(int32_t n, int32_t s, int32_t w, int32_t e) {
    int32_t mn1 = n < s ? n : s, mx1 = n > s ? n : s; int32_t mn2 = w < e ? w : e, mx2 = w > e ? w : e;
    int32_t mid1 = mn1 > mn2 ? mn1 : mn2, mid2 = mx1 < mx2 ? mx1 : mx2;
    return qnc_add_wrap(qnc_add_wrap(mid1, mid2), 1) >> 1;
}
static inline int32_t qnc_abs_wrap(int32_t v) { return v < 0 ? qnc_sub_wrap(0, v) : v; }
static inline int32_t qnc_pred_cubic_i32_scalar(int32_t n2, int32_t n, int32_t s, int32_t s2,
                                               int32_t w2, int32_t w, int32_t e, int32_t e2) {
    int32_t sum_in  = qnc_add_wrap(qnc_add_wrap(w, e), qnc_add_wrap(n, s));
    int32_t sum_out = qnc_add_wrap(qnc_add_wrap(w2, e2), qnc_add_wrap(n2, s2));
    int32_t corr = qnc_abs_wrap(qnc_sub_wrap(sum_in, sum_out));
    int32_t dh = qnc_abs_wrap(qnc_sub_wrap(w, e));
    int32_t dv = qnc_abs_wrap(qnc_sub_wrap(n, s));
    if (corr > qnc_add_wrap((int32_t)((uint32_t)qnc_add_wrap(dh, dv) * 2u), 384)) return qnc_pred_med4_i32_scalar(n, s, w, e);
    return qnc_add_wrap(qnc_sub_wrap((int32_t)((uint32_t)sum_in * 9u), sum_out), 16) >> 5;
}
#if QUINCET_USE_AVX2
static inline __m256i qnc_pred_med4_i32_avx2(__m256i n, __m256i s, __m256i w, __m256i e) {
    __m256i mn1 = _mm256_min_epi32(n, s), mx1 = _mm256_max_epi32(n, s);
    __m256i mn2 = _mm256_min_epi32(w, e), mx2 = _mm256_max_epi32(w, e);
    return _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_max_epi32(mn1, mn2), _mm256_min_epi32(mx1, mx2)), _mm256_set1_epi32(1)), 1);
}
static inline __m256i qnc_pred_cubic_i32_avx2(__m256i n2, __m256i n, __m256i s, __m256i s2,
                                             __m256i w2, __m256i w, __m256i e, __m256i e2) {
    __m256i sum_in  = _mm256_add_epi32(_mm256_add_epi32(w, e), _mm256_add_epi32(n, s));
    __m256i sum_out = _mm256_add_epi32(_mm256_add_epi32(w2, e2), _mm256_add_epi32(n2, s2));
    __m256i pc = _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(sum_in, 3), sum_in), sum_out), _mm256_set1_epi32(16)), 5);
    __m256i corr = _mm256_abs_epi32(_mm256_sub_epi32(sum_in, sum_out));
    __m256i grad = _mm256_add_epi32(_mm256_abs_epi32(_mm256_sub_epi32(w, e)), _mm256_abs_epi32(_mm256_sub_epi32(n, s)));
    __m256i bad  = _mm256_cmpgt_epi32(corr, _mm256_add_epi32(_mm256_slli_epi32(grad, 1), _mm256_set1_epi32(384)));
    if (_mm256_testz_si256(bad, bad)) return pc;
    return _mm256_blendv_epi8(pc, qnc_pred_med4_i32_avx2(n, s, w, e), bad);
}
static inline void qnc_deinterleave_16_i32(const int32_t *src, __m256i *even, __m256i *odd) {
    const __m256i pe = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    __m256i ap = _mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i *)(src + 0)), pe);
    __m256i bp = _mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i *)(src + 8)), pe);
    *even = _mm256_permute2x128_si256(ap, bp, 0x20); *odd  = _mm256_permute2x128_si256(ap, bp, 0x31);
}
static inline void qnc_interleave_16_i32(__m256i even, __m256i odd, int32_t *dst) {
    __m256i lo = _mm256_unpacklo_epi32(even, odd), hi = _mm256_unpackhi_epi32(even, odd);
    _mm256_storeu_si256((__m256i *)(dst + 0), _mm256_permute2x128_si256(lo, hi, 0x20));
    _mm256_storeu_si256((__m256i *)(dst + 8), _mm256_permute2x128_si256(lo, hi, 0x31));
}
#endif
static inline void qnc_cubic_row_i32(const int32_t *n2, const int32_t *n, const int32_t *s, const int32_t *s2,
                                    const int32_t *w2, const int32_t *w, const int32_t *e, const int32_t *e2,
                                    const int32_t *src, int32_t *dst, int count, int is_inv) {
#if QUINCET_USE_AVX2
    for (int i = 0; i < count; i += 8) {
        __m256i pr = qnc_pred_cubic_i32_avx2(
            _mm256_loadu_si256((const __m256i *)(n2 + i)), _mm256_loadu_si256((const __m256i *)(n + i)),
            _mm256_loadu_si256((const __m256i *)(s  + i)), _mm256_loadu_si256((const __m256i *)(s2 + i)),
            _mm256_loadu_si256((const __m256i *)(w2 + i)), _mm256_loadu_si256((const __m256i *)(w + i)),
            _mm256_loadu_si256((const __m256i *)(e  + i)), _mm256_loadu_si256((const __m256i *)(e2 + i)));
        __m256i sv = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_storeu_si256((__m256i *)(dst + i), is_inv ? _mm256_add_epi32(sv, pr) : _mm256_sub_epi32(sv, pr));
    }
#else
    for (int i = 0; i < count; i++) {
        int32_t pr = qnc_pred_cubic_i32_scalar(n2[i], n[i], s[i], s2[i], w2[i], w[i], e[i], e2[i]);
        dst[i] = is_inv ? qnc_add_wrap(src[i], pr) : qnc_sub_wrap(src[i], pr);
    }
#endif
}
static void qnc_cubicrb_3l_fwd_i32(const int32_t *src, int32_t *out) {
    static const uint8_t slot_map[4][4] = {{0,12,1,5},{13,15,7,10},{2,8,3,6},{4,11,9,14}};
    int32_t ev[32][20], od[32][20], ev2[16][12], od2[16][12], ev8[8][4], od8[8][4];
    for (int r = 0; r < 32; r++) {
#if QUINCET_USE_AVX2
        __m256i e0, o0, e1, o1; qnc_deinterleave_16_i32(src + r * 32 +  0, &e0, &o0);
        qnc_deinterleave_16_i32(src + r * 32 + 16, &e1, &o1);
        _mm256_storeu_si256((__m256i *)&ev[r][2], e0); _mm256_storeu_si256((__m256i *)&ev[r][10], e1);
        _mm256_storeu_si256((__m256i *)&od[r][2], o0); _mm256_storeu_si256((__m256i *)&od[r][10], o1);
#else
        for (int c = 0; c < 16; c++) { ev[r][2 + c] = src[r * 32 + 2 * c]; od[r][2 + c] = src[r * 32 + 2 * c + 1]; }
#endif
        ev[r][0] = ev[r][1] = ev[r][2]; ev[r][18] = ev[r][19] = ev[r][17];
        od[r][0] = od[r][1] = od[r][2]; od[r][18] = od[r][19] = od[r][17];
    }
    int32_t tmp[16];
    for (int by = 0; by < 8; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30;
            if ((r & 1) == 0) {
                int ru2 = r >= 3 ? r - 3 : 1, rd2 = r <= 28 ? r + 3 : 31;
                qnc_cubic_row_i32(&od[ru2][2], &od[ru][2], &od[rd][2], &od[rd2][2],
                                 &ev[r][1], &ev[r][2], &ev[r][3], &ev[r][4], &od[r][2], tmp, 16, 0);
            } else {
                int ru2 = r >= 3 ? r - 3 : 0, rd2 = r <= 28 ? r + 3 : 30;
                qnc_cubic_row_i32(&ev[ru2][2], &ev[ru][2], &ev[rd][2], &ev[rd2][2],
                                 &od[r][0], &od[r][1], &od[r][2], &od[r][3], &ev[r][2], tmp, 16, 0);
            }
            int32_t *base = out + 512 + by * 64 + dr * 4;
            for (int k = 0; k < 4; k++) memcpy(base + k * 16, tmp + k * 4, 16);
        }
    }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr;
            for (int c = 0; c < 8; c++) { ev2[rr][2 + c] = ev[2 * rr][2 + 2 * c]; od2[rr][2 + c] = ev[2 * rr][2 + 2 * c + 1]; }
            ev2[rr][0] = ev2[rr][1] = ev2[rr][2]; ev2[rr][10] = ev2[rr][11] = ev2[rr][9];
            od2[rr][0] = od2[rr][1] = od2[rr][2]; od2[rr][10] = od2[rr][11] = od2[rr][9];
            int r0 = 2 * rr, r1 = rr < 15 ? 2 * rr + 2 : 2 * rr, rm1 = rr > 0 ? 2 * rr - 2 : 0, r2 = rr < 14 ? 2 * rr + 4 : 30;
            qnc_cubic_row_i32(&ev[rm1][1], &ev[r0][2], &ev[r1][3], &ev[r2][4],
                             &ev[rm1][4], &ev[r0][3], &ev[r1][2], &ev[r2][1], &od[2 * rr + 1][2], tmp, 16, 0);
            int32_t *base = out + 256 + by * 64 + dr * 4;
            for (int k = 0; k < 4; k++) memcpy(base + k * 16, tmp + k * 4, 16);
        }
    }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14;
            if ((r & 1) == 0) {
                int ru2 = r >= 3 ? r - 3 : 1, rd2 = r <= 12 ? r + 3 : 15;
                qnc_cubic_row_i32(&od2[ru2][2], &od2[ru][2], &od2[rd][2], &od2[rd2][2],
                                 &ev2[r][1], &ev2[r][2], &ev2[r][3], &ev2[r][4], &od2[r][2], tmp, 8, 0);
            } else {
                int ru2 = r >= 3 ? r - 3 : 0, rd2 = r <= 12 ? r + 3 : 14;
                qnc_cubic_row_i32(&ev2[ru2][2], &ev2[ru][2], &ev2[rd][2], &ev2[rd2][2],
                                 &od2[r][0], &od2[r][1], &od2[r][2], &od2[r][3], &ev2[r][2], tmp, 8, 0);
            }
            int32_t *base = out + 128 + by * 32 + dr * 4; memcpy(base +  0, tmp + 0, 16); memcpy(base + 16, tmp + 4, 16);
        }
    }
    for (int by = 0; by < 2; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr;
            for (int c = 0; c < 4; c++) { ev8[rr][c] = ev2[2 * rr][2 + 2 * c]; od8[rr][c] = ev2[2 * rr][2 + 2 * c + 1]; }
            int r0 = 2 * rr, r1 = rr < 7 ? 2 * rr + 2 : 2 * rr, rm1 = rr > 0 ? 2 * rr - 2 : 0, r2 = rr < 6 ? 2 * rr + 4 : 14;
            qnc_cubic_row_i32(&ev2[rm1][1], &ev2[r0][2], &ev2[r1][3], &ev2[r2][4],
                             &ev2[rm1][4], &ev2[r0][3], &ev2[r1][2], &ev2[r2][1], &od2[2 * rr + 1][2], tmp, 8, 0);
            int32_t *base = out + 64 + by * 32 + dr * 4; memcpy(base +  0, tmp + 0, 16); memcpy(base + 16, tmp + 4, 16);
        }
    }
    for (int r = 0; r < 8; r++) {
        int ru = r > 0 ? r - 1 : 1, rd = r < 7 ? r + 1 : 6; int32_t *dst = out + 32 + r * 4;
        if ((r & 1) == 0) {
            int ru2 = r >= 3 ? r - 3 : 1, rd2 = r <= 4 ? r + 3 : 7;
            for (int c = 0; c < 4; c++)
                dst[c] = od8[r][c] - qnc_pred_cubic_i32_scalar(od8[ru2][c], od8[ru][c], od8[rd][c], od8[rd2][c],
                                                              ev8[r][c > 0 ? c - 1 : 0], ev8[r][c], ev8[r][c < 3 ? c + 1 : 3], ev8[r][c < 2 ? c + 2 : 3]);
        } else {
            int ru2 = r >= 3 ? r - 3 : 0, rd2 = r <= 4 ? r + 3 : 6;
            for (int c = 0; c < 4; c++)
                dst[c] = ev8[r][c] - qnc_pred_cubic_i32_scalar(ev8[ru2][c], ev8[ru][c], ev8[rd][c], ev8[rd2][c],
                                                              od8[r][c >= 2 ? c - 2 : 0], od8[r][c > 0 ? c - 1 : 0], od8[r][c], od8[r][c < 3 ? c + 1 : 3]);
        }
    }
    for (int rr = 0; rr < 4; rr++) {
        int r0 = 2 * rr, r1 = rr < 3 ? 2 * rr + 2 : 2 * rr, rm1 = rr > 0 ? 2 * rr - 2 : 0, r2 = rr < 2 ? 2 * rr + 4 : 6;
        int32_t *dst = out + 16 + rr * 4;
        for (int c = 0; c < 4; c++) {
            int cm1 = c > 0 ? c - 1 : 0, cp1 = c < 3 ? c + 1 : 3, cp2 = c < 2 ? c + 2 : 3;
            dst[c] = od8[2 * rr + 1][c] - qnc_pred_cubic_i32_scalar(ev8[rm1][cm1], ev8[r0][c], ev8[r1][cp1], ev8[r2][cp2],
                                                                   ev8[rm1][cp2], ev8[r0][cp1], ev8[r1][c], ev8[r2][cm1]);
        }
    }
    int32_t vt[4][4], ht[4][4];
    for (int c = 0; c < 4; c++) qnc_rwht4_1d_fwd(ev8[0][c], ev8[2][c], ev8[4][c], ev8[6][c], &vt[0][c], &vt[1][c], &vt[2][c], &vt[3][c]);
    for (int u = 0; u < 4; u++) qnc_rwht4_1d_fwd(vt[u][0], vt[u][1], vt[u][2], vt[u][3], &ht[u][0], &ht[u][1], &ht[u][2], &ht[u][3]);
    out[0] = ht[0][0];
    for (int u = 0; u < 4; u++)
        for (int v = 0; v < 4; v++) if (u || v) out[slot_map[v][u]] = ht[u][v];
}
static void qnc_cubicrb_3l_inv_i32(const int32_t *in, int32_t *dst) {
    static const uint8_t slot_map[4][4] = {{0,12,1,5},{13,15,7,10},{2,8,3,6},{4,11,9,14}};
    int32_t ht[4][4], vt[4][4], ev8[8][4] = {{0}}, od8[8][4] = {{0}};
    ht[0][0] = in[0];
    for (int u = 0; u < 4; u++)
        for (int v = 0; v < 4; v++) if (u || v) ht[u][v] = in[slot_map[v][u]];
    for (int u = 0; u < 4; u++) qnc_rwht4_1d_inv(ht[u][0], ht[u][1], ht[u][2], ht[u][3], &vt[u][0], &vt[u][1], &vt[u][2], &vt[u][3]);
    for (int c = 0; c < 4; c++) qnc_rwht4_1d_inv(vt[0][c], vt[1][c], vt[2][c], vt[3][c], &ev8[0][c], &ev8[2][c], &ev8[4][c], &ev8[6][c]);
    for (int rr = 0; rr < 4; rr++) {
        int r0 = 2 * rr, r1 = rr < 3 ? 2 * rr + 2 : 2 * rr, rm1 = rr > 0 ? 2 * rr - 2 : 0, r2 = rr < 2 ? 2 * rr + 4 : 6;
        const int32_t *s = in + 16 + rr * 4;
        for (int c = 0; c < 4; c++) {
            int cm1 = c > 0 ? c - 1 : 0, cp1 = c < 3 ? c + 1 : 3, cp2 = c < 2 ? c + 2 : 3;
            od8[2 * rr + 1][c] = qnc_add_wrap(s[c], qnc_pred_cubic_i32_scalar(ev8[rm1][cm1], ev8[r0][c], ev8[r1][cp1], ev8[r2][cp2],
                                                                             ev8[rm1][cp2], ev8[r0][cp1], ev8[r1][c], ev8[r2][cm1]));
        }
    }
    for (int r = 0; r < 8; r++) {
        int ru = r > 0 ? r - 1 : 1, rd = r < 7 ? r + 1 : 6; const int32_t *s = in + 32 + r * 4;
        if ((r & 1) == 0) {
            int ru2 = r >= 3 ? r - 3 : 1, rd2 = r <= 4 ? r + 3 : 7;
            for (int c = 0; c < 4; c++)
                od8[r][c] = qnc_add_wrap(s[c], qnc_pred_cubic_i32_scalar(od8[ru2][c], od8[ru][c], od8[rd][c], od8[rd2][c],
                                                                        ev8[r][c > 0 ? c - 1 : 0], ev8[r][c], ev8[r][c < 3 ? c + 1 : 3], ev8[r][c < 2 ? c + 2 : 3]));
        } else {
            int ru2 = r >= 3 ? r - 3 : 0, rd2 = r <= 4 ? r + 3 : 6;
            for (int c = 0; c < 4; c++)
                ev8[r][c] = qnc_add_wrap(s[c], qnc_pred_cubic_i32_scalar(ev8[ru2][c], ev8[ru][c], ev8[rd][c], ev8[rd2][c],
                                                                        od8[r][c >= 2 ? c - 2 : 0], od8[r][c > 0 ? c - 1 : 0], od8[r][c], od8[r][c < 3 ? c + 1 : 3]));
        }
    }
    int32_t ev2[16][12], od2[16][12], tmp[16];
    for (int rr = 0; rr < 8; rr++) {
        for (int c = 0; c < 4; c++) { ev2[2 * rr][2 + 2 * c] = ev8[rr][c]; ev2[2 * rr][2 + 2 * c + 1] = od8[rr][c]; }
        ev2[2 * rr][0] = ev2[2 * rr][1] = ev2[2 * rr][2]; ev2[2 * rr][10] = ev2[2 * rr][11] = ev2[2 * rr][9];
    }
    for (int by = 0; by < 2; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr;
            int r0 = 2 * rr, r1 = rr < 7 ? 2 * rr + 2 : 2 * rr, rm1 = rr > 0 ? 2 * rr - 2 : 0, r2 = rr < 6 ? 2 * rr + 4 : 14;
            const int32_t *base = in + 64 + by * 32 + dr * 4; memcpy(tmp + 0, base + 0, 16); memcpy(tmp + 4, base + 16, 16);
            qnc_cubic_row_i32(&ev2[rm1][1], &ev2[r0][2], &ev2[r1][3], &ev2[r2][4],
                             &ev2[rm1][4], &ev2[r0][3], &ev2[r1][2], &ev2[r2][1], tmp, &od2[2 * rr + 1][2], 8, 1);
            od2[2 * rr + 1][0] = od2[2 * rr + 1][1] = od2[2 * rr + 1][2];
            od2[2 * rr + 1][10] = od2[2 * rr + 1][11] = od2[2 * rr + 1][9];
        }
    }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 15 ? r + 1 : 14; const int32_t *base = in + 128 + by * 32 + dr * 4;
            memcpy(tmp + 0, base + 0, 16); memcpy(tmp + 4, base + 16, 16);
            if ((r & 1) == 0) {
                int ru2 = r >= 3 ? r - 3 : 1, rd2 = r <= 12 ? r + 3 : 15;
                qnc_cubic_row_i32(&od2[ru2][2], &od2[ru][2], &od2[rd][2], &od2[rd2][2],
                                 &ev2[r][1], &ev2[r][2], &ev2[r][3], &ev2[r][4], tmp, &od2[r][2], 8, 1);
                od2[r][0] = od2[r][1] = od2[r][2]; od2[r][10] = od2[r][11] = od2[r][9];
            } else {
                int ru2 = r >= 3 ? r - 3 : 0, rd2 = r <= 12 ? r + 3 : 14;
                qnc_cubic_row_i32(&ev2[ru2][2], &ev2[ru][2], &ev2[rd][2], &ev2[rd2][2],
                                 &od2[r][0], &od2[r][1], &od2[r][2], &od2[r][3], tmp, &ev2[r][2], 8, 1);
                ev2[r][0] = ev2[r][1] = ev2[r][2]; ev2[r][10] = ev2[r][11] = ev2[r][9];
            }
        }
    }
    int32_t ev[32][20], od[32][20];
    for (int rr = 0; rr < 16; rr++) {
        for (int c = 0; c < 8; c++) { ev[2 * rr][2 + 2 * c] = ev2[rr][2 + c]; ev[2 * rr][2 + 2 * c + 1] = od2[rr][2 + c]; }
        ev[2 * rr][0] = ev[2 * rr][1] = ev[2 * rr][2]; ev[2 * rr][18] = ev[2 * rr][19] = ev[2 * rr][17];
    }
    for (int by = 0; by < 4; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int rr = by * 4 + dr;
            int r0 = 2 * rr, r1 = rr < 15 ? 2 * rr + 2 : 2 * rr, rm1 = rr > 0 ? 2 * rr - 2 : 0, r2 = rr < 14 ? 2 * rr + 4 : 30;
            const int32_t *base = in + 256 + by * 64 + dr * 4;
            for (int k = 0; k < 4; k++) memcpy(tmp + k * 4, base + k * 16, 16);
            qnc_cubic_row_i32(&ev[rm1][1], &ev[r0][2], &ev[r1][3], &ev[r2][4],
                             &ev[rm1][4], &ev[r0][3], &ev[r1][2], &ev[r2][1], tmp, &od[2 * rr + 1][2], 16, 1);
            od[2 * rr + 1][0] = od[2 * rr + 1][1] = od[2 * rr + 1][2]; od[2 * rr + 1][18] = od[2 * rr + 1][19] = od[2 * rr + 1][17];
        }
    }
    for (int by = 0; by < 8; by++) {
        for (int dr = 0; dr < 4; dr++) {
            int r = by * 4 + dr, ru = r > 0 ? r - 1 : 1, rd = r < 31 ? r + 1 : 30; const int32_t *base = in + 512 + by * 64 + dr * 4;
            for (int k = 0; k < 4; k++) memcpy(tmp + k * 4, base + k * 16, 16);
            int32_t out_row[16];
            if ((r & 1) == 0) {
                int ru2 = r >= 3 ? r - 3 : 1, rd2 = r <= 28 ? r + 3 : 31;
                qnc_cubic_row_i32(&od[ru2][2], &od[ru][2], &od[rd][2], &od[rd2][2],
                                 &ev[r][1], &ev[r][2], &ev[r][3], &ev[r][4], tmp, out_row, 16, 1);
#if QUINCET_USE_AVX2
                qnc_interleave_16_i32(_mm256_loadu_si256((const __m256i *)&ev[r][2]), _mm256_loadu_si256((const __m256i *)(out_row + 0)), dst + r * 32 +  0);
                qnc_interleave_16_i32(_mm256_loadu_si256((const __m256i *)&ev[r][10]), _mm256_loadu_si256((const __m256i *)(out_row + 8)), dst + r * 32 + 16);
#else
                for (int c = 0; c < 16; c++) { dst[r * 32 + 2 * c] = ev[r][2 + c]; dst[r * 32 + 2 * c + 1] = out_row[c]; }
#endif
            } else {
                int ru2 = r >= 3 ? r - 3 : 0, rd2 = r <= 28 ? r + 3 : 30;
                qnc_cubic_row_i32(&ev[ru2][2], &ev[ru][2], &ev[rd][2], &ev[rd2][2],
                                 &od[r][0], &od[r][1], &od[r][2], &od[r][3], tmp, out_row, 16, 1);
#if QUINCET_USE_AVX2
                qnc_interleave_16_i32(_mm256_loadu_si256((const __m256i *)(out_row + 0)), _mm256_loadu_si256((const __m256i *)&od[r][2]), dst + r * 32 +  0);
                qnc_interleave_16_i32(_mm256_loadu_si256((const __m256i *)(out_row + 8)), _mm256_loadu_si256((const __m256i *)&od[r][10]), dst + r * 32 + 16);
#else
                for (int c = 0; c < 16; c++) { dst[r * 32 + 2 * c] = out_row[c]; dst[r * 32 + 2 * c + 1] = od[r][2 + c]; }
#endif
            }
        }
    }
}

#define QNC_SPLIT_THRESH 3
#define QNC_SHIFT_MAX 14u
#define QNC_CLEN_MAX (16u * 4u * 2u * QNC_SHIFT_MAX)
static inline int qnc_choose_shift_16(uint32_t sum_abs, int nnz, int max_shift) {
    if (nnz <= 6) return 0;
    uint32_t scaled = (sum_abs * 5u) >> 6;
    if (scaled < 1u) return 0;
    int s = 31 - qnc_clz32(scaled) + 1;
    return (s > max_shift) ? max_shift : s;
}
static inline int qnc_choose_shift_64(uint32_t sum_abs, int nnz, int max_shift) {
    if (nnz <= 24) return 0;
    uint32_t scaled = (sum_abs * 5u) >> 8;
    if (scaled < 1u) return 0;
    int s = 31 - qnc_clz32(scaled) + 1;
    return (s > max_shift) ? max_shift : s;
}
static inline void qnc_bw_put_submask64(QncBitWriter *bw, uint64_t packed, int M_parent, int M_child) {
    if (M_parent <= 1) return;
    if (M_parent <= 5) { qnc_bw_put(bw, packed, M_parent); return; }
    int pos_bits = 32 - qnc_clz32((uint32_t)(M_parent - 1)); int raw_cost = 1 + M_parent;
    if (M_parent >= 8) {
        int n_chunks = (M_parent + 7) >> 3, comb_cost = 2;
        for (int c = 0; c < n_chunks; c++) comb_cost += g_qnc_comb_sp_cost[(packed >> (c * 8)) & 0xFFu];
        int sp2_cost = (M_child >= 1 && M_child <= 4) ? (2 + 2 + M_child * pos_bits) : 9999;
        if (sp2_cost <= comb_cost && sp2_cost < raw_cost) {
            qnc_bw_put(bw, 1u, 2); qnc_bw_put(bw, (uint64_t)(M_child - 1), 2); uint64_t t = packed;
            while (t) { qnc_bw_put(bw, (uint64_t)qnc_ctz64(t), pos_bits); t &= t - 1ULL; }
            return;
        }
        if (comb_cost + 2 < raw_cost) {
            qnc_bw_put(bw, 3u, 2);
            for (int c = 0; c < n_chunks; c++) qnc_bw_put_comb8_sp(bw, (uint8_t)((packed >> (c * 8)) & 0xFFu));
            return;
        }
        qnc_bw_put(bw, 0u, 1);
        if (M_parent <= 32) { qnc_bw_put(bw, packed, M_parent); }
        else { qnc_bw_put(bw, packed & 0xFFFFFFFFULL, 32); qnc_bw_put(bw, packed >> 32, M_parent - 32); }
        return;
    }
    int sparse_cost = 1 + 2 + M_child * pos_bits;
    if (M_child >= 1 && M_child <= 4 && sparse_cost < raw_cost) {
        qnc_bw_put(bw, 1u, 1); qnc_bw_put(bw, (uint64_t)(M_child - 1), 2); uint64_t t = packed;
        while (t) { qnc_bw_put(bw, (uint64_t)qnc_ctz64(t), pos_bits); t &= t - 1ULL; }
    } else {
        qnc_bw_put(bw, 0u, 1); qnc_bw_put(bw, packed, M_parent);
    }
}
static inline uint64_t qnc_br_get_submask64(QncBitReader *br, int M_parent) {
    if (M_parent <= 1) return (uint64_t)M_parent;
    if (M_parent <= 5) return qnc_br_get(br, M_parent);
    uint64_t pk = qnc_br_peek(br);
    if ((pk & 1ULL) == 0ULL) {
        br->bitpos += 1;
        if (M_parent <= 32) { br->bitpos += (size_t)M_parent; return qnc_bzhi_u64(pk >> 1, (unsigned)M_parent); }
        uint64_t lo = (pk >> 1) & 0xFFFFFFFFULL; br->bitpos += 32;
        return lo | (qnc_br_get(br, M_parent - 32) << 32);
    }
    if (M_parent >= 8 && (pk & 2ULL)) {
        int n_chunks = (M_parent + 7) >> 3; uint64_t res = 0ULL;
        if (M_parent <= 56) {
            uint64_t b = pk >> 2; int used = 2;
            for (int c = 0; c < n_chunks; c++) {
                uint16_t e = g_qnc_comb_sp_dec[b & 4095u]; int len = e >> 8;
                res |= ((uint64_t)(e & 0xFFu) << (c * 8)); b >>= len; used += len;
            }
            br->bitpos += (size_t)used; return res;
        }
        br->bitpos += 2;
        for (int c = 0; c < n_chunks; c++) res |= ((uint64_t)qnc_br_get_comb8_sp(br) << (c * 8));
        return res;
    }
    int shift0 = (M_parent >= 8) ? 2 : 1;
    int pos_bits = 32 - qnc_clz32((uint32_t)(M_parent - 1));
    int M_child = (int)((pk >> shift0) & 3ULL) + 1;
    uint64_t b = pk >> (shift0 + 2), res = 0ULL;
    for (int k = 0; k < M_child; k++) { res |= (1ULL << qnc_bzhi_u64(b, (unsigned)pos_bits)); b >>= pos_bits; }
    br->bitpos += (size_t)(shift0 + 2 + M_child * pos_bits);
    return res;
}
static inline void qnc_pack_coset_16_u16(const uint16_t *r_u, int s, uint8_t *out) {
    if (s == 0) return;
#if QUINCET_USE_AVX2
    __m256i vr = _mm256_loadu_si256((const __m256i *)r_u);
    if (s == 1) { uint16_t m16 = (uint16_t)qnc_pext_u32((uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(vr, 15)), 0xAAAAAAAAu); memcpy(out, &m16, 2); return; }
    if (s == 2) {
        __m128i b16 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vr, _mm256_setzero_si256()), 0xD8));
        __m128i p4  = _mm_madd_epi16(_mm_maddubs_epi16(b16, _mm_set1_epi16(0x0401)), _mm_set1_epi32(0x00100001));
        uint32_t w  = (uint32_t)_mm_cvtsi128_si32(_mm_shuffle_epi8(p4, _mm_setr_epi8(0,4,8,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1)));
        memcpy(out, &w, 4); return;
    }
    if (s == 4) {
        __m128i b16 = _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vr, _mm256_setzero_si256()), 0xD8));
        _mm_storel_epi64((__m128i *)out, _mm_packus_epi16(_mm_maddubs_epi16(b16, _mm_set1_epi16(0x1001)), _mm_setzero_si128())); return;
    }
    if (s == 8) { _mm_storeu_si128((__m128i *)out, _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi16(vr, _mm256_setzero_si256()), 0xD8))); return; }
#endif
    if (s == 1) { uint16_t m = 0; for (int i = 0; i < 16; i++) m |= (uint16_t)(r_u[i] << i); memcpy(out, &m, 2); return; }
    if (s == 2) { uint32_t w = 0; for (int i = 0; i < 16; i++) w |= ((uint32_t)r_u[i] << (2*i)); memcpy(out, &w, 4); return; }
    if (s == 3) { uint64_t w = 0; for (int i = 0; i < 16; i++) w |= ((uint64_t)r_u[i] << (3*i)); memcpy(out, &w, 6); return; }
    if (s == 4) { uint64_t w = 0; for (int i = 0; i < 16; i++) w |= ((uint64_t)r_u[i] << (4*i)); memcpy(out, &w, 8); return; }
    if (s == 8) { for (int i = 0; i < 16; i++) out[i] = (uint8_t)r_u[i]; return; }
    uint64_t acc = 0; int bits = 0; size_t pos = 0;
    for (int i = 0; i < 16; i++) {
        uint64_t v = r_u[i];
        if (bits + s >= 64) {
            int lo = 64 - bits; acc |= (v << bits); memcpy(out + pos, &acc, 8); pos += 8;
            acc = (lo < 64) ? (v >> lo) : 0; bits = s - lo;
        } else { acc |= (v << bits); bits += s; }
    }
    if (bits > 0) memcpy(out + pos, &acc, (size_t)((bits + 7) >> 3));
}
#if QUINCET_USE_AVX2
static inline __m256i qnc_unpack_coset_16_avx2(const uint8_t *in, int s) {
    if (s == 1) {
        uint16_t m16; memcpy(&m16, in, 2);
        const __m256i bm = _mm256_setr_epi16(1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,-32768);
        return _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((int16_t)m16), bm), bm), _mm256_set1_epi16(1));
    }
    if (s == 2) {
        uint32_t w; memcpy(&w, in, 4); const __m256i sh = _mm256_setr_epi32(0,2,4,6,8,10,12,14), mk = _mm256_set1_epi32(3);
        return _mm256_permute4x64_epi64(_mm256_packus_epi32(
            _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w), sh), mk),
            _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)(w >> 16)), sh), mk)), 0xD8);
    }
    if (s == 3) {
        uint64_t w = 0; memcpy(&w, in, 6); const __m256i sh = _mm256_setr_epi32(0,3,6,9,12,15,18,21), mk = _mm256_set1_epi32(7);
        return _mm256_permute4x64_epi64(_mm256_packus_epi32(
            _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)(uint32_t)w), sh), mk),
            _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)(uint32_t)(w >> 24)), sh), mk)), 0xD8);
    }
    if (s == 4) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)in), m4 = _mm_set1_epi8(0x0F);
        return _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(_mm_and_si128(b8, m4), _mm_and_si128(_mm_srli_epi16(b8, 4), m4)));
    }
    if (s == 5 || s == 6 || s == 7) {
        uint64_t w0, w1; memcpy(&w0, in, 8); memcpy(&w1, in + (2 * s - 8), 8); uint32_t q0 = (uint32_t)w0, q1, q2, q3;
        if (s == 5)      { q1 = (uint32_t)(w0 >> 20); q2 = (uint32_t)(w1 >> 24); q3 = (uint32_t)(w1 >> 44); }
        else if (s == 6) { q1 = (uint32_t)(w0 >> 24); q2 = (uint32_t)(w1 >> 16); q3 = (uint32_t)(w1 >> 40); }
        else             { q1 = (uint32_t)(w0 >> 28); q2 = (uint32_t)(w1 >>  8); q3 = (uint32_t)(w1 >> 36); }
        __m256i sh = _mm256_setr_epi32(0, s, 2*s, 3*s, 0, s, 2*s, 3*s), mk = _mm256_set1_epi32((1 << s) - 1);
        __m256i v01 = _mm256_setr_epi32((int)q0,(int)q0,(int)q0,(int)q0,(int)q1,(int)q1,(int)q1,(int)q1);
        __m256i v23 = _mm256_setr_epi32((int)q2,(int)q2,(int)q2,(int)q2,(int)q3,(int)q3,(int)q3,(int)q3);
        return _mm256_permute4x64_epi64(_mm256_packus_epi32(
            _mm256_and_si256(_mm256_srlv_epi32(v01, sh), mk), _mm256_and_si256(_mm256_srlv_epi32(v23, sh), mk)), 0xD8);
    }
    if (s == 8) return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)in));
    uint16_t r_u[16]; uint64_t mask = (1ULL << s) - 1ULL;
    for (int i = 0; i < 16; i++) { int bp = i * s; uint64_t w; memcpy(&w, in + (bp >> 3), 8); r_u[i] = (uint16_t)((w >> (bp & 7)) & mask); }
    return _mm256_loadu_si256((const __m256i *)r_u);
}
#endif
static inline void qnc_unpack_coset_16_u16_scalar(const uint8_t *in, int s, uint16_t r_u[16]) {
    if (s == 1) { uint16_t m; memcpy(&m, in, 2); for (int i = 0; i < 16; i++) r_u[i] = (uint16_t)((m >> i) & 1u); return; }
    if (s == 2) { uint32_t w; memcpy(&w, in, 4); for (int i = 0; i < 16; i++) r_u[i] = (uint16_t)((w >> (2*i)) & 3u); return; }
    if (s == 3) { uint64_t w = 0; memcpy(&w, in, 6); for (int i = 0; i < 16; i++) r_u[i] = (uint16_t)((w >> (3*i)) & 7u); return; }
    if (s == 4) { uint64_t w; memcpy(&w, in, 8); for (int i = 0; i < 16; i++) r_u[i] = (uint16_t)((w >> (4*i)) & 15u); return; }
    if (s == 8) { for (int i = 0; i < 16; i++) r_u[i] = in[i]; return; } uint64_t mask = (1ULL << s) - 1ULL;
    for (int i = 0; i < 16; i++) { int bp = i * s; uint64_t w; memcpy(&w, in + (bp >> 3), 8); r_u[i] = (uint16_t)((w >> (bp & 7)) & mask); }
}
static inline void qnc_encode_q64_bits(uint64_t mask0, uint64_t sign64, uint64_t mask_ge2,
                                      const uint32_t qa[64], int is_i32, QncBitWriter *bw) {
    int M0 = qnc_popcnt64(mask0);
    if (M0 == 0) { qnc_bw_put(bw, 0x1u, 2); return; } int sp_cost = 0, dn_cost = 0;
    for (int b = 0; b < 8; b++) {
        uint8_t mb = (uint8_t)((mask0 >> (b * 8)) & 0xFFu); sp_cost += g_qnc_comb_sp_cost[mb]; dn_cost += g_qnc_comb_dn_cost[mb];
    }
    int use_dense = (dn_cost < sp_cost) ? 1 : 0; int best_cost = use_dense ? dn_cost : sp_cost;
    if (best_cost + 3 < 65) {
        qnc_bw_put(bw, 0x3u, 2); qnc_bw_put(bw, (uint64_t)use_dense, 1);
        if (use_dense) { for (int b = 0; b < 8; b++) qnc_bw_put_comb8_dn(bw, (uint8_t)((mask0 >> (b * 8)) & 0xFFu)); }
        else           { for (int b = 0; b < 8; b++) qnc_bw_put_comb8_sp(bw, (uint8_t)((mask0 >> (b * 8)) & 0xFFu)); }
    } else { qnc_bw_put(bw, 0x0u, 1); qnc_bw_put(bw, mask0 & 0xFFFFFFFFULL, 32); qnc_bw_put(bw, mask0 >> 32, 32); }
    uint64_t ps = qnc_pext_u64(sign64, mask0);
    if (M0 <= 32) { qnc_bw_put(bw, ps, M0); }
    else { qnc_bw_put(bw, ps & 0xFFFFFFFFULL, 32); qnc_bw_put(bw, ps >> 32, M0 - 32); }
    if (mask_ge2 == 0ULL) { qnc_bw_put(bw, 0x1u, 2); }
    else {
        uint64_t m3 = 0ULL, m4 = 0ULL, m5 = 0ULL, tm = mask_ge2;
        while (tm) { int i = qnc_ctz64(tm); uint32_t v = qa[i]; if (v >= 3u) { m3 |= (1ULL << i); if (v >= 4u) { m4 |= (1ULL << i); if (v >= 5u) m5 |= (1ULL << i); } } tm &= tm - 1ULL; }
        int n_layers = (m3 == 0ULL) ? 0 : (m4 == 0ULL) ? 1 : (m5 == 0ULL) ? 2 : 3;
        if (n_layers == 0)      qnc_bw_put(bw, 0x0u, 1);
        else if (n_layers == 1) qnc_bw_put(bw, 0x3u, 3);
        else if (n_layers == 2) qnc_bw_put(bw, 0x7u, 4);
        else                    qnc_bw_put(bw, 0xFu, 4);
        int M1 = qnc_popcnt64(mask_ge2); qnc_bw_put_submask64(bw, qnc_pext_u64(mask_ge2, mask0), M0, M1);
        if (n_layers >= 1) {
            int M2 = qnc_popcnt64(m3); qnc_bw_put_submask64(bw, qnc_pext_u64(m3, mask_ge2), M1, M2);
            if (n_layers >= 2) {
                int M3 = qnc_popcnt64(m4); qnc_bw_put_submask64(bw, qnc_pext_u64(m4, m3), M2, M3);
                if (n_layers == 3) {
                    int M4 = qnc_popcnt64(m5); qnc_bw_put_submask64(bw, qnc_pext_u64(m5, m4), M3, M4);
                    uint32_t rem_e[64] = {0}, E_rem = 0u; uint64_t t5 = m5; int k = 0;
                    while (t5) { int i = qnc_ctz64(t5); uint32_t ev = qa[i] - 5u; rem_e[k++] = ev; E_rem += ev; t5 &= t5 - 1ULL; }
                    if (E_rem < 16u)       { qnc_bw_put(bw, 0u, 1); qnc_bw_put(bw, E_rem, 4); }
                    else if (E_rem < 256u) { qnc_bw_put(bw, 1u, 1); qnc_bw_put(bw, 0u, 1); qnc_bw_put(bw, E_rem, 8); }
                    else                   { qnc_bw_put(bw, 1u, 1); qnc_bw_put(bw, 1u, 1); qnc_bw_put(bw, E_rem, is_i32 ? 20 : 16); }
                    qnc_dyadic_comp_enc(bw, rem_e, M4, E_rem);
                }
            }
        }
    }
}
typedef struct {
    uint64_t mask0, sign64, m2, m3, m4, m5; int      is_ternary; uint32_t rem_e[64];
} RpQ64Decoded;
static inline void qnc_write_eff_s(QncBitWriter *bw, const uint32_t sa[4], const int nz[4],
                                  uint32_t sa_tot, int nz_tot, int max_shift, int *s_prev, int eff_s[4]) {
    int s64 = qnc_choose_shift_64(sa_tot, nz_tot, max_shift), s4[4], diff_sum = 0;
    for (int g = 0; g < 4; g++) {
        s4[g] = (nz[g] > 0) ? qnc_choose_shift_16(sa[g], nz[g], max_shift) : 0; int d = s4[g] - s64; diff_sum += (d < 0 ? -d : d);
    }
    int split_s = (diff_sum >= QNC_SPLIT_THRESH);
    if (!split_s) {
        qnc_bw_put(bw, 0u, 1); qnc_bw_put_delta_s(bw, s64, *s_prev); *s_prev = s64; eff_s[0] = eff_s[1] = eff_s[2] = eff_s[3] = s64;
    } else {
        qnc_bw_put(bw, 1u, 1);
        for (int g = 0; g < 4; g++) { qnc_bw_put_delta_s(bw, s4[g], *s_prev); *s_prev = s4[g]; eff_s[g] = s4[g]; }
    }
}
static inline void qnc_read_eff_s(QncBitReader *br, int *s_prev, int eff_s[4]) {
    if (qnc_br_get(br, 1) == 0u) { int s = qnc_br_get_delta_s(br, *s_prev); *s_prev = s; eff_s[0]=eff_s[1]=eff_s[2]=eff_s[3]=s; }
    else { for (int g = 0; g < 4; g++) { int s = qnc_br_get_delta_s(br, *s_prev); *s_prev = s; eff_s[g] = s; } }
}
#if !QUINCET_USE_AVX2
static inline void qnc_q64_to_i32_scalar(const RpQ64Decoded *dq, int32_t q[64]) {
    memset(q, 0, 64 * sizeof(int32_t));
    uint64_t tm = dq->mask0; while (tm) { int i = qnc_ctz64(tm); q[i] = 1; tm &= tm - 1ULL; }
    if (!dq->is_ternary) {
        tm = dq->m2; while (tm) { int i = qnc_ctz64(tm); q[i] = 2; tm &= tm - 1ULL; }
        tm = dq->m3; while (tm) { int i = qnc_ctz64(tm); q[i] = 3; tm &= tm - 1ULL; }
        tm = dq->m4; while (tm) { int i = qnc_ctz64(tm); q[i] = 4; tm &= tm - 1ULL; }
        tm = dq->m5; int k5 = 0; while (tm) { int i = qnc_ctz64(tm); q[i] = (int32_t)(5u + dq->rem_e[k5++]); tm &= tm - 1ULL; }
    }
    tm = dq->sign64; while (tm) { int i = qnc_ctz64(tm); q[i] = -q[i]; tm &= tm - 1ULL; }
}
#endif
static inline int qnc_decode_q64_masks(QncBitReader *br, int is_i32, RpQ64Decoded *d) {
    uint64_t pk = qnc_br_peek(br), mask0 = 0ULL;
    if ((pk & 1ULL) == 0ULL) {
        br->bitpos += 1; mask0 = qnc_br_get(br, 32) | (qnc_br_get(br, 32) << 32);
    } else if ((pk & 3ULL) == 1ULL) {
        br->bitpos += 2;
        return 0;
    } else {
        int use_dense = (int)((pk >> 2) & 1ULL); br->bitpos += 3;
        if (use_dense) { for (int b = 0; b < 8; b++) mask0 |= ((uint64_t)qnc_br_get_comb8_dn(br) << (b * 8)); }
        else           { for (int b = 0; b < 8; b++) mask0 |= ((uint64_t)qnc_br_get_comb8_sp(br) << (b * 8)); }
    }
    int M0 = qnc_popcnt64(mask0);
    uint64_t ps = (M0 <= 32) ? qnc_br_get(br, M0) : (qnc_br_get(br, 32) | (qnc_br_get(br, M0 - 32) << 32));
    int8_t mqe = g_qnc_maxq_lut[qnc_br_peek(br) & 15u]; br->bitpos += (size_t)(mqe & 15); int n_layers = mqe >> 4;
    d->mask0 = mask0; d->sign64 = qnc_pdep_u64(ps, mask0); d->is_ternary = (n_layers < 0); d->m2 = d->m3 = d->m4 = d->m5 = 0ULL;
    if (n_layers >= 0) {
        d->m2 = qnc_pdep_u64(qnc_br_get_submask64(br, M0), mask0);
        if (n_layers >= 1) {
            int M1 = qnc_popcnt64(d->m2); d->m3 = qnc_pdep_u64(qnc_br_get_submask64(br, M1), d->m2);
            if (n_layers >= 2) {
                int M2 = qnc_popcnt64(d->m3); d->m4 = qnc_pdep_u64(qnc_br_get_submask64(br, M2), d->m3);
                if (n_layers == 3) {
                    int M3 = qnc_popcnt64(d->m4); d->m5 = qnc_pdep_u64(qnc_br_get_submask64(br, M3), d->m4); int M4 = qnc_popcnt64(d->m5);
                    uint32_t E_rem = (qnc_br_get(br, 1) == 0u) ? (uint32_t)qnc_br_get(br, 4)
                                   : (qnc_br_get(br, 1) == 0u) ? (uint32_t)qnc_br_get(br, 8)
                                   : (uint32_t)qnc_br_get(br, is_i32 ? 20 : 16);
                    qnc_dyadic_comp_dec(br, d->rem_e, M4, E_rem);
                }
            }
        }
    }
    return 1;
}
#if QUINCET_USE_AVX2
static inline __m256i qnc_mask16_to_epi16(uint16_t m) {
    const __m256i bm = _mm256_setr_epi16(1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,-32768);
    return _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((int16_t)m), bm), bm), _mm256_set1_epi16(1));
}
static inline __m256i qnc_q16_from_masks_avx2(uint16_t m0, uint16_t sg, uint16_t m2, uint16_t m3, uint16_t m4) {
    __m256i vq = qnc_mask16_to_epi16(m0);
    if (m2) {
        vq = _mm256_add_epi16(vq, qnc_mask16_to_epi16(m2));
        if (m3) { vq = _mm256_add_epi16(vq, qnc_mask16_to_epi16(m3)); if (m4) vq = _mm256_add_epi16(vq, qnc_mask16_to_epi16(m4)); }
    }
    const __m256i bm = _mm256_setr_epi16(1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,-32768);
    __m256i sm = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((int16_t)sg), bm), bm);
    return _mm256_sub_epi16(_mm256_xor_si256(vq, sm), sm);
}
#endif
static size_t qnc_encode_plane_i16(const int16_t *coeffs, int16_t dc, int max_shift, uint8_t *out) {
    size_t pos = 0; memcpy(out + pos, &dc, 2); pos += 2; uint16_t active_mask = 0u;
    uint8_t coset_buf[2048], bit_buf[2048]; size_t coset_pos = 0; QncBitWriter bw; qnc_bw_init(&bw, bit_buf); int s_prev = 0;
    for (int b = 0; b < 16; b++) {
        const int16_t *blk = coeffs + b * 64; uint32_t sa[4], sa_tot = 0u; int nz[4], nz_tot = 0;
        for (int g = 0; g < 4; g++) {
            const int16_t *x = blk + g * 16;
#if QUINCET_USE_AVX2
            __m256i va = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i *)x));
            nz[g] = qnc_popcnt32((uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(va, _mm256_setzero_si256()))) >> 1;
            sa[g] = (nz[g] > 0) ? (uint32_t)qnc_hsum_epi32(_mm256_madd_epi16(va, _mm256_set1_epi16(1))) : 0u;
#else
            uint32_t ssum = 0u; int n = 0;
            for (int i = 0; i < 16; i++) { int32_t v = x[i]; if (v) { n++; ssum += (uint32_t)(v < 0 ? -v : v); } }
            nz[g] = n; sa[g] = ssum;
#endif
            sa_tot += sa[g]; nz_tot += nz[g];
        }
        if (nz_tot == 0) continue;
        active_mask |= (uint16_t)(1u << b); int s64 = qnc_choose_shift_64(sa_tot, nz_tot, max_shift); int s4[4], diff_sum = 0;
        for (int g = 0; g < 4; g++) {
            s4[g] = (nz[g] > 0) ? qnc_choose_shift_16(sa[g], nz[g], max_shift) : 0; int d = s4[g] - s64; diff_sum += (d < 0 ? -d : d);
        }
        int split_s = (diff_sum >= QNC_SPLIT_THRESH); int eff_s[4];
        if (!split_s) {
            qnc_bw_put(&bw, 0u, 1); qnc_bw_put_delta_s(&bw, s64, s_prev); s_prev = s64; eff_s[0] = eff_s[1] = eff_s[2] = eff_s[3] = s64;
        } else {
            qnc_bw_put(&bw, 1u, 1);
            for (int g = 0; g < 4; g++) { qnc_bw_put_delta_s(&bw, s4[g], s_prev); s_prev = s4[g]; eff_s[g] = s4[g]; }
        }
        uint64_t mask0 = 0ULL, sign64 = 0ULL, mask_ge2 = 0ULL; uint32_t qa[64];
        for (int g = 0; g < 4; g++) {
            int s = eff_s[g]; const int16_t *x = blk + g * 16; uint16_t r_u[16];
#if QUINCET_USE_AVX2
            __m256i vx = _mm256_loadu_si256((const __m256i *)x), vq;
            if (s == 0) { vq = vx; }
            else {
                __m256i vsh = _mm256_add_epi16(vx, _mm256_set1_epi16((int16_t)(1 << (s - 1)))); vq = _mm256_srai_epi16(vsh, s);
                _mm256_storeu_si256((__m256i *)r_u, _mm256_and_si256(vsh, _mm256_set1_epi16((int16_t)((1 << s) - 1))));
                qnc_pack_coset_16_u16(r_u, s, coset_buf + coset_pos); coset_pos += (size_t)(2 * s);
            }
            __m256i va = _mm256_abs_epi16(vq);
            uint32_t m0 = qnc_pext_u32((uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(va, _mm256_setzero_si256())), 0xAAAAAAAAu);
            uint32_t sg = qnc_pext_u32((uint32_t)_mm256_movemask_epi8(vq), 0xAAAAAAAAu);
            uint32_t m2 = qnc_pext_u32((uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(va, _mm256_set1_epi16(1))), 0xAAAAAAAAu);
            mask0 |= ((uint64_t)m0 << (g * 16)); sign64 |= ((uint64_t)sg << (g * 16)); mask_ge2 |= ((uint64_t)m2 << (g * 16));
            if (m2) { int16_t qt[16]; _mm256_storeu_si256((__m256i *)qt, va); for (int i = 0; i < 16; i++) qa[g * 16 + i] = (uint32_t)qt[i]; }
#else
            int16_t half = (s > 0) ? (int16_t)(1 << (s - 1)) : 0, rmask = (s > 0) ? (int16_t)((1 << s) - 1) : 0;
            uint32_t m0 = 0u, sg = 0u, m2 = 0u;
            for (int i = 0; i < 16; i++) {
                int16_t q;
                if (s == 0) { q = x[i]; }
                else { int16_t sh = (int16_t)(x[i] + half); q = (int16_t)(sh >> s); r_u[i] = (uint16_t)(sh & rmask); }
                uint32_t aq = (uint32_t)(q < 0 ? -q : q); qa[g * 16 + i] = aq;
                if (aq > 0u) m0 |= (1u << i);
                if (q  < 0)  sg |= (1u << i);
                if (aq > 1u) m2 |= (1u << i);
            }
            if (s > 0) { qnc_pack_coset_16_u16(r_u, s, coset_buf + coset_pos); coset_pos += (size_t)(2 * s); }
            mask0 |= ((uint64_t)m0 << (g * 16)); sign64 |= ((uint64_t)sg << (g * 16)); mask_ge2 |= ((uint64_t)m2 << (g * 16));
#endif
        }
        qnc_encode_q64_bits(mask0, sign64, mask_ge2, qa, 0, &bw);
    }
    size_t bit_bytes = qnc_bw_finish(&bw); memcpy(out + pos, &active_mask, 2); pos += 2;
    uint16_t clen = (uint16_t)coset_pos; memcpy(out + pos, &clen, 2); pos += 2;
    if (coset_pos > 0) { memcpy(out + pos, coset_buf, coset_pos); pos += coset_pos; }
    if (bit_bytes > 0) { memcpy(out + pos, bit_buf, bit_bytes);   pos += bit_bytes; } return pos;
}
static size_t qnc_decode_plane_i16(const uint8_t *in, int16_t *out_dc, int16_t *coeffs) {
    size_t pos = 0; int16_t dc = 0; memcpy(&dc, in + pos, 2); pos += 2;
    if (out_dc) *out_dc = dc;
    uint16_t active_mask = 0u, clen = 0u; memcpy(&active_mask, in + pos, 2); pos += 2;
    memcpy(&clen, in + pos, 2); pos += 2; if (clen > QNC_CLEN_MAX) return 0;
    const uint8_t *coset_ptr = in + pos; pos += clen;
    QncBitReader br; qnc_br_init(&br, in + pos); int s_prev = 0; size_t cpos = 0;
    for (int b = 0; b < 16; b++) {
        int16_t *blk = coeffs + b * 64;
        if (!(active_mask & (1u << b))) { memset(blk, 0, 64 * sizeof(int16_t)); continue; } int eff_s[4];
        if (qnc_br_get(&br, 1) == 0u) {
            int s = qnc_br_get_delta_s(&br, s_prev); s_prev = s; eff_s[0] = eff_s[1] = eff_s[2] = eff_s[3] = s;
            if ((unsigned)s > QNC_SHIFT_MAX) return 0;
        } else {
            for (int g = 0; g < 4; g++) {
                int s = qnc_br_get_delta_s(&br, s_prev); s_prev = s; eff_s[g] = s;
                if ((unsigned)s > QNC_SHIFT_MAX) return 0;
            }
        }
        RpQ64Decoded dq; int has_q = qnc_decode_q64_masks(&br, 0, &dq);
        if (!has_q) {
            for (int g = 0; g < 4; g++) {
                int s = eff_s[g]; int16_t *dst = blk + g * 16;
                if (s == 0) { memset(dst, 0, 32); }
                else {
#if QUINCET_USE_AVX2
                    __m256i vr = qnc_unpack_coset_16_avx2(coset_ptr + cpos, s);
                    _mm256_storeu_si256((__m256i *)dst, _mm256_sub_epi16(vr, _mm256_set1_epi16((int16_t)(1 << (s - 1)))));
#else
                    uint16_t r_u[16]; qnc_unpack_coset_16_u16_scalar(coset_ptr + cpos, s, r_u); int16_t half = (int16_t)(1 << (s - 1));
                    for (int i = 0; i < 16; i++) dst[i] = (int16_t)((int16_t)r_u[i] - half);
#endif
                    cpos += (size_t)(2 * s);
                }
            }
            continue;
        }
#if QUINCET_USE_AVX2
        int k5 = 0;
        for (int g = 0; g < 4; g++) {
            int sh = g * 16, s = eff_s[g]; int16_t *dst = blk + sh;
            __m256i vq = qnc_q16_from_masks_avx2((uint16_t)(dq.mask0 >> sh), (uint16_t)(dq.sign64 >> sh),
                (uint16_t)(dq.m2 >> sh), (uint16_t)(dq.m3 >> sh), (uint16_t)(dq.m4 >> sh));
            uint16_t m5g = (uint16_t)(dq.m5 >> sh);
            if (m5g) {
                int16_t qt[16]; _mm256_storeu_si256((__m256i *)qt, vq); uint32_t t = m5g; uint16_t sgg = (uint16_t)(dq.sign64 >> sh);
                while (t) { int i = qnc_ctz32(t); int16_t v = (int16_t)(5u + dq.rem_e[k5++]); qt[i] = (sgg & (1u << i)) ? (int16_t)(-v) : v; t &= t - 1u; }
                vq = _mm256_loadu_si256((const __m256i *)qt);
            }
            if (s == 0) { _mm256_storeu_si256((__m256i *)dst, vq); }
            else {
                __m256i vr = qnc_unpack_coset_16_avx2(coset_ptr + cpos, s);
                _mm256_storeu_si256((__m256i *)dst, _mm256_sub_epi16(_mm256_add_epi16(_mm256_slli_epi16(vq, s), vr), _mm256_set1_epi16((int16_t)(1 << (s - 1)))));
                cpos += (size_t)(2 * s);
            }
        }
#else
        int32_t q[64]; qnc_q64_to_i32_scalar(&dq, q);
        for (int g = 0; g < 4; g++) {
            int s = eff_s[g]; int16_t *dst = blk + g * 16;
            if (s == 0) { for (int i = 0; i < 16; i++) dst[i] = (int16_t)q[g * 16 + i]; }
            else {
                uint16_t r_u[16]; qnc_unpack_coset_16_u16_scalar(coset_ptr + cpos, s, r_u); int32_t half = 1 << (s - 1);
                for (int i = 0; i < 16; i++) dst[i] = (int16_t)(((uint32_t)q[g * 16 + i] << s) + (uint32_t)r_u[i] - (uint32_t)half);
                cpos += (size_t)(2 * s);
            }
        }
#endif
    }
    if (cpos > clen) return 0;
    return pos + qnc_br_bytes_consumed(&br);
}
static size_t qnc_encode_plane_i32(int32_t *coeffs, int max_shift, uint8_t *out) {
    size_t pos = 0; int32_t dc = coeffs[0]; coeffs[0] = 0; memcpy(out + pos, &dc, 4); pos += 4;
    uint16_t active_mask = 0u; uint8_t coset_buf[2048], bit_buf[4096]; size_t coset_pos = 0;
    QncBitWriter bw; qnc_bw_init(&bw, bit_buf); int s_prev = 0;
    for (int b = 0; b < 16; b++) {
        const int32_t *blk = coeffs + b * 64; uint32_t sa[4], sa_tot = 0u; int nz[4], nz_tot = 0;
        for (int g = 0; g < 4; g++) {
            const int32_t *x = blk + g * 16;
#if QUINCET_USE_AVX2
            __m256i va0 = _mm256_abs_epi32(_mm256_loadu_si256((const __m256i *)(x + 0)));
            __m256i va1 = _mm256_abs_epi32(_mm256_loadu_si256((const __m256i *)(x + 8)));
            uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(va0, _mm256_setzero_si256())));
            uint32_t m1 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(va1, _mm256_setzero_si256())));
            nz[g] = qnc_popcnt32(m0 | (m1 << 8)); sa[g] = (nz[g] > 0) ? (uint32_t)qnc_hsum_epi32(_mm256_add_epi32(va0, va1)) : 0u;
#else
            uint32_t ssum = 0u; int n = 0;
            for (int i = 0; i < 16; i++) { int32_t v = x[i]; if (v) { n++; ssum += (uint32_t)(v < 0 ? -v : v); } }
            nz[g] = n; sa[g] = ssum;
#endif
            sa_tot += sa[g]; nz_tot += nz[g];
        }
        if (nz_tot == 0) continue;
        active_mask |= (uint16_t)(1u << b); int s64 = qnc_choose_shift_64(sa_tot, nz_tot, max_shift); int s4[4], diff_sum = 0;
        for (int g = 0; g < 4; g++) {
            s4[g] = (nz[g] > 0) ? qnc_choose_shift_16(sa[g], nz[g], max_shift) : 0; int d = s4[g] - s64; diff_sum += (d < 0 ? -d : d);
        }
        int split_s = (diff_sum >= QNC_SPLIT_THRESH); int eff_s[4];
        if (!split_s) { eff_s[0] = eff_s[1] = eff_s[2] = eff_s[3] = s64; }
        else          { for (int g = 0; g < 4; g++) eff_s[g] = s4[g]; }
        uint32_t q_ub = (sa[0] >> eff_s[0]) + (sa[1] >> eff_s[1]) + (sa[2] >> eff_s[2]) + (sa[3] >> eff_s[3]);
        if (q_ub >= (1u << 20)) {
            for (;;) {
                uint64_t erem = 0ULL;
                for (int g = 0; g < 4; g++) {
                    int s = eff_s[g]; const int32_t *x = blk + g * 16;
                    int32_t half = (s > 0) ? (1 << (s - 1)) : 0;
                    for (int i = 0; i < 16; i++) {
                        int32_t q = (s == 0) ? x[i] : ((x[i] + half) >> s);
                        uint32_t aq = (uint32_t)(q < 0 ? -q : q);
                        if (aq >= 5u) erem += (uint64_t)(aq - 5u);
                    }
                }
                if (erem < (1ULL << 20)) break;
                if (!split_s) {
                    if (s64 >= max_shift) break;
                    s64++;
                    eff_s[0] = eff_s[1] = eff_s[2] = eff_s[3] = s64;
                } else {
                    int bumped = 0;
                    for (int g = 0; g < 4; g++) {
                        if (nz[g] > 0 && s4[g] < max_shift) { s4[g]++; eff_s[g] = s4[g]; bumped = 1; }
                    }
                    if (!bumped) break;
                }
            }
        }
        if (!split_s) {
            qnc_bw_put(&bw, 0u, 1); qnc_bw_put_delta_s(&bw, s64, s_prev); s_prev = s64;
        } else {
            qnc_bw_put(&bw, 1u, 1);
            for (int g = 0; g < 4; g++) { qnc_bw_put_delta_s(&bw, s4[g], s_prev); s_prev = s4[g]; }
        }
        uint64_t mask0 = 0ULL, sign64 = 0ULL, mask_ge2 = 0ULL; uint32_t qa[64];
        for (int g = 0; g < 4; g++) {
            int s = eff_s[g]; const int32_t *x = blk + g * 16; uint16_t r_u[16];
#if QUINCET_USE_AVX2
            __m256i vx0 = _mm256_loadu_si256((const __m256i *)(x + 0));
            __m256i vx1 = _mm256_loadu_si256((const __m256i *)(x + 8)); __m256i vq0, vq1;
            if (s == 0) { vq0 = vx0; vq1 = vx1; }
            else {
                __m256i vh = _mm256_set1_epi32(1 << (s - 1)), vm = _mm256_set1_epi32((1 << s) - 1);
                __m256i sh0 = _mm256_add_epi32(vx0, vh), sh1 = _mm256_add_epi32(vx1, vh);
                vq0 = _mm256_srai_epi32(sh0, s); vq1 = _mm256_srai_epi32(sh1, s);
                __m256i vr = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(sh0, vm), _mm256_and_si256(sh1, vm)), 0xD8);
                _mm256_storeu_si256((__m256i *)r_u, vr);
                qnc_pack_coset_16_u16(r_u, s, coset_buf + coset_pos); coset_pos += (size_t)(2 * s);
            }
            __m256i va0 = _mm256_abs_epi32(vq0), va1 = _mm256_abs_epi32(vq1);
            uint32_t m0 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(va0, _mm256_setzero_si256())))
                        | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(va1, _mm256_setzero_si256()))) << 8);
            uint32_t sg = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vq0))
                        | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(vq1)) << 8);
            uint32_t m2 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(va0, _mm256_set1_epi32(1))))
                        | ((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(va1, _mm256_set1_epi32(1)))) << 8);
            mask0 |= ((uint64_t)m0 << (g * 16)); sign64 |= ((uint64_t)sg << (g * 16)); mask_ge2 |= ((uint64_t)m2 << (g * 16));
            if (m2) { _mm256_storeu_si256((__m256i *)(qa + g * 16 + 0), va0); _mm256_storeu_si256((__m256i *)(qa + g * 16 + 8), va1); }
#else
            int32_t half = (s > 0) ? (1 << (s - 1)) : 0, rmask = (s > 0) ? ((1 << s) - 1) : 0; uint32_t m0 = 0u, sg = 0u, m2 = 0u;
            for (int i = 0; i < 16; i++) {
                int32_t q;
                if (s == 0) { q = x[i]; }
                else { int32_t sh = x[i] + half; q = sh >> s; r_u[i] = (uint16_t)(sh & rmask); }
                uint32_t aq = (uint32_t)(q < 0 ? -q : q); qa[g * 16 + i] = aq;
                if (aq > 0u) m0 |= (1u << i);
                if (q  < 0)  sg |= (1u << i);
                if (aq > 1u) m2 |= (1u << i);
            }
            if (s > 0) { qnc_pack_coset_16_u16(r_u, s, coset_buf + coset_pos); coset_pos += (size_t)(2 * s); }
            mask0 |= ((uint64_t)m0 << (g * 16)); sign64 |= ((uint64_t)sg << (g * 16)); mask_ge2 |= ((uint64_t)m2 << (g * 16));
#endif
        }
        qnc_encode_q64_bits(mask0, sign64, mask_ge2, qa, 1, &bw);
    }
    size_t bit_bytes = qnc_bw_finish(&bw); memcpy(out + pos, &active_mask, 2); pos += 2;
    uint16_t clen = (uint16_t)coset_pos; memcpy(out + pos, &clen, 2); pos += 2;
    if (coset_pos > 0) { memcpy(out + pos, coset_buf, coset_pos); pos += coset_pos; }
    if (bit_bytes > 0) { memcpy(out + pos, bit_buf, bit_bytes);   pos += bit_bytes; } return pos;
}
static size_t qnc_decode_plane_i32(const uint8_t *in, int32_t *coeffs) {
    size_t pos = 0; int32_t dc = 0; memcpy(&dc, in + pos, 4); pos += 4;
    uint16_t active_mask = 0u, clen = 0u; memcpy(&active_mask, in + pos, 2); pos += 2;
    memcpy(&clen, in + pos, 2); pos += 2; if (clen > QNC_CLEN_MAX) return 0;
    const uint8_t *coset_ptr = in + pos; pos += clen;
    QncBitReader br; qnc_br_init(&br, in + pos); int s_prev = 0; size_t cpos = 0;
    for (int b = 0; b < 16; b++) {
        int32_t *blk = coeffs + b * 64;
        if (!(active_mask & (1u << b))) { memset(blk, 0, 64 * sizeof(int32_t)); continue; } int eff_s[4];
        if (qnc_br_get(&br, 1) == 0u) {
            int s = qnc_br_get_delta_s(&br, s_prev); s_prev = s; eff_s[0] = eff_s[1] = eff_s[2] = eff_s[3] = s;
            if ((unsigned)s > QNC_SHIFT_MAX) return 0;
        } else {
            for (int g = 0; g < 4; g++) {
                int s = qnc_br_get_delta_s(&br, s_prev); s_prev = s; eff_s[g] = s;
                if ((unsigned)s > QNC_SHIFT_MAX) return 0;
            }
        }
        RpQ64Decoded dq; int has_q = qnc_decode_q64_masks(&br, 1, &dq);
        if (!has_q) {
            for (int g = 0; g < 4; g++) {
                int s = eff_s[g]; int32_t *dst = blk + g * 16;
                if (s == 0) { memset(dst, 0, 64); }
                else {
#if QUINCET_USE_AVX2
                    __m256i vr16 = qnc_unpack_coset_16_avx2(coset_ptr + cpos, s), vh = _mm256_set1_epi32(1 << (s - 1));
                    _mm256_storeu_si256((__m256i *)(dst + 0), _mm256_sub_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(vr16)), vh));
                    _mm256_storeu_si256((__m256i *)(dst + 8), _mm256_sub_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(vr16, 1)), vh));
#else
                    uint16_t r_u[16]; qnc_unpack_coset_16_u16_scalar(coset_ptr + cpos, s, r_u); int32_t half = 1 << (s - 1);
                    for (int i = 0; i < 16; i++) dst[i] = (int32_t)r_u[i] - half;
#endif
                    cpos += (size_t)(2 * s);
                }
            }
            continue;
        }
#if QUINCET_USE_AVX2
        int k5 = 0;
        for (int g = 0; g < 4; g++) {
            int sh = g * 16, s = eff_s[g]; int32_t *dst = blk + sh;
            __m256i vq16 = qnc_q16_from_masks_avx2((uint16_t)(dq.mask0 >> sh), (uint16_t)(dq.sign64 >> sh),
                (uint16_t)(dq.m2 >> sh), (uint16_t)(dq.m3 >> sh), (uint16_t)(dq.m4 >> sh));
            __m256i q0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vq16));
            __m256i q1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(vq16, 1)); uint16_t m5g = (uint16_t)(dq.m5 >> sh);
            if (m5g) {
                int32_t qt[16]; _mm256_storeu_si256((__m256i *)(qt + 0), q0); _mm256_storeu_si256((__m256i *)(qt + 8), q1);
                uint32_t t = m5g; uint16_t sgg = (uint16_t)(dq.sign64 >> sh);
                while (t) { int i = qnc_ctz32(t); int32_t v = (int32_t)(5u + dq.rem_e[k5++]); qt[i] = (sgg & (1u << i)) ? -v : v; t &= t - 1u; }
                q0 = _mm256_loadu_si256((const __m256i *)(qt + 0)); q1 = _mm256_loadu_si256((const __m256i *)(qt + 8));
            }
            if (s == 0) {
                _mm256_storeu_si256((__m256i *)(dst + 0), q0); _mm256_storeu_si256((__m256i *)(dst + 8), q1);
            } else {
                __m256i vr16 = qnc_unpack_coset_16_avx2(coset_ptr + cpos, s), vh = _mm256_set1_epi32(1 << (s - 1));
                _mm256_storeu_si256((__m256i *)(dst + 0), _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(q0, s), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(vr16))), vh));
                _mm256_storeu_si256((__m256i *)(dst + 8), _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(q1, s), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(vr16, 1))), vh));
                cpos += (size_t)(2 * s);
            }
        }
#else
        int32_t q[64]; qnc_q64_to_i32_scalar(&dq, q);
        for (int g = 0; g < 4; g++) {
            int s = eff_s[g]; int32_t *dst = blk + g * 16;
            if (s == 0) { memcpy(dst, q + g * 16, 64); }
            else {
                uint16_t r_u[16]; qnc_unpack_coset_16_u16_scalar(coset_ptr + cpos, s, r_u); int32_t half = 1 << (s - 1);
                for (int i = 0; i < 16; i++) dst[i] = (int32_t)(((uint32_t)q[g * 16 + i] << s) + (uint32_t)r_u[i] - (uint32_t)half);
                cpos += (size_t)(2 * s);
            }
        }
#endif
    }
    if (cpos > clen) return 0;
    coeffs[0] = dc;
    return pos + qnc_br_bytes_consumed(&br);
}

static inline uint64_t qnc_hash_tile(const uint8_t *data, size_t len) {
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len;
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL, h2 = 0x94d049bb133111ebULL, h3 = 0x2545f4914f6cdd1dULL;
    for (size_t i = 0; i + 32 <= len; i += 32) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, data + i +  0, 8); memcpy(&w1, data + i +  8, 8);
        memcpy(&w2, data + i + 16, 8); memcpy(&w3, data + i + 24, 8);
        h0 = (h0 ^ w0) * 0xbf58476d1ce4e5b9ULL; h1 = (h1 ^ w1) * 0x94d049bb133111ebULL;
        h2 = (h2 ^ w2) * 0xbf58476d1ce4e5b9ULL; h3 = (h3 ^ w3) * 0x94d049bb133111ebULL;
    }
    uint64_t h = h0 ^ (h1 >> 17) ^ (h2 << 13) ^ (h3 >> 29);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return h;
}

typedef struct { uint64_t hash; uint32_t tile_idx; uint32_t dir_val; int used; } QncDedupSlot;

static int qnc_check_solid_rgb8(const uint8_t *t, uint32_t *out_rgb) {
    uint8_t r0 = t[0], g0 = t[1], b0 = t[2];
    if (t[3] != r0 || t[4] != g0 || t[5] != b0 || t[96] != r0 || t[97] != g0 || t[98] != b0) return 0;
    uint8_t pat[96];
    for (int i = 0; i < 32; i++) { pat[i*3] = r0; pat[i*3+1] = g0; pat[i*3+2] = b0; }
#if QUINCET_USE_AVX2
    __m256i p0 = _mm256_loadu_si256((const __m256i *)(pat + 0));
    __m256i p1 = _mm256_loadu_si256((const __m256i *)(pat + 32));
    __m256i p2 = _mm256_loadu_si256((const __m256i *)(pat + 64));
    for (int y = 0; y < 32; y++) {
        const uint8_t *row = t + y * 96;
        __m256i d = _mm256_or_si256(_mm256_or_si256(
            _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(row + 0)), p0),
            _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(row + 32)), p1)),
            _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(row + 64)), p2));
        if (!_mm256_testz_si256(d, d)) return 0;
    }
#elif QUINCET_USE_NEON
    uint8x16_t p0 = vld1q_u8(pat +  0), p1 = vld1q_u8(pat + 16), p2 = vld1q_u8(pat + 32);
    uint8x16_t p3 = vld1q_u8(pat + 48), p4 = vld1q_u8(pat + 64), p5 = vld1q_u8(pat + 80);
    for (int y = 0; y < 32; y++) {
        const uint8_t *row = t + y * 96;
        uint8x16_t d = vorrq_u8(
            vorrq_u8(veorq_u8(vld1q_u8(row +  0), p0), veorq_u8(vld1q_u8(row + 16), p1)),
            vorrq_u8(
                vorrq_u8(veorq_u8(vld1q_u8(row + 32), p2), veorq_u8(vld1q_u8(row + 48), p3)),
                vorrq_u8(veorq_u8(vld1q_u8(row + 64), p4), veorq_u8(vld1q_u8(row + 80), p5))));
        if (vmaxvq_u8(d) != 0) return 0;
    }
#else
    for (int y = 0; y < 32; y++) if (memcmp(t + y * 96, pat, 96) != 0) return 0;
#endif
    *out_rgb = ((uint32_t)r0 << 16) | ((uint32_t)g0 << 8) | (uint32_t)b0;
    return 1;
}

static int qnc_check_solid_g8(const uint8_t *t, uint32_t *out_v) {
    uint8_t v = t[0]; if (t[1] != v || t[32] != v) return 0;
    for (int i = 0; i < 1024; i++) if (t[i] != v) return 0;
    *out_v = v; return 1;
}

static int qnc_check_solid_g16(const uint16_t *t, uint32_t *out_v) {
    uint16_t v = t[0]; if (t[1] != v || t[32] != v) return 0;
    for (int i = 0; i < 1024; i++) if (t[i] != v) return 0;
    *out_v = v; return 1;
}

static void qnc_extract_tile_padded(const uint8_t *raw, int width, int height, int bpp_bytes,
                                    int tx, int ty, uint8_t *tbuf) {
    int x0 = tx * 32, y0 = ty * 32;
    int xlim = (x0 + 32 <= width) ? 32 : (width - x0);
    int ylim = (y0 + 32 <= height) ? 32 : (height - y0);
    size_t stride = (size_t)width * (size_t)bpp_bytes;
    size_t row_bytes = (size_t)32 * (size_t)bpp_bytes;
    if (xlim == 32 && ylim == 32) {
        const uint8_t *src0 = raw + (size_t)y0 * stride + (size_t)x0 * (size_t)bpp_bytes;
        for (int r = 0; r < 32; r++) memcpy(tbuf + (size_t)r * row_bytes, src0 + (size_t)r * stride, row_bytes);
        return;
    }
    size_t copy_bytes = (size_t)xlim * (size_t)bpp_bytes;
    for (int r = 0; r < ylim; r++) {
        const uint8_t *sr = raw + (size_t)(y0 + r) * stride + (size_t)x0 * (size_t)bpp_bytes;
        uint8_t *dr = tbuf + (size_t)r * row_bytes;
        memcpy(dr, sr, copy_bytes);
        const uint8_t *last_px = dr + (size_t)(xlim - 1) * (size_t)bpp_bytes;
        for (int c = xlim; c < 32; c++) memcpy(dr + (size_t)c * (size_t)bpp_bytes, last_px, (size_t)bpp_bytes);
    }
    const uint8_t *last_row = tbuf + (size_t)(ylim - 1) * row_bytes;
    for (int r = ylim; r < 32; r++) memcpy(tbuf + (size_t)r * row_bytes, last_row, row_bytes);
}

static size_t qnc_encode_rgb8_tile_body(const uint8_t *tbuf, uint32_t gpal[255], uint32_t gpal_ht_col[512],
                                        uint8_t gpal_ht_idx[512], int *gpal_n, int max_shift,
                                        uint8_t *out, QuincetStats *stats) {
    size_t pos = 0;
    uint32_t pal[64]; uint8_t ranks[1024]; int diff_rows = 32;
    int k_os = qnc_try_os_monoid_rgb8(tbuf, pal, ranks, &diff_rows);
    if (k_os >= 2) {
        if (k_os > 16 && diff_rows <= 4) {
            uint32_t rx_mask = 0u;
            if (qnc_try_rgb_rowxor_mask(tbuf, &rx_mask) > 0) {
                out[pos++] = (uint8_t)QNC_COLOR_RGB_ROWXOR;
                pos += qnc_encode_rgb_rowxor(tbuf, rx_mask, out + pos);
                if (stats) stats->n_rgb_rowxor++;
                return pos;
            }
        }
        uint8_t gidx[64]; int all_fit = 1, add_n = 0; uint32_t add_slot[64];
        for (int j = 0; j < k_os; j++) {
            uint32_t c = pal[j], gh = (c * 2654435761u) >> 23; int f = -1;
            while (gpal_ht_idx[gh] != 0xFFu) {
                if (gpal_ht_col[gh] == c) { f = gpal_ht_idx[gh]; break; }
                gh = (gh + 1u) & 511u;
            }
            if (f < 0) {
                if (*gpal_n + add_n < 255) {
                    f = *gpal_n + add_n; gpal[f] = c; gpal_ht_col[gh] = c; gpal_ht_idx[gh] = (uint8_t)f; add_slot[add_n++] = gh;
                } else {
                    for (int r = 0; r < add_n; r++) gpal_ht_idx[add_slot[r]] = 0xFFu;
                    all_fit = 0; break;
                }
            }
            gidx[j] = (uint8_t)f;
        }
        if (all_fit) {
            *gpal_n += add_n;
            out[pos++] = (uint8_t)QNC_COLOR_OS_MONOID_GPAL;
            out[pos++] = (uint8_t)k_os;
            for (int j = 0; j < k_os; j++) out[pos++] = gidx[j];
        } else {
            out[pos++] = (uint8_t)QNC_COLOR_OS_MONOID;
            out[pos++] = (uint8_t)k_os;
            for (int j = 0; j < k_os; j++) {
                out[pos++] = (uint8_t)((pal[j] >> 16) & 255u);
                out[pos++] = (uint8_t)((pal[j] >>  8) & 255u);
                out[pos++] = (uint8_t)(pal[j] & 255u);
            }
        }
        pos += qnc_encode_os_rowxor(ranks, k_os, out + pos);
        if (stats) stats->n_os_rowxor++;
        return pos;
    }
    uint32_t rx_mask = 0u;
    if (qnc_try_rgb_rowxor_mask(tbuf, &rx_mask) > 0) {
        out[pos++] = (uint8_t)QNC_COLOR_RGB_ROWXOR;
        pos += qnc_encode_rgb_rowxor(tbuf, rx_mask, out + pos);
        if (stats) stats->n_rgb_rowxor++;
        return pos;
    }
    int16_t r16[1024], g16[1024], b16[1024], p0[1024], p1[1024], p2[1024], coeffs[1024];
    for (int i = 0; i < 1024; i++) { r16[i] = tbuf[i*3]; g16[i] = tbuf[i*3+1]; b16[i] = tbuf[i*3+2]; }
    int8_t a, bc, cc; qnc_fit_fracsl3z_1pass(r16, g16, b16, &a, &bc, &cc);
    if (abs((int)a - 16) >= 2 || abs((int)bc - 16) >= 2 || abs((int)cc) >= 2) {
        qnc_color_fracsl3z_fwd(r16, g16, b16, a, bc, cc, p0, p1, p2);
        out[pos++] = (uint8_t)QNC_COLOR_FRACSL3Z;
        out[pos++] = (uint8_t)a; out[pos++] = (uint8_t)bc; out[pos++] = (uint8_t)cc;
        if (stats) stats->n_fracsl3z++;
    } else {
        qnc_color_ycocg3_fwd(r16, g16, b16, p0, p1, p2);
        out[pos++] = (uint8_t)QNC_COLOR_YCOCG3;
        if (stats) stats->n_ycocg3++;
    }
    const int16_t *planes[3] = {p0, p1, p2};
    for (int ch = 0; ch < 3; ch++) {
        int16_t dc = 0; qnc_med4rb_3l_fwd_i16(planes[ch], coeffs, &dc);
        pos += qnc_encode_plane_i16(coeffs, dc, max_shift, out + pos);
        if (stats) stats->n_edgerb_8b++;
    }
    return pos;
}

#define QNC_PLANE_REACH (8u + QNC_CLEN_MAX + 16u * 256u + 16u)
#define QNC_TILE_PAYLOAD_MAX (1024u * 4u * 2u + 128u)
#define QNC_TILE_WINDOW (QNC_TILE_PAYLOAD_MAX + 8u + QNC_PLANE_REACH)
#define QNC_OS_MONOID_REACH 1280u
#define QNC_RGB_ROWXOR_REACH 3200u

static size_t qnc_decode_rgb8_tile_body(const QncHeader *hdr, const uint8_t *in, const uint8_t *tile0, const uint8_t *p, uint8_t *rgb_out) {
    const uint8_t *p0_start = p;
    QncColorMode cmode = (QncColorMode)(*p++);
    if (cmode == QNC_COLOR_OS_MONOID_GPAL) {
        int k_os = *p++; const uint8_t *gp = in + sizeof(QncHeader);
        uint8_t pr[64] = {0}, pg[64] = {0}, pb[64] = {0};
        if (k_os > 64) return 0;
        for (int j = 0; j < k_os; j++) {
            uint32_t gi = p[j];
            if (gi >= hdr->gpal_count) return 0;
            pr[j] = gp[gi*3]; pg[j] = gp[gi*3+1]; pb[j] = gp[gi*3+2];
        }
        qnc_decode_os_rowxor_rgb8(p + k_os, k_os, pr, pg, pb, rgb_out);
        return (size_t)(p - p0_start);
    }
    if (cmode == QNC_COLOR_OS_MONOID) {
        int k_os = *p++;
        uint8_t pr[64] = {0}, pg[64] = {0}, pb[64] = {0};
        if (k_os > 64) return 0;
        for (int j = 0; j < k_os; j++) { pr[j] = p[0]; pg[j] = p[1]; pb[j] = p[2]; p += 3; }
        qnc_decode_os_rowxor_rgb8(p, k_os, pr, pg, pb, rgb_out);
        return (size_t)(p - p0_start);
    }
    if (cmode == QNC_COLOR_RGB_ROWXOR) { return qnc_decode_rgb_rowxor(p, rgb_out) ? (size_t)(p - p0_start) : 0; }
    if (cmode != QNC_COLOR_YCOCG3 && cmode != QNC_COLOR_FRACSL3Z) return 0;
    int8_t a = 0, bc = 0, cc = 0;
    if (cmode == QNC_COLOR_FRACSL3Z) { a = (int8_t)p[0]; bc = (int8_t)p[1]; cc = (int8_t)p[2]; p += 3; }
    int16_t coeffs[1024], p0[1024], p1[1024], p2[1024], dc = 0; size_t n;
    if (!(n = qnc_decode_plane_i16(p, &dc, coeffs))) return 0;
    p += n; qnc_med4rb_3l_inv_i16(coeffs, dc, p0);
    if ((size_t)(p - tile0) > QNC_TILE_PAYLOAD_MAX) return 0;
    if (!(n = qnc_decode_plane_i16(p, &dc, coeffs))) return 0;
    p += n; qnc_med4rb_3l_inv_i16(coeffs, dc, p1);
    if ((size_t)(p - tile0) > QNC_TILE_PAYLOAD_MAX) return 0;
    if (!(n = qnc_decode_plane_i16(p, &dc, coeffs))) return 0;
    p += n; qnc_med4rb_3l_inv_i16(coeffs, dc, p2);
    qnc_color_inv_store_rgb8(cmode, a, bc, cc, p0, p1, p2, rgb_out);
    return (size_t)(p - p0_start);
}

size_t quincet_max_compressed_size(int width, int height, int channels, int bit_depth) {
    if (width <= 0 || height <= 0) return 0;
    int tx = (width + 31) / 32, ty = (height + 31) / 32;
    size_t n_tiles = (size_t)tx * (size_t)ty;
    size_t bpp_bytes = (size_t)channels * (size_t)(bit_depth / 8);
    return sizeof(QncHeader) + 256u * 3u + n_tiles * 4u + n_tiles * (1024u * bpp_bytes * 2u + 128u) + 65536u;
}

int quincet_get_info(const uint8_t *in, size_t in_len, QuincetInfo *info) {
    if (!in || !info || in_len < sizeof(QncHeader)) return -1;
    QncHeader hdr; memcpy(&hdr, in, sizeof(hdr));
    if (hdr.magic != QUINCET_MAGIC) return -1;
    info->width = (int)hdr.width;
    info->height = (int)hdr.height;
    info->channels = (int)hdr.channels;
    info->bit_depth = (int)hdr.bit_depth;
    info->tiles_x = ((int)hdr.width + 31) / 32;
    info->tiles_y = ((int)hdr.height + 31) / 32;
    info->dir_mode = hdr.dir_mode;
    info->gpal_count = hdr.gpal_count;
    return 0;
}

size_t quincet_encode(const uint8_t *raw, int width, int height, int channels, int bit_depth,
                      uint8_t *out, size_t out_cap, QuincetStats *stats) {
    if (!raw || !out || width <= 0 || height <= 0 || width > 65535 || height > 65535) return 0;
    if (!((channels == 1 && (bit_depth == 8 || bit_depth == 16)) ||
          ((channels == 3 || channels == 4) && bit_depth == 8))) return 0;
    quincet_init();
    if (stats) memset(stats, 0, sizeof(*stats));

    int tiles_x = (width + 31) / 32, tiles_y = (height + 31) / 32, n_tiles = tiles_x * tiles_y;
    int bpp_bytes = channels * (bit_depth / 8);
    size_t tile_raw_bytes = (size_t)1024 * (size_t)bpp_bytes;
    int max_shift = (bit_depth == 16) ? 14 : 7;

    uint32_t *dir = (uint32_t *)malloc((size_t)n_tiles * 4u);
    uint8_t  *raw_tiles = (uint8_t *)malloc((size_t)n_tiles * tile_raw_bytes);
    size_t    pay_cap = (size_t)n_tiles * (tile_raw_bytes * 2u + 128u) + 65536u;
    uint8_t  *payloads = (uint8_t *)malloc(pay_cap);
    size_t    ht_size = 2048;
    while (ht_size < (size_t)n_tiles * 2u) ht_size <<= 1;
    QncDedupSlot *ht = (QncDedupSlot *)calloc(ht_size, sizeof(QncDedupSlot));
    if (!dir || !raw_tiles || !payloads || !ht) {
        free(dir); free(raw_tiles); free(payloads); free(ht); return 0;
    }

    size_t payload_pos = 0, ht_mask = ht_size - 1u;
    uint32_t gpal[255], gpal_ht_col[512]; uint8_t gpal_ht_idx[512];
    memset(gpal_ht_idx, 0xFF, sizeof(gpal_ht_idx)); int gpal_n = 0;

    for (int tid = 0; tid < n_tiles; tid++) {
        int ty = tid / tiles_x, tx = tid % tiles_x;
        uint8_t *tbuf = raw_tiles + (size_t)tid * tile_raw_bytes;
        qnc_extract_tile_padded(raw, width, height, bpp_bytes, tx, ty, tbuf);

        uint32_t solid_val = 0u;
        int is_solid = 0;
        if (channels == 3) {
            is_solid = qnc_check_solid_rgb8(tbuf, &solid_val);
        } else if (channels == 4) {
            if (tbuf[3] == 255u) {
                uint8_t r0 = tbuf[0], g0 = tbuf[1], b0 = tbuf[2];
                int ok = 1;
                for (int i = 0; i < 1024; i++) {
                    if (tbuf[i*4] != r0 || tbuf[i*4+1] != g0 || tbuf[i*4+2] != b0 || tbuf[i*4+3] != 255u) { ok = 0; break; }
                }
                if (ok) { is_solid = 1; solid_val = ((uint32_t)r0 << 16) | ((uint32_t)g0 << 8) | (uint32_t)b0; }
            }
        } else if (bit_depth == 8) {
            is_solid = qnc_check_solid_g8(tbuf, &solid_val);
        } else {
            is_solid = qnc_check_solid_g16((const uint16_t *)tbuf, &solid_val);
        }
        if (is_solid) { dir[tid] = 0x80000000u | solid_val; if (stats) stats->n_solid++; continue; }

        uint64_t h = qnc_hash_tile(tbuf, tile_raw_bytes);
        size_t slot = (size_t)h & ht_mask; int found = 0;
        while (ht[slot].used) {
            if (ht[slot].hash == h && memcmp(raw_tiles + (size_t)ht[slot].tile_idx * tile_raw_bytes, tbuf, tile_raw_bytes) == 0) {
                dir[tid] = 0x40000000u | (ht[slot].dir_val & 0x3FFFFFFFu);
                if (stats) stats->n_dup++;
                found = 1; break;
            }
            slot = (slot + 1u) & ht_mask;
        }
        if (found) continue;

        if (payload_pos > 0x3FFFFFFFu) {
            free(dir); free(raw_tiles); free(payloads); free(ht); return 0;
        }
        uint32_t off = (uint32_t)payload_pos; dir[tid] = off;
        ht[slot].used = 1; ht[slot].hash = h; ht[slot].tile_idx = (uint32_t)tid; ht[slot].dir_val = off;

        if (channels == 3) {
            payload_pos += qnc_encode_rgb8_tile_body(tbuf, gpal, gpal_ht_col, gpal_ht_idx, &gpal_n, max_shift,
                                                     payloads + payload_pos, stats);
        } else if (channels == 4) {
            uint8_t rgb_tile[1024 * 3]; int16_t alpha16[1024];
            int all_opaque = 1, all_same_rgba = 1;
            uint8_t r0 = tbuf[0], g0 = tbuf[1], b0 = tbuf[2], a0 = tbuf[3];
            for (int i = 0; i < 1024; i++) {
                uint8_t r = tbuf[i*4], g = tbuf[i*4+1], b = tbuf[i*4+2], a = tbuf[i*4+3];
                rgb_tile[i*3] = r; rgb_tile[i*3+1] = g; rgb_tile[i*3+2] = b; alpha16[i] = (int16_t)a;
                if (a != 255u) all_opaque = 0;
                if (r != r0 || g != g0 || b != b0 || a != a0) all_same_rgba = 0;
            }
            if (all_same_rgba) {
                payloads[payload_pos++] = (uint8_t)QNC_RGBA_SOLID_RGBA;
                payloads[payload_pos++] = r0; payloads[payload_pos++] = g0;
                payloads[payload_pos++] = b0; payloads[payload_pos++] = a0;
                if (stats) stats->n_solid++;
            } else if (all_opaque) {
                payloads[payload_pos++] = (uint8_t)QNC_RGBA_OPAQUE;
                payload_pos += qnc_encode_rgb8_tile_body(rgb_tile, gpal, gpal_ht_col, gpal_ht_idx, &gpal_n, max_shift,
                                                         payloads + payload_pos, stats);
            } else {
                payloads[payload_pos++] = (uint8_t)QNC_RGBA_FULL;
                /* Alpha must come first because row-XOR decoders return no length. */
                int16_t acoeffs[1024], adc = 0;
                qnc_med4rb_3l_fwd_i16(alpha16, acoeffs, &adc);
                payload_pos += qnc_encode_plane_i16(acoeffs, adc, max_shift, payloads + payload_pos);
                payload_pos += qnc_encode_rgb8_tile_body(rgb_tile, gpal, gpal_ht_col, gpal_ht_idx, &gpal_n, max_shift,
                                                         payloads + payload_pos, stats);
            }
        } else if (bit_depth == 8) {
            int16_t plane16[1024], coeffs[1024], dc = 0;
            for (int i = 0; i < 1024; i++) plane16[i] = tbuf[i];
            qnc_med4rb_3l_fwd_i16(plane16, coeffs, &dc);
            payload_pos += qnc_encode_plane_i16(coeffs, dc, max_shift, payloads + payload_pos);
            if (stats) stats->n_edgerb_8b++;
        } else {
            int32_t plane32[1024], coeffs[1024]; const uint16_t *t16 = (const uint16_t *)tbuf;
            for (int i = 0; i < 1024; i++) plane32[i] = t16[i];
            qnc_cubicrb_3l_fwd_i32(plane32, coeffs);
            payload_pos += qnc_encode_plane_i32(coeffs, max_shift, payloads + payload_pos);
            if (stats) stats->n_cubicrb_16b++;
        }
    }

    uint32_t *dict  = (uint32_t *)malloc((size_t)n_tiles * 4u);
    uint16_t *idx16 = (uint16_t *)malloc((size_t)n_tiles * 2u);
    if (!dict || !idx16) {
        free(dir); free(raw_tiles); free(payloads); free(ht); free(dict); free(idx16); return 0;
    }
    uint32_t U = 0;
    for (int i = 0; i < n_tiles; i++) {
        uint32_t v = (dir[i] & 0x80000000u) ? dir[i] : (dir[i] & 0x3FFFFFFFu); int f = -1;
        for (uint32_t u = 0; u < U; u++) if (dict[u] == v) { f = (int)u; break; }
        if (f < 0) { f = (int)U; dict[U++] = v; }
        idx16[i] = (uint16_t)f;
    }
    uint32_t sol_tbl[128]; uint16_t dict_u16[256];
    int n_sol = 0, can_u16 = (U <= 256u && payload_pos < 32768u);
    if (can_u16) {
        for (uint32_t u = 0; u < U; u++) {
            if (dict[u] & 0x80000000u) {
                if (n_sol >= 128) { can_u16 = 0; break; }
                sol_tbl[n_sol] = dict[u]; dict_u16[u] = (uint16_t)(0x8000u | (uint16_t)n_sol); n_sol++;
            } else dict_u16[u] = (uint16_t)dict[u];
        }
    }
    uint8_t dir_mode = QUINCET_DIR_FLAT32; size_t dir_bytes = (size_t)n_tiles * 4u;
    size_t u16_bytes = 1u + 4u * (size_t)n_sol + 2u * (size_t)U + (size_t)n_tiles;
    if (can_u16 && u16_bytes < dir_bytes) { dir_mode = QUINCET_DIR_D8U16; dir_bytes = u16_bytes; }
    else if (U <= 256u && 4u * (size_t)U + (size_t)n_tiles < dir_bytes) { dir_mode = QUINCET_DIR_DICT8; dir_bytes = 4u * (size_t)U + (size_t)n_tiles; }
    else if (U <= 65536u && 4u * (size_t)U + 2u * (size_t)n_tiles < dir_bytes) { dir_mode = QUINCET_DIR_DICT16; dir_bytes = 4u * (size_t)U + 2u * (size_t)n_tiles; }

    size_t total_needed = sizeof(QncHeader) + (size_t)gpal_n * 3u + dir_bytes + payload_pos + 16u;
    if (total_needed > out_cap) {
        free(dir); free(raw_tiles); free(payloads); free(ht); free(dict); free(idx16); return 0;
    }

    QncHeader hdr;
    hdr.magic = QUINCET_MAGIC; hdr.width = (uint16_t)width; hdr.height = (uint16_t)height;
    hdr.channels = (uint8_t)channels; hdr.bit_depth = (uint8_t)bit_depth;
    hdr.dir_mode = dir_mode; hdr.gpal_count = (uint8_t)gpal_n; hdr.dict_size = U;
    hdr.payload_offset = (uint32_t)(sizeof(QncHeader) + (size_t)gpal_n * 3u + dir_bytes);

    size_t out_pos = 0;
    memcpy(out + out_pos, &hdr, sizeof(hdr)); out_pos += sizeof(hdr);
    for (int g = 0; g < gpal_n; g++) {
        out[out_pos++] = (uint8_t)((gpal[g] >> 16) & 255u);
        out[out_pos++] = (uint8_t)((gpal[g] >>  8) & 255u);
        out[out_pos++] = (uint8_t)(gpal[g] & 255u);
    }
    if (dir_mode == QUINCET_DIR_FLAT32) {
        memcpy(out + out_pos, dir, (size_t)n_tiles * 4u); out_pos += (size_t)n_tiles * 4u;
    } else if (dir_mode == QUINCET_DIR_D8U16) {
        out[out_pos++] = (uint8_t)n_sol;
        if (n_sol > 0) { memcpy(out + out_pos, sol_tbl, (size_t)n_sol * 4u); out_pos += (size_t)n_sol * 4u; }
        memcpy(out + out_pos, dict_u16, (size_t)U * 2u); out_pos += (size_t)U * 2u;
        for (int i = 0; i < n_tiles; i++) out[out_pos++] = (uint8_t)idx16[i];
    } else if (dir_mode == QUINCET_DIR_DICT8) {
        memcpy(out + out_pos, dict, (size_t)U * 4u); out_pos += (size_t)U * 4u;
        for (int i = 0; i < n_tiles; i++) out[out_pos++] = (uint8_t)idx16[i];
    } else {
        memcpy(out + out_pos, dict, (size_t)U * 4u); out_pos += (size_t)U * 4u;
        memcpy(out + out_pos, idx16, (size_t)n_tiles * 2u); out_pos += (size_t)n_tiles * 2u;
    }
    memcpy(out + out_pos, payloads, payload_pos); out_pos += payload_pos;
    memset(out + out_pos, 0, 16);
    if (stats) { stats->dir_mode = dir_mode; stats->dir_bytes = (uint32_t)dir_bytes; }

    free(dir); free(raw_tiles); free(payloads); free(ht); free(dict); free(idx16);
    return out_pos;
}

static int qnc_check_header(const uint8_t *in, size_t in_len, QncHeader *hdr) {
    if (in_len < sizeof(QncHeader)) return -1;
    memcpy(hdr, in, sizeof(*hdr));
    if (hdr->magic != QUINCET_MAGIC) return -1;
    int fmt_ok = (hdr->channels == 1 && (hdr->bit_depth == 8 || hdr->bit_depth == 16)) ||
                 ((hdr->channels == 3 || hdr->channels == 4) && hdr->bit_depth == 8);
    if (!fmt_ok || hdr->width == 0u || hdr->height == 0u || hdr->dir_mode > QUINCET_DIR_D8U16) return -2;
    uint64_t n_tiles = (uint64_t)(((uint32_t)hdr->width + 31u) / 32u) * (uint64_t)(((uint32_t)hdr->height + 31u) / 32u);
    uint64_t dp = (uint64_t)sizeof(QncHeader) + (uint64_t)hdr->gpal_count * 3u, dir_bytes;
    if (dp > in_len) return -2;
    if (hdr->dir_mode == QUINCET_DIR_FLAT32) dir_bytes = n_tiles * 4u;
    else if (hdr->dir_mode == QUINCET_DIR_DICT8) dir_bytes = (uint64_t)hdr->dict_size * 4u + n_tiles;
    else if (hdr->dir_mode == QUINCET_DIR_DICT16) dir_bytes = (uint64_t)hdr->dict_size * 4u + n_tiles * 2u;
    else {
        if (dp >= in_len) return -2;
        dir_bytes = 1u + (uint64_t)in[dp] * 4u + (uint64_t)hdr->dict_size * 2u + n_tiles;
    }
    if (dp + dir_bytes > hdr->payload_offset || hdr->payload_offset > in_len) return -2;
    return 0;
}

static inline int qnc_lookup_tile_entry(const uint8_t *in, const QncHeader *hdr, int tid, uint32_t *entry) {
    const uint8_t *dp = in + sizeof(QncHeader) + (size_t)hdr->gpal_count * 3u;
    if (hdr->dir_mode == QUINCET_DIR_FLAT32) {
        memcpy(entry, dp + (size_t)tid * 4u, 4); return 0;
    } else if (hdr->dir_mode == QUINCET_DIR_D8U16) {
        uint32_t n_sol = dp[0]; const uint8_t *sp = dp + 1u, *d16 = sp + (size_t)n_sol * 4u, *ix = d16 + (size_t)hdr->dict_size * 2u;
        if (ix[tid] >= hdr->dict_size) return -2;
        uint16_t e16; memcpy(&e16, d16 + (size_t)ix[tid] * 2u, 2);
        if (e16 & 0x8000u) {
            if ((uint32_t)(e16 & 0x7FFFu) >= n_sol) return -2;
            memcpy(entry, sp + (size_t)(e16 & 0x7FFFu) * 4u, 4); return 0;
        }
        *entry = (uint32_t)e16; return 0;
    } else if (hdr->dir_mode == QUINCET_DIR_DICT8) {
        uint32_t d = dp[(size_t)hdr->dict_size * 4u + (size_t)tid];
        if (d >= hdr->dict_size) return -2;
        memcpy(entry, dp + (size_t)d * 4u, 4); return 0;
    } else {
        uint16_t d16; memcpy(&d16, dp + (size_t)hdr->dict_size * 4u + (size_t)tid * 2u, 2);
        if ((uint32_t)d16 >= hdr->dict_size) return -2;
        memcpy(entry, dp + (size_t)d16 * 4u, 4); return 0;
    }
}

#define QNC_READ_GUARD 16u

static int qnc_decode_tile_payload(const QncHeader *hdr, const uint8_t *in, const uint8_t *p, uint8_t *tile_out) {
    const uint8_t *tile0 = p;
    if (hdr->channels == 3) {
        return qnc_decode_rgb8_tile_body(hdr, in, tile0, p, tile_out) ? 0 : -2;
    } else if (hdr->channels == 4) {
        QncRgbaMode amode = (QncRgbaMode)(*p++);
        if (amode == QNC_RGBA_SOLID_RGBA) {
            uint8_t r = p[0], g = p[1], b = p[2], a = p[3], row[128];
            for (int i = 0; i < 32; i++) { row[i*4] = r; row[i*4+1] = g; row[i*4+2] = b; row[i*4+3] = a; }
            for (int y = 0; y < 32; y++) memcpy(tile_out + y * 128, row, 128);
        } else if (amode == QNC_RGBA_OPAQUE) {
            uint8_t rgb_tile[1024 * 3];
            if (!qnc_decode_rgb8_tile_body(hdr, in, tile0, p, rgb_tile)) return -2;
            for (int i = 0; i < 1024; i++) {
                tile_out[i*4+0] = rgb_tile[i*3+0]; tile_out[i*4+1] = rgb_tile[i*3+1];
                tile_out[i*4+2] = rgb_tile[i*3+2]; tile_out[i*4+3] = 255u;
            }
        } else if (amode == QNC_RGBA_FULL) {
            int16_t acoeffs[1024], alpha16[1024], adc = 0; size_t n;
            if (!(n = qnc_decode_plane_i16(p, &adc, acoeffs))) return -2;
            p += n;
            if ((size_t)(p - tile0) > QNC_TILE_PAYLOAD_MAX) return -2;
            qnc_med4rb_3l_inv_i16(acoeffs, adc, alpha16);
            uint8_t rgb_tile[1024 * 3];
            if (!qnc_decode_rgb8_tile_body(hdr, in, tile0, p, rgb_tile)) return -2;
            for (int i = 0; i < 1024; i++) {
                tile_out[i*4+0] = rgb_tile[i*3+0]; tile_out[i*4+1] = rgb_tile[i*3+1];
                tile_out[i*4+2] = rgb_tile[i*3+2]; tile_out[i*4+3] = (uint8_t)alpha16[i];
            }
        } else {
            return -2;
        }
    } else if (hdr->bit_depth == 8) {
        int16_t coeffs[1024], plane16[1024], dc = 0;
        if (!qnc_decode_plane_i16(p, &dc, coeffs)) return -2;
        qnc_med4rb_3l_inv_i16(coeffs, dc, plane16);
        for (int i = 0; i < 1024; i++) tile_out[i] = (uint8_t)plane16[i];
    } else {
        int32_t coeffs[1024], plane32[1024];
        if (!qnc_decode_plane_i32(p, coeffs)) return -2;
        qnc_cubicrb_3l_inv_i32(coeffs, plane32);
        uint16_t *d16 = (uint16_t *)tile_out;
        for (int i = 0; i < 1024; i++) d16[i] = (uint16_t)plane32[i];
    }
    return 0;
}

#if defined(_MSC_VER) && !defined(__clang__)
#define QNC_NOINLINE __declspec(noinline)
#else
#define QNC_NOINLINE __attribute__((noinline))
#endif

static inline size_t qnc_rgb8_window_needed(uint8_t cmode) {
    if (cmode == (uint8_t)QNC_COLOR_OS_MONOID_GPAL || cmode == (uint8_t)QNC_COLOR_OS_MONOID) return QNC_OS_MONOID_REACH;
    if (cmode == (uint8_t)QNC_COLOR_RGB_ROWXOR) return QNC_RGB_ROWXOR_REACH;
    if (cmode == (uint8_t)QNC_COLOR_YCOCG3 || cmode == (uint8_t)QNC_COLOR_FRACSL3Z) return QNC_TILE_WINDOW;
    return 1u;
}

static inline size_t qnc_tile_window_needed(const QncHeader *hdr, const uint8_t *src, size_t avail) {
    if (hdr->channels == 1) return QNC_PLANE_REACH;
    if (hdr->channels == 3) return qnc_rgb8_window_needed(src[0]);
    uint8_t amode = src[0];
    if (amode == (uint8_t)QNC_RGBA_SOLID_RGBA) return 5u;
    if (amode == (uint8_t)QNC_RGBA_OPAQUE) {
        if (avail < 2u) return QNC_TILE_WINDOW;
        size_t w = qnc_rgb8_window_needed(src[1]);
        return (w == QNC_TILE_WINDOW) ? QNC_TILE_WINDOW : (1u + w);
    }
    if (amode == (uint8_t)QNC_RGBA_FULL) return QNC_TILE_WINDOW;
    return 1u;
}

typedef struct {
    size_t  base;
    size_t  padded_len;
    int     ready;
    uint8_t buf[QNC_TILE_WINDOW * 2u + QNC_READ_GUARD];
} QncTailCache;

static QNC_NOINLINE int qnc_decode_tile_tail(const QncHeader *hdr, const uint8_t *in, const uint8_t *src,
                                             size_t avail, size_t need, uint8_t *tile_out) {
    uint8_t tail[QNC_TILE_WINDOW + QNC_READ_GUARD];
    memcpy(tail, src, avail);
    memset(tail + avail, 0, need + QNC_READ_GUARD - avail);
    return qnc_decode_tile_payload(hdr, in, tail, tile_out);
}

static QNC_NOINLINE int qnc_decode_tile_tail_cached(const QncHeader *hdr, const uint8_t *in,
                                                    size_t off, size_t avail, size_t need,
                                                    uint8_t *tile_out, QncTailCache *tc) {
    if (tc) {
        if (!tc->ready) {
            tc->base = off;
            memcpy(tc->buf, in + off, avail);
            memset(tc->buf + avail, 0, need + QNC_READ_GUARD);
            tc->padded_len = avail + need;
            tc->ready = 1;
            return qnc_decode_tile_payload(hdr, in, tc->buf, tile_out);
        }
        if (off >= tc->base) {
            size_t rel = off - tc->base;
            if (rel + need <= tc->padded_len) {
                return qnc_decode_tile_payload(hdr, in, tc->buf + rel, tile_out);
            }
        }
    }
    return qnc_decode_tile_tail(hdr, in, in + off, avail, need, tile_out);
}

static int qnc_decode_tile_entry_ex(const uint8_t *in, size_t in_len, const QncHeader *hdr,
                                    uint32_t entry, uint8_t *tile_out, QncTailCache *tc) {
    if (entry & 0x80000000u) {
        if (hdr->channels == 3) {
            uint8_t r = (uint8_t)((entry >> 16) & 255u), g = (uint8_t)((entry >> 8) & 255u), b = (uint8_t)(entry & 255u), row[96];
            for (int i = 0; i < 32; i++) { row[i*3] = r; row[i*3+1] = g; row[i*3+2] = b; }
            for (int y = 0; y < 32; y++) memcpy(tile_out + y * 96, row, 96);
        } else if (hdr->channels == 4) {
            uint8_t r = (uint8_t)((entry >> 16) & 255u), g = (uint8_t)((entry >> 8) & 255u), b = (uint8_t)(entry & 255u), row[128];
            for (int i = 0; i < 32; i++) { row[i*4] = r; row[i*4+1] = g; row[i*4+2] = b; row[i*4+3] = 255u; }
            for (int y = 0; y < 32; y++) memcpy(tile_out + y * 128, row, 128);
        } else if (hdr->bit_depth == 8) {
            memset(tile_out, (int)(entry & 255u), 1024);
        } else {
            uint16_t v = (uint16_t)(entry & 0xFFFFu), *d16 = (uint16_t *)tile_out;
            for (int i = 0; i < 1024; i++) d16[i] = v;
        }
        return 0;
    }
    size_t off = (size_t)hdr->payload_offset + (entry & 0x3FFFFFFFu);
    int rc = -2;
    if (off < in_len) {
        size_t avail = in_len - off;
        size_t need = qnc_tile_window_needed(hdr, in + off, avail);
        rc = (avail >= need) ? qnc_decode_tile_payload(hdr, in, in + off, tile_out)
                             : qnc_decode_tile_tail_cached(hdr, in, off, avail, need, tile_out, tc);
    }
    if (rc != 0) memset(tile_out, 0, (size_t)1024 * (size_t)hdr->channels * (size_t)(hdr->bit_depth / 8));
    return rc;
}

static inline int qnc_decode_tile_entry(const uint8_t *in, size_t in_len, const QncHeader *hdr,
                                        uint32_t entry, uint8_t *tile_out) {
    return qnc_decode_tile_entry_ex(in, in_len, hdr, entry, tile_out, NULL);
}

int quincet_decode(const uint8_t *in, size_t in_len, uint8_t *out_raw, size_t out_cap) {
    quincet_init();
    if (!in || !out_raw) return -1;
    QncHeader hdr; int hrc = qnc_check_header(in, in_len, &hdr);
    if (hrc != 0) return hrc;
    int width = (int)hdr.width, height = (int)hdr.height;
    int tiles_x = (width + 31) / 32, tiles_y = (height + 31) / 32, n_tiles = tiles_x * tiles_y;
    int bpp_bytes = hdr.channels * (hdr.bit_depth / 8);
    size_t raw_need = (size_t)width * (size_t)height * (size_t)bpp_bytes;
    if (out_cap < raw_need) return -1;
    size_t row_bytes = (size_t)32 * (size_t)bpp_bytes;
    size_t stride = (size_t)width * (size_t)bpp_bytes;
    uint8_t tile_buf[1024 * 4];
    QncTailCache tc;
    tc.ready = 0;
    int32_t first_tid[256];
    int use_dict8_cache = (hdr.dir_mode == QUINCET_DIR_DICT8 || hdr.dir_mode == QUINCET_DIR_D8U16);
    if (use_dict8_cache) for (int i = 0; i < 256; i++) first_tid[i] = -1;

    const uint8_t *dp = in + sizeof(QncHeader) + (size_t)hdr.gpal_count * 3u;
    const uint8_t *idx8 = NULL, *sp = NULL, *d16 = NULL;
    uint32_t n_sol = 0;
    if (hdr.dir_mode == QUINCET_DIR_DICT8) {
        idx8 = dp + (size_t)hdr.dict_size * 4u;
    } else if (hdr.dir_mode == QUINCET_DIR_D8U16) {
        n_sol = dp[0]; sp = dp + 1u; d16 = sp + (size_t)n_sol * 4u; idx8 = d16 + (size_t)hdr.dict_size * 2u;
    }

    for (int tid = 0; tid < n_tiles; tid++) {
        int ty = tid / tiles_x, tx = tid % tiles_x;
        int x0 = tx * 32, y0 = ty * 32;
        int xlim = (x0 + 32 <= width) ? 32 : (width - x0);
        int ylim = (y0 + 32 <= height) ? 32 : (height - y0);
        size_t copy_bytes = (size_t)xlim * (size_t)bpp_bytes;
        uint8_t *dst = out_raw + (size_t)y0 * stride + (size_t)x0 * (size_t)bpp_bytes;

        uint32_t entry;
        if (use_dict8_cache) {
            uint8_t d = idx8[tid];
            if (first_tid[d] >= 0) {
                int ft = first_tid[d], fty = ft / tiles_x, ftx = ft % tiles_x;
                const uint8_t *src = out_raw + (size_t)(fty * 32) * stride + (size_t)(ftx * 32) * (size_t)bpp_bytes;
                for (int r = 0; r < ylim; r++) memcpy(dst + (size_t)r * stride, src + (size_t)r * stride, copy_bytes);
                continue;
            }
            if ((uint32_t)d >= hdr.dict_size) return -2;
            if (xlim == 32 && ylim == 32) first_tid[d] = tid;
            if (hdr.dir_mode == QUINCET_DIR_D8U16) {
                uint16_t e16; memcpy(&e16, d16 + (size_t)d * 2u, 2);
                if (e16 & 0x8000u) {
                    if ((uint32_t)(e16 & 0x7FFFu) >= n_sol) return -2;
                    memcpy(&entry, sp + (size_t)(e16 & 0x7FFFu) * 4u, 4);
                } else {
                    entry = (uint32_t)e16;
                }
            } else {
                memcpy(&entry, dp + (size_t)d * 4u, 4);
            }
        } else {
            if (qnc_lookup_tile_entry(in, &hdr, tid, &entry) != 0) return -2;
        }
        if (qnc_decode_tile_entry_ex(in, in_len, &hdr, entry, tile_buf, &tc) != 0) return -2;
        for (int r = 0; r < ylim; r++) memcpy(dst + (size_t)r * stride, tile_buf + (size_t)r * row_bytes, copy_bytes);
    }
    return 0;
}

int quincet_decode_tile(const uint8_t *in, size_t in_len, int tx, int ty, uint8_t *tile_out) {
    quincet_init();
    if (!in || !tile_out) return -1;
    QncHeader hdr; int hrc = qnc_check_header(in, in_len, &hdr);
    if (hrc != 0) return hrc;
    int tiles_x = ((int)hdr.width + 31) / 32, tiles_y = ((int)hdr.height + 31) / 32;
    if (tx < 0 || ty < 0 || tx >= tiles_x || ty >= tiles_y) return -1;
    uint32_t entry;
    if (qnc_lookup_tile_entry(in, &hdr, ty * tiles_x + tx, &entry) != 0) return -2;
    return qnc_decode_tile_entry(in, in_len, &hdr, entry, tile_out);
}

int quincet_decode_crop(const uint8_t *in, size_t in_len, int cx, int cy, int cw, int ch, uint8_t *crop_out) {
    quincet_init();
    if (!in || !crop_out || cw <= 0 || ch <= 0) return -1;
    QncHeader hdr; int hrc = qnc_check_header(in, in_len, &hdr);
    if (hrc != 0) return hrc;
    if (cx < 0 || cy < 0 || cx > (int)hdr.width || cy > (int)hdr.height ||
        cw > (int)hdr.width - cx || ch > (int)hdr.height - cy) return -1;
    int tiles_x = ((int)hdr.width + 31) / 32;
    int bpp_bytes = hdr.channels * (hdr.bit_depth / 8);
    int tx0 = cx / 32, ty0 = cy / 32, tx1 = (cx + cw - 1) / 32, ty1 = (cy + ch - 1) / 32;
    uint32_t entry;
    if (tx0 == tx1 && ty0 == ty1 && (cx & 31) == 0 && (cy & 31) == 0 && cw == 32 && ch == 32) {
        if (qnc_lookup_tile_entry(in, &hdr, ty0 * tiles_x + tx0, &entry) != 0) return -2;
        return qnc_decode_tile_entry(in, in_len, &hdr, entry, crop_out);
    }
    uint8_t tile_buf[1024 * 4];
    QncTailCache tc;
    tc.ready = 0;
    for (int ty = ty0; ty <= ty1; ty++) {
        for (int tx = tx0; tx <= tx1; tx++) {
            if (qnc_lookup_tile_entry(in, &hdr, ty * tiles_x + tx, &entry) != 0) return -2;
            if (qnc_decode_tile_entry_ex(in, in_len, &hdr, entry, tile_buf, &tc) != 0) return -2;
            int xs = (tx * 32 > cx) ? tx * 32 : cx;
            int xe = ((tx + 1) * 32 < cx + cw) ? (tx + 1) * 32 : (cx + cw);
            int ys = (ty * 32 > cy) ? ty * 32 : cy;
            int ye = ((ty + 1) * 32 < cy + ch) ? (ty + 1) * 32 : (cy + ch);
            size_t copy_w = (size_t)(xe - xs) * (size_t)bpp_bytes;
            for (int y = ys; y < ye; y++) {
                memcpy(crop_out + ((size_t)(y - cy) * (size_t)cw + (size_t)(xs - cx)) * (size_t)bpp_bytes,
                       tile_buf + ((size_t)(y - ty * 32) * 32u + (size_t)(xs - tx * 32)) * (size_t)bpp_bytes,
                       copy_w);
            }
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif
#endif
