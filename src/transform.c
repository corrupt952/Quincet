/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* === SIMD Capability Detection & Portable Vector Helpers === */

#define RWT_TLS_TILE_MAX_DIM (256u)
#define RWT_TLS_TILE_MAX_PIXELS (256u * 256u)
#define RWT_WAVELET_MAX_LEVELS_CAP (8)

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define RWT_HAS_NEON 1
#define RWT_HAS_AVX2 0
#define RWT_HAS_SSSE3 0
#define RWT_HAS_SSE2 0
#elif defined(__AVX2__)
#include <immintrin.h>
#define RWT_HAS_NEON 0
#define RWT_HAS_AVX2 1
#define RWT_HAS_SSSE3 1
#define RWT_HAS_SSE2 1
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#include <emmintrin.h>
#define RWT_HAS_NEON 0
#define RWT_HAS_AVX2 0
#define RWT_HAS_SSSE3 1
#define RWT_HAS_SSE2 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#define RWT_HAS_NEON 0
#define RWT_HAS_AVX2 0
#define RWT_HAS_SSSE3 0
#define RWT_HAS_SSE2 1
#else
#define RWT_HAS_NEON 0
#define RWT_HAS_AVX2 0
#define RWT_HAS_SSSE3 0
#define RWT_HAS_SSE2 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RWT_HAS_GNU_VEC 1
typedef int16_t  rwt_v8i16 __attribute__((vector_size(16), aligned(2)));
typedef uint16_t rwt_v8u16 __attribute__((vector_size(16), aligned(2)));
typedef int32_t  rwt_v4i32 __attribute__((vector_size(16), aligned(4)));
typedef float    rwt_v4f32 __attribute__((vector_size(16), aligned(4)));

#ifdef __cplusplus
#define RWT_SPLAT_V8I16(x) (rwt_v8i16{(int16_t)(x),(int16_t)(x),(int16_t)(x),(int16_t)(x),(int16_t)(x),(int16_t)(x),(int16_t)(x),(int16_t)(x)})
#define RWT_SPLAT_V4I32(x) (rwt_v4i32{(int32_t)(x),(int32_t)(x),(int32_t)(x),(int32_t)(x)})
#define RWT_SPLAT_V4F32(x) (rwt_v4f32{(float)(x),(float)(x),(float)(x),(float)(x)})
#else
#define RWT_SPLAT_V8I16(x) ((rwt_v8i16){(x),(x),(x),(x),(x),(x),(x),(x)})
#define RWT_SPLAT_V4I32(x) ((rwt_v4i32){(x),(x),(x),(x)})
#define RWT_SPLAT_V4F32(x) ((rwt_v4f32){(x),(x),(x),(x)})
#endif

static inline rwt_v8i16 rwt_load_v8i16(const int16_t *p) { rwt_v8i16 v; memcpy(&v, p, sizeof(v)); return v; }
static inline void rwt_store_v8i16(int16_t *p, rwt_v8i16 v) { memcpy(p, &v, sizeof(v)); }
static inline rwt_v4i32 rwt_load_v4i32(const int32_t *p) { rwt_v4i32 v; memcpy(&v, p, sizeof(v)); return v; }
static inline void rwt_store_v4i32(int32_t *p, rwt_v4i32 v) { memcpy(p, &v, sizeof(v)); }
static inline rwt_v4f32 rwt_load_v4f32(const float *p) { rwt_v4f32 v; memcpy(&v, p, sizeof(v)); return v; }
static inline void rwt_store_v4f32(float *p, rwt_v4f32 v) { memcpy(p, &v, sizeof(v)); }

/* Exact overflow-free floor((a + b) / 2), bit-identical to NEON vhaddq */
static inline rwt_v8i16 rwt_hadd_v8i16(rwt_v8i16 a, rwt_v8i16 b) {
    return (a & b) + ((a ^ b) >> 1);
}
static inline rwt_v8i16 rwt_add_v8i16(rwt_v8i16 a, rwt_v8i16 b) {
    return (rwt_v8i16)((rwt_v8u16)a + (rwt_v8u16)b);
}
static inline rwt_v8i16 rwt_sub_v8i16(rwt_v8i16 a, rwt_v8i16 b) {
    return (rwt_v8i16)((rwt_v8u16)a - (rwt_v8u16)b);
}
/* Exact overflow-free floor((a + b + 2) / 4) = floor((floor((a + b) / 2) + 1) / 2) */
static inline rwt_v8i16 rwt_upd53_v8i16(rwt_v8i16 a, rwt_v8i16 b) {
    const rwt_v8i16 one = RWT_SPLAT_V8I16(1);
    return rwt_hadd_v8i16(rwt_hadd_v8i16(a, b), one);
}
static inline rwt_v4i32 rwt_hadd_v4i32(rwt_v4i32 a, rwt_v4i32 b) {
    return (a & b) + ((a ^ b) >> 1);
}

static inline void rwt_deinterleave_v8i16(rwt_v8i16 lo, rwt_v8i16 hi, rwt_v8i16 *ev, rwt_v8i16 *od) {
#if defined(__clang__)
    *ev = __builtin_shufflevector(lo, hi, 0, 2, 4, 6, 8, 10, 12, 14);
    *od = __builtin_shufflevector(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15);
#else
    const rwt_v8i16 m_ev = {0, 2, 4, 6, 8, 10, 12, 14};
    const rwt_v8i16 m_od = {1, 3, 5, 7, 9, 11, 13, 15};
    *ev = __builtin_shuffle(lo, hi, m_ev);
    *od = __builtin_shuffle(lo, hi, m_od);
#endif
}

static inline void rwt_interleave_v8i16(rwt_v8i16 a, rwt_v8i16 b, rwt_v8i16 *out_lo, rwt_v8i16 *out_hi) {
#if defined(__clang__)
    *out_lo = __builtin_shufflevector(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
    *out_hi = __builtin_shufflevector(a, b, 4, 12, 5, 13, 6, 14, 7, 15);
#else
    const rwt_v8i16 m_lo = {0, 8, 1, 9, 2, 10, 3, 11};
    const rwt_v8i16 m_hi = {4, 12, 5, 13, 6, 14, 7, 15};
    *out_lo = __builtin_shuffle(a, b, m_lo);
    *out_hi = __builtin_shuffle(a, b, m_hi);
#endif
}

static inline void rwt_deinterleave_v4f32(rwt_v4f32 lo, rwt_v4f32 hi, rwt_v4f32 *ev, rwt_v4f32 *od) {
#if defined(__clang__)
    *ev = __builtin_shufflevector(lo, hi, 0, 2, 4, 6);
    *od = __builtin_shufflevector(lo, hi, 1, 3, 5, 7);
#else
    const rwt_v4i32 m_ev = {0, 2, 4, 6};
    const rwt_v4i32 m_od = {1, 3, 5, 7};
    *ev = __builtin_shuffle(lo, hi, m_ev);
    *od = __builtin_shuffle(lo, hi, m_od);
#endif
}

static inline void rwt_interleave_v4f32(rwt_v4f32 a, rwt_v4f32 b, rwt_v4f32 *out_lo, rwt_v4f32 *out_hi) {
#if defined(__clang__)
    *out_lo = __builtin_shufflevector(a, b, 0, 4, 1, 5);
    *out_hi = __builtin_shufflevector(a, b, 2, 6, 3, 7);
#else
    const rwt_v4i32 m_lo = {0, 4, 1, 5};
    const rwt_v4i32 m_hi = {2, 6, 3, 7};
    *out_lo = __builtin_shuffle(a, b, m_lo);
    *out_hi = __builtin_shuffle(a, b, m_hi);
#endif
}

static inline void rwt_deinterleave_v4i32(rwt_v4i32 lo, rwt_v4i32 hi, rwt_v4i32 *ev, rwt_v4i32 *od) {
#if defined(__clang__)
    *ev = __builtin_shufflevector(lo, hi, 0, 2, 4, 6);
    *od = __builtin_shufflevector(lo, hi, 1, 3, 5, 7);
#else
    const rwt_v4i32 m_ev = {0, 2, 4, 6};
    const rwt_v4i32 m_od = {1, 3, 5, 7};
    *ev = __builtin_shuffle(lo, hi, m_ev);
    *od = __builtin_shuffle(lo, hi, m_od);
#endif
}

static inline void rwt_interleave_v4i32(rwt_v4i32 a, rwt_v4i32 b, rwt_v4i32 *out_lo, rwt_v4i32 *out_hi) {
#if defined(__clang__)
    *out_lo = __builtin_shufflevector(a, b, 0, 4, 1, 5);
    *out_hi = __builtin_shufflevector(a, b, 2, 6, 3, 7);
#else
    const rwt_v4i32 m_lo = {0, 4, 1, 5};
    const rwt_v4i32 m_hi = {2, 6, 3, 7};
    *out_lo = __builtin_shuffle(a, b, m_lo);
    *out_hi = __builtin_shuffle(a, b, m_hi);
#endif
}
#else
#define RWT_HAS_GNU_VEC 0
#endif

static inline uint8_t clamp_u8(int32_t v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static inline int16_t floor_div2(int32_t x) {
    return (int16_t)(x >> 1);
}

static inline int16_t floor_div4(int32_t x) {
    return (int16_t)(x >> 2);
}

/* === 8-bit YCoCg-R Color Transform (SPEC §1, §3) === */

void rwt_rgb_to_ycocg_r(
    const uint8_t *rgb,
    uint32_t width,
    uint32_t height,
    uint32_t stride_bytes,
    uint8_t channels,
    int16_t *y_out,
    int16_t *co_out,
    int16_t *cg_out,
    int16_t *a_out)
{
    if (channels == 1) {
        for (uint32_t row = 0; row < height; row++) {
            const uint8_t *src = rgb + (size_t)row * stride_bytes;
            int16_t *yp = y_out + (size_t)row * width;
            uint32_t x = 0;
#if RWT_HAS_NEON
            for (; x + 16 <= width; x += 16) {
                uint8x16_t v = vld1q_u8(src + x);
                vst1q_s16(yp + x,     vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))));
                vst1q_s16(yp + x + 8, vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(v))));
            }
#elif RWT_HAS_AVX2
            for (; x + 16 <= width; x += 16) {
                __m128i v = _mm_loadu_si128((const __m128i *)(src + x));
                _mm256_storeu_si256((__m256i *)(yp + x), _mm256_cvtepu8_epi16(v));
            }
#elif RWT_HAS_SSE2
            const __m128i zero = _mm_setzero_si128();
            for (; x + 16 <= width; x += 16) {
                __m128i v = _mm_loadu_si128((const __m128i *)(src + x));
                _mm_storeu_si128((__m128i *)(yp + x),     _mm_unpacklo_epi8(v, zero));
                _mm_storeu_si128((__m128i *)(yp + x + 8), _mm_unpackhi_epi8(v, zero));
            }
#endif
            for (; x < width; x++) yp[x] = (int16_t)src[x];
        }
        return;
    }
    for (uint32_t row = 0; row < height; row++) {
        const uint8_t *src = rgb + (size_t)row * stride_bytes;
        int16_t *yp = y_out + (size_t)row * width;
        int16_t *cop = co_out + (size_t)row * width;
        int16_t *cgp = cg_out + (size_t)row * width;
        int16_t *ap = a_out ? (a_out + (size_t)row * width) : NULL;

        uint32_t x = 0;
#if RWT_HAS_NEON
        if (channels == 3) {
            for (; x + 16 <= width; x += 16) {
                uint8x16x3_t px = vld3q_u8(src + x * 3);
                int16x8_t r0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[0])));
                int16x8_t g0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[1])));
                int16x8_t b0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[2])));
                int16x8_t co0 = vsubq_s16(r0, b0);
                int16x8_t t0 = vaddq_s16(b0, vshrq_n_s16(co0, 1));
                int16x8_t cg0 = vsubq_s16(g0, t0);
                int16x8_t y0 = vaddq_s16(t0, vshrq_n_s16(cg0, 1));
                vst1q_s16(yp + x, y0);
                vst1q_s16(cop + x, co0);
                vst1q_s16(cgp + x, cg0);

                int16x8_t r1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[0])));
                int16x8_t g1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[1])));
                int16x8_t b1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[2])));
                int16x8_t co1 = vsubq_s16(r1, b1);
                int16x8_t t1 = vaddq_s16(b1, vshrq_n_s16(co1, 1));
                int16x8_t cg1 = vsubq_s16(g1, t1);
                int16x8_t y1 = vaddq_s16(t1, vshrq_n_s16(cg1, 1));
                vst1q_s16(yp + x + 8, y1);
                vst1q_s16(cop + x + 8, co1);
                vst1q_s16(cgp + x + 8, cg1);
            }
        } else if (channels == 4) {
            for (; x + 16 <= width; x += 16) {
                uint8x16x4_t px = vld4q_u8(src + x * 4);
                int16x8_t r0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[0])));
                int16x8_t g0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[1])));
                int16x8_t b0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[2])));
                int16x8_t co0 = vsubq_s16(r0, b0);
                int16x8_t t0 = vaddq_s16(b0, vshrq_n_s16(co0, 1));
                int16x8_t cg0 = vsubq_s16(g0, t0);
                int16x8_t y0 = vaddq_s16(t0, vshrq_n_s16(cg0, 1));
                vst1q_s16(yp + x, y0);
                vst1q_s16(cop + x, co0);
                vst1q_s16(cgp + x, cg0);

                int16x8_t r1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[0])));
                int16x8_t g1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[1])));
                int16x8_t b1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[2])));
                int16x8_t co1 = vsubq_s16(r1, b1);
                int16x8_t t1 = vaddq_s16(b1, vshrq_n_s16(co1, 1));
                int16x8_t cg1 = vsubq_s16(g1, t1);
                int16x8_t y1 = vaddq_s16(t1, vshrq_n_s16(cg1, 1));
                vst1q_s16(yp + x + 8, y1);
                vst1q_s16(cop + x + 8, co1);
                vst1q_s16(cgp + x + 8, cg1);

                if (ap) {
                    vst1q_s16(ap + x, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px.val[3]))));
                    vst1q_s16(ap + x + 8, vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px.val[3]))));
                }
            }
        }
#elif RWT_HAS_AVX2
        if (channels == 3) {
            const __m128i sh_r0 = _mm_setr_epi8( 0, 3, 6, 9,12,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            const __m128i sh_r1 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1, 2, 5, 8,11,14,-1,-1,-1,-1,-1);
            const __m128i sh_r2 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 1, 4, 7,10,13);
            const __m128i sh_g0 = _mm_setr_epi8( 1, 4, 7,10,13,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            const __m128i sh_g1 = _mm_setr_epi8(-1,-1,-1,-1,-1, 0, 3, 6, 9,12,15,-1,-1,-1,-1,-1);
            const __m128i sh_g2 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 2, 5, 8,11,14);
            const __m128i sh_b0 = _mm_setr_epi8( 2, 5, 8,11,14,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            const __m128i sh_b1 = _mm_setr_epi8(-1,-1,-1,-1,-1, 1, 4, 7,10,13,-1,-1,-1,-1,-1,-1);
            const __m128i sh_b2 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0, 3, 6, 9,12,15);
            for (; x + 16 <= width; x += 16) {
                __m128i v0 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 3));
                __m128i v1 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 3 + 16));
                __m128i v2 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 3 + 32));
                __m128i r_u8 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, sh_r0), _mm_shuffle_epi8(v1, sh_r1)), _mm_shuffle_epi8(v2, sh_r2));
                __m128i g_u8 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, sh_g0), _mm_shuffle_epi8(v1, sh_g1)), _mm_shuffle_epi8(v2, sh_g2));
                __m128i b_u8 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, sh_b0), _mm_shuffle_epi8(v1, sh_b1)), _mm_shuffle_epi8(v2, sh_b2));
                __m256i r  = _mm256_cvtepu8_epi16(r_u8);
                __m256i g  = _mm256_cvtepu8_epi16(g_u8);
                __m256i b  = _mm256_cvtepu8_epi16(b_u8);
                __m256i co = _mm256_sub_epi16(r, b);
                __m256i t  = _mm256_add_epi16(b, _mm256_srai_epi16(co, 1));
                __m256i cg = _mm256_sub_epi16(g, t);
                __m256i y  = _mm256_add_epi16(t, _mm256_srai_epi16(cg, 1));
                _mm256_storeu_si256((__m256i *)(yp + x), y);
                _mm256_storeu_si256((__m256i *)(cop + x), co);
                _mm256_storeu_si256((__m256i *)(cgp + x), cg);
            }
        } else if (channels == 4) {
            const __m256i shuf_deint = _mm256_setr_epi8(
                0, 4,  8, 12,  1, 5,  9, 13,  2, 6, 10, 14,  3, 7, 11, 15,
                0, 4,  8, 12,  1, 5,  9, 13,  2, 6, 10, 14,  3, 7, 11, 15
            );
            for (; x + 16 <= width; x += 16) {
                __m256i p0 = _mm256_loadu_si256((const __m256i *)(src + (size_t)x * 4));
                __m256i p1 = _mm256_loadu_si256((const __m256i *)(src + (size_t)x * 4 + 32));
                __m256i q0 = _mm256_shuffle_epi8(p0, shuf_deint);
                __m256i q1 = _mm256_shuffle_epi8(p1, shuf_deint);
                __m256i t0 = _mm256_permute2x128_si256(q0, q1, 0x20);
                __m256i t1 = _mm256_permute2x128_si256(q0, q1, 0x31);
                __m256i rg = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(t0, t1), 0xD8);
                __m256i ba = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(t0, t1), 0xD8);
                __m256i r  = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rg));
                __m256i g  = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rg, 1));
                __m256i b  = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ba));
                __m256i co = _mm256_sub_epi16(r, b);
                __m256i t  = _mm256_add_epi16(b, _mm256_srai_epi16(co, 1));
                __m256i cg = _mm256_sub_epi16(g, t);
                __m256i y  = _mm256_add_epi16(t, _mm256_srai_epi16(cg, 1));
                _mm256_storeu_si256((__m256i *)(yp + x), y);
                _mm256_storeu_si256((__m256i *)(cop + x), co);
                _mm256_storeu_si256((__m256i *)(cgp + x), cg);
                if (ap) {
                    __m256i a = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(ba, 1));
                    _mm256_storeu_si256((__m256i *)(ap + x), a);
                }
            }
        }
#elif RWT_HAS_SSE2
        if (channels == 3) {
#if RWT_HAS_SSSE3
            const __m128i zero = _mm_setzero_si128();
            const __m128i sh_r0 = _mm_setr_epi8( 0, 3, 6, 9,12,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            const __m128i sh_r1 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1, 2, 5, 8,11,14,-1,-1,-1,-1,-1);
            const __m128i sh_r2 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 1, 4, 7,10,13);
            const __m128i sh_g0 = _mm_setr_epi8( 1, 4, 7,10,13,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            const __m128i sh_g1 = _mm_setr_epi8(-1,-1,-1,-1,-1, 0, 3, 6, 9,12,15,-1,-1,-1,-1,-1);
            const __m128i sh_g2 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 2, 5, 8,11,14);
            const __m128i sh_b0 = _mm_setr_epi8( 2, 5, 8,11,14,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
            const __m128i sh_b1 = _mm_setr_epi8(-1,-1,-1,-1,-1, 1, 4, 7,10,13,-1,-1,-1,-1,-1,-1);
            const __m128i sh_b2 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0, 3, 6, 9,12,15);
            for (; x + 16 <= width; x += 16) {
                __m128i v0 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 3));
                __m128i v1 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 3 + 16));
                __m128i v2 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 3 + 32));
                __m128i r_u8 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, sh_r0), _mm_shuffle_epi8(v1, sh_r1)), _mm_shuffle_epi8(v2, sh_r2));
                __m128i g_u8 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, sh_g0), _mm_shuffle_epi8(v1, sh_g1)), _mm_shuffle_epi8(v2, sh_g2));
                __m128i b_u8 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, sh_b0), _mm_shuffle_epi8(v1, sh_b1)), _mm_shuffle_epi8(v2, sh_b2));
                __m128i r0 = _mm_unpacklo_epi8(r_u8, zero);
                __m128i g0 = _mm_unpacklo_epi8(g_u8, zero);
                __m128i b0 = _mm_unpacklo_epi8(b_u8, zero);
                __m128i co0 = _mm_sub_epi16(r0, b0);
                __m128i t0  = _mm_add_epi16(b0, _mm_srai_epi16(co0, 1));
                __m128i cg0 = _mm_sub_epi16(g0, t0);
                __m128i y0  = _mm_add_epi16(t0, _mm_srai_epi16(cg0, 1));
                _mm_storeu_si128((__m128i *)(yp + x), y0);
                _mm_storeu_si128((__m128i *)(cop + x), co0);
                _mm_storeu_si128((__m128i *)(cgp + x), cg0);

                __m128i r1 = _mm_unpackhi_epi8(r_u8, zero);
                __m128i g1 = _mm_unpackhi_epi8(g_u8, zero);
                __m128i b1 = _mm_unpackhi_epi8(b_u8, zero);
                __m128i co1 = _mm_sub_epi16(r1, b1);
                __m128i t1  = _mm_add_epi16(b1, _mm_srai_epi16(co1, 1));
                __m128i cg1 = _mm_sub_epi16(g1, t1);
                __m128i y1  = _mm_add_epi16(t1, _mm_srai_epi16(cg1, 1));
                _mm_storeu_si128((__m128i *)(yp + x + 8), y1);
                _mm_storeu_si128((__m128i *)(cop + x + 8), co1);
                _mm_storeu_si128((__m128i *)(cgp + x + 8), cg1);
            }
#else
            for (; x + 8 <= width; x += 8) {
                const uint8_t *p = src + (size_t)x * 3;
                __m128i r0 = _mm_setr_epi16(p[0], p[3], p[6], p[9], p[12], p[15], p[18], p[21]);
                __m128i g0 = _mm_setr_epi16(p[1], p[4], p[7], p[10], p[13], p[16], p[19], p[22]);
                __m128i b0 = _mm_setr_epi16(p[2], p[5], p[8], p[11], p[14], p[17], p[20], p[23]);
                __m128i co0 = _mm_sub_epi16(r0, b0);
                __m128i t0  = _mm_add_epi16(b0, _mm_srai_epi16(co0, 1));
                __m128i cg0 = _mm_sub_epi16(g0, t0);
                __m128i y0  = _mm_add_epi16(t0, _mm_srai_epi16(cg0, 1));
                _mm_storeu_si128((__m128i *)(yp + x), y0);
                _mm_storeu_si128((__m128i *)(cop + x), co0);
                _mm_storeu_si128((__m128i *)(cgp + x), cg0);
            }
#endif
        } else if (channels == 4) {
            const __m128i zero = _mm_setzero_si128();
            for (; x + 8 <= width; x += 8) {
                __m128i p0 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 4));
                __m128i p1 = _mm_loadu_si128((const __m128i *)(src + (size_t)x * 4 + 16));
                __m128i m0 = _mm_unpacklo_epi8(p0, p1);
                __m128i m1 = _mm_unpackhi_epi8(p0, p1);
                __m128i n0 = _mm_unpacklo_epi8(m0, m1);
                __m128i n1 = _mm_unpackhi_epi8(m0, m1);
                __m128i rg = _mm_unpacklo_epi8(n0, n1);
                __m128i ba = _mm_unpackhi_epi8(n0, n1);
                __m128i r  = _mm_unpacklo_epi8(rg, zero);
                __m128i g  = _mm_unpackhi_epi8(rg, zero);
                __m128i b  = _mm_unpacklo_epi8(ba, zero);
                __m128i co = _mm_sub_epi16(r, b);
                __m128i t  = _mm_add_epi16(b, _mm_srai_epi16(co, 1));
                __m128i cg = _mm_sub_epi16(g, t);
                __m128i y  = _mm_add_epi16(t, _mm_srai_epi16(cg, 1));
                _mm_storeu_si128((__m128i *)(yp + x), y);
                _mm_storeu_si128((__m128i *)(cop + x), co);
                _mm_storeu_si128((__m128i *)(cgp + x), cg);
                if (ap) {
                    _mm_storeu_si128((__m128i *)(ap + x), _mm_unpackhi_epi8(ba, zero));
                }
            }
        }
#endif
        for (; x < width; x++) {
            const uint8_t *p = src + (size_t)x * channels;
            int16_t r = (int16_t)p[0];
            int16_t g = (int16_t)p[1];
            int16_t b = (int16_t)p[2];
            int16_t co = (int16_t)(r - b);
            int16_t t = (int16_t)(b + floor_div2(co));
            int16_t cg = (int16_t)(g - t);
            int16_t y = (int16_t)(t + floor_div2(cg));
            yp[x] = y;
            cop[x] = co;
            cgp[x] = cg;
            if (ap) ap[x] = (int16_t)p[3];
        }
    }
}

void rwt_ycocg_r_to_rgb(
    const int16_t *y_in,
    const int16_t *co_in,
    const int16_t *cg_in,
    const int16_t *a_in,
    uint32_t width,
    uint32_t height,
    uint32_t stride_bytes,
    uint8_t channels,
    uint8_t *rgb_out)
{
    if (channels == 1) {
        for (uint32_t row = 0; row < height; row++) {
            const int16_t *yp = y_in + (size_t)row * width;
            uint8_t *dst = rgb_out + (size_t)row * stride_bytes;
            uint32_t x = 0;
#if RWT_HAS_NEON
            for (; x + 16 <= width; x += 16) {
                uint8x8_t lo = vqmovun_s16(vld1q_s16(yp + x));
                uint8x8_t hi = vqmovun_s16(vld1q_s16(yp + x + 8));
                vst1q_u8(dst + x, vcombine_u8(lo, hi));
            }
#elif RWT_HAS_SSE2
            for (; x + 16 <= width; x += 16) {
                __m128i lo = _mm_loadu_si128((const __m128i *)(yp + x));
                __m128i hi = _mm_loadu_si128((const __m128i *)(yp + x + 8));
                _mm_storeu_si128((__m128i *)(dst + x), _mm_packus_epi16(lo, hi));
            }
#endif
            for (; x < width; x++) dst[x] = clamp_u8(yp[x]);
        }
        return;
    }
    for (uint32_t row = 0; row < height; row++) {
        const int16_t *yp = y_in + (size_t)row * width;
        const int16_t *cop = co_in + (size_t)row * width;
        const int16_t *cgp = cg_in + (size_t)row * width;
        const int16_t *ap = a_in ? (a_in + (size_t)row * width) : NULL;
        uint8_t *dst = rgb_out + (size_t)row * stride_bytes;

        uint32_t x = 0;
#if RWT_HAS_NEON
        if (channels == 3) {
            for (; x + 16 <= width; x += 16) {
                int16x8_t y0 = vld1q_s16(yp + x);
                int16x8_t co0 = vld1q_s16(cop + x);
                int16x8_t cg0 = vld1q_s16(cgp + x);
                int16x8_t t0 = vsubq_s16(y0, vshrq_n_s16(cg0, 1));
                int16x8_t g0 = vaddq_s16(cg0, t0);
                int16x8_t b0 = vsubq_s16(t0, vshrq_n_s16(co0, 1));
                int16x8_t r0 = vaddq_s16(b0, co0);

                int16x8_t y1 = vld1q_s16(yp + x + 8);
                int16x8_t co1 = vld1q_s16(cop + x + 8);
                int16x8_t cg1 = vld1q_s16(cgp + x + 8);
                int16x8_t t1 = vsubq_s16(y1, vshrq_n_s16(cg1, 1));
                int16x8_t g1 = vaddq_s16(cg1, t1);
                int16x8_t b1 = vsubq_s16(t1, vshrq_n_s16(co1, 1));
                int16x8_t r1 = vaddq_s16(b1, co1);

                uint8x16x3_t out;
                out.val[0] = vcombine_u8(vqmovun_s16(r0), vqmovun_s16(r1));
                out.val[1] = vcombine_u8(vqmovun_s16(g0), vqmovun_s16(g1));
                out.val[2] = vcombine_u8(vqmovun_s16(b0), vqmovun_s16(b1));
                vst3q_u8(dst + x * 3, out);
            }
        } else if (channels == 4) {
            uint8x16_t opaque = vdupq_n_u8(255);
            for (; x + 16 <= width; x += 16) {
                int16x8_t y0 = vld1q_s16(yp + x);
                int16x8_t co0 = vld1q_s16(cop + x);
                int16x8_t cg0 = vld1q_s16(cgp + x);
                int16x8_t t0 = vsubq_s16(y0, vshrq_n_s16(cg0, 1));
                int16x8_t g0 = vaddq_s16(cg0, t0);
                int16x8_t b0 = vsubq_s16(t0, vshrq_n_s16(co0, 1));
                int16x8_t r0 = vaddq_s16(b0, co0);

                int16x8_t y1 = vld1q_s16(yp + x + 8);
                int16x8_t co1 = vld1q_s16(cop + x + 8);
                int16x8_t cg1 = vld1q_s16(cgp + x + 8);
                int16x8_t t1 = vsubq_s16(y1, vshrq_n_s16(cg1, 1));
                int16x8_t g1 = vaddq_s16(cg1, t1);
                int16x8_t b1 = vsubq_s16(t1, vshrq_n_s16(co1, 1));
                int16x8_t r1 = vaddq_s16(b1, co1);

                uint8x16x4_t out;
                out.val[0] = vcombine_u8(vqmovun_s16(r0), vqmovun_s16(r1));
                out.val[1] = vcombine_u8(vqmovun_s16(g0), vqmovun_s16(g1));
                out.val[2] = vcombine_u8(vqmovun_s16(b0), vqmovun_s16(b1));
                out.val[3] = ap
                    ? vcombine_u8(vqmovun_s16(vld1q_s16(ap + x)), vqmovun_s16(vld1q_s16(ap + x + 8)))
                    : opaque;
                vst4q_u8(dst + x * 4, out);
            }
        }
#elif RWT_HAS_AVX2
        if (channels == 3) {
            const __m128i sh_r0 = _mm_setr_epi8( 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1, 5);
            const __m128i sh_g0 = _mm_setr_epi8(-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1);
            const __m128i sh_b0 = _mm_setr_epi8(-1,-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1);
            const __m128i sh_r1 = _mm_setr_epi8(-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10,-1);
            const __m128i sh_g1 = _mm_setr_epi8( 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10);
            const __m128i sh_b1 = _mm_setr_epi8(-1, 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1);
            const __m128i sh_r2 = _mm_setr_epi8(-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1,-1);
            const __m128i sh_g2 = _mm_setr_epi8(-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1);
            const __m128i sh_b2 = _mm_setr_epi8(10,-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15);
            for (; x + 16 <= width; x += 16) {
                __m256i y  = _mm256_loadu_si256((const __m256i *)(yp + x));
                __m256i co = _mm256_loadu_si256((const __m256i *)(cop + x));
                __m256i cg = _mm256_loadu_si256((const __m256i *)(cgp + x));
                __m256i t  = _mm256_sub_epi16(y, _mm256_srai_epi16(cg, 1));
                __m256i g  = _mm256_add_epi16(cg, t);
                __m256i b  = _mm256_sub_epi16(t, _mm256_srai_epi16(co, 1));
                __m256i r  = _mm256_add_epi16(b, co);
                __m128i r_u8 = _mm_packus_epi16(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
                __m128i g_u8 = _mm_packus_epi16(_mm256_castsi256_si128(g), _mm256_extracti128_si256(g, 1));
                __m128i b_u8 = _mm_packus_epi16(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
                __m128i o0 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r_u8, sh_r0), _mm_shuffle_epi8(g_u8, sh_g0)), _mm_shuffle_epi8(b_u8, sh_b0));
                __m128i o1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r_u8, sh_r1), _mm_shuffle_epi8(g_u8, sh_g1)), _mm_shuffle_epi8(b_u8, sh_b1));
                __m128i o2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r_u8, sh_r2), _mm_shuffle_epi8(g_u8, sh_g2)), _mm_shuffle_epi8(b_u8, sh_b2));
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 3), o0);
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 3 + 16), o1);
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 3 + 32), o2);
            }
        } else if (channels == 4) {
            const __m256i opaque16 = _mm256_set1_epi16(255);
            for (; x + 16 <= width; x += 16) {
                __m256i y  = _mm256_loadu_si256((const __m256i *)(yp + x));
                __m256i co = _mm256_loadu_si256((const __m256i *)(cop + x));
                __m256i cg = _mm256_loadu_si256((const __m256i *)(cgp + x));
                __m256i t  = _mm256_sub_epi16(y, _mm256_srai_epi16(cg, 1));
                __m256i g  = _mm256_add_epi16(cg, t);
                __m256i b  = _mm256_sub_epi16(t, _mm256_srai_epi16(co, 1));
                __m256i r  = _mm256_add_epi16(b, co);
                __m256i a  = ap ? _mm256_loadu_si256((const __m256i *)(ap + x)) : opaque16;
                __m256i rb = _mm256_packus_epi16(r, b);
                __m256i ga = _mm256_packus_epi16(g, a);
                __m256i rg_lo = _mm256_unpacklo_epi8(rb, ga);
                __m256i ba_hi = _mm256_unpackhi_epi8(rb, ga);
                __m256i p_lo  = _mm256_unpacklo_epi16(rg_lo, ba_hi);
                __m256i p_hi  = _mm256_unpackhi_epi16(rg_lo, ba_hi);
                __m256i out0  = _mm256_permute2x128_si256(p_lo, p_hi, 0x20);
                __m256i out1  = _mm256_permute2x128_si256(p_lo, p_hi, 0x31);
                _mm256_storeu_si256((__m256i *)(dst + (size_t)x * 4), out0);
                _mm256_storeu_si256((__m256i *)(dst + (size_t)x * 4 + 32), out1);
            }
        }
#elif RWT_HAS_SSE2
        if (channels == 3) {
#if RWT_HAS_SSSE3
            const __m128i sh_r0 = _mm_setr_epi8( 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1, 5);
            const __m128i sh_g0 = _mm_setr_epi8(-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1,-1);
            const __m128i sh_b0 = _mm_setr_epi8(-1,-1, 0,-1,-1, 1,-1,-1, 2,-1,-1, 3,-1,-1, 4,-1);
            const __m128i sh_r1 = _mm_setr_epi8(-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10,-1);
            const __m128i sh_g1 = _mm_setr_epi8( 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1,10);
            const __m128i sh_b1 = _mm_setr_epi8(-1, 5,-1,-1, 6,-1,-1, 7,-1,-1, 8,-1,-1, 9,-1,-1);
            const __m128i sh_r2 = _mm_setr_epi8(-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1,-1);
            const __m128i sh_g2 = _mm_setr_epi8(-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15,-1);
            const __m128i sh_b2 = _mm_setr_epi8(10,-1,-1,11,-1,-1,12,-1,-1,13,-1,-1,14,-1,-1,15);
            for (; x + 16 <= width; x += 16) {
                __m128i y0  = _mm_loadu_si128((const __m128i *)(yp + x));
                __m128i co0 = _mm_loadu_si128((const __m128i *)(cop + x));
                __m128i cg0 = _mm_loadu_si128((const __m128i *)(cgp + x));
                __m128i t0  = _mm_sub_epi16(y0, _mm_srai_epi16(cg0, 1));
                __m128i g0  = _mm_add_epi16(cg0, t0);
                __m128i b0  = _mm_sub_epi16(t0, _mm_srai_epi16(co0, 1));
                __m128i r0  = _mm_add_epi16(b0, co0);

                __m128i y1  = _mm_loadu_si128((const __m128i *)(yp + x + 8));
                __m128i co1 = _mm_loadu_si128((const __m128i *)(cop + x + 8));
                __m128i cg1 = _mm_loadu_si128((const __m128i *)(cgp + x + 8));
                __m128i t1  = _mm_sub_epi16(y1, _mm_srai_epi16(cg1, 1));
                __m128i g1  = _mm_add_epi16(cg1, t1);
                __m128i b1  = _mm_sub_epi16(t1, _mm_srai_epi16(co1, 1));
                __m128i r1  = _mm_add_epi16(b1, co1);

                __m128i r_u8 = _mm_packus_epi16(r0, r1);
                __m128i g_u8 = _mm_packus_epi16(g0, g1);
                __m128i b_u8 = _mm_packus_epi16(b0, b1);
                __m128i o0 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r_u8, sh_r0), _mm_shuffle_epi8(g_u8, sh_g0)), _mm_shuffle_epi8(b_u8, sh_b0));
                __m128i o1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r_u8, sh_r1), _mm_shuffle_epi8(g_u8, sh_g1)), _mm_shuffle_epi8(b_u8, sh_b1));
                __m128i o2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r_u8, sh_r2), _mm_shuffle_epi8(g_u8, sh_g2)), _mm_shuffle_epi8(b_u8, sh_b2));
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 3), o0);
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 3 + 16), o1);
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 3 + 32), o2);
            }
#else
            for (; x + 8 <= width; x += 8) {
                __m128i y0  = _mm_loadu_si128((const __m128i *)(yp + x));
                __m128i co0 = _mm_loadu_si128((const __m128i *)(cop + x));
                __m128i cg0 = _mm_loadu_si128((const __m128i *)(cgp + x));
                __m128i t0  = _mm_sub_epi16(y0, _mm_srai_epi16(cg0, 1));
                __m128i g0  = _mm_add_epi16(cg0, t0);
                __m128i b0  = _mm_sub_epi16(t0, _mm_srai_epi16(co0, 1));
                __m128i r0  = _mm_add_epi16(b0, co0);
                uint8_t rb[8], gb[8], bb[8];
                _mm_storel_epi64((__m128i *)rb, _mm_packus_epi16(r0, r0));
                _mm_storel_epi64((__m128i *)gb, _mm_packus_epi16(g0, g0));
                _mm_storel_epi64((__m128i *)bb, _mm_packus_epi16(b0, b0));
                uint8_t *p = dst + (size_t)x * 3;
                for (int k = 0; k < 8; k++) {
                    p[k * 3 + 0] = rb[k];
                    p[k * 3 + 1] = gb[k];
                    p[k * 3 + 2] = bb[k];
                }
            }
#endif
        } else if (channels == 4) {
            const __m128i opaque16 = _mm_set1_epi16(255);
            for (; x + 8 <= width; x += 8) {
                __m128i y  = _mm_loadu_si128((const __m128i *)(yp + x));
                __m128i co = _mm_loadu_si128((const __m128i *)(cop + x));
                __m128i cg = _mm_loadu_si128((const __m128i *)(cgp + x));
                __m128i t  = _mm_sub_epi16(y, _mm_srai_epi16(cg, 1));
                __m128i g  = _mm_add_epi16(cg, t);
                __m128i b  = _mm_sub_epi16(t, _mm_srai_epi16(co, 1));
                __m128i r  = _mm_add_epi16(b, co);
                __m128i a  = ap ? _mm_loadu_si128((const __m128i *)(ap + x)) : opaque16;
                __m128i rb = _mm_packus_epi16(r, b);
                __m128i ga = _mm_packus_epi16(g, a);
                __m128i rg = _mm_unpacklo_epi8(rb, ga);
                __m128i ba = _mm_unpackhi_epi8(rb, ga);
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 4),      _mm_unpacklo_epi16(rg, ba));
                _mm_storeu_si128((__m128i *)(dst + (size_t)x * 4 + 16), _mm_unpackhi_epi16(rg, ba));
            }
        }
#endif
        for (; x < width; x++) {
            int32_t y = yp[x];
            int32_t co = cop[x];
            int32_t cg = cgp[x];
            int32_t t = y - floor_div2(cg);
            int32_t g = cg + t;
            int32_t b = t - floor_div2(co);
            int32_t r = b + co;
            uint8_t *p = dst + (size_t)x * channels;
            p[0] = clamp_u8(r);
            p[1] = clamp_u8(g);
            p[2] = clamp_u8(b);
            if (channels == 4) {
                p[3] = ap ? clamp_u8(ap[x]) : 255;
            }
        }
    }
}

/* === Le Gall 5/3 Integer Lifting Wavelet (int16) (SPEC §1, §3) === */

static void lift53_forward_1d(int16_t *line, uint32_t n, int16_t *tmp) {
    if (n <= 1) return;
    uint32_t n_low = (n + 1) / 2;
    uint32_t n_high = n / 2;
    int16_t *low = tmp;
    int16_t *high = tmp + n_low;

    uint32_t i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 8 <= n_high; i += 8) {
        rwt_v8i16 ev, od;
        rwt_deinterleave_v8i16(rwt_load_v8i16(line + 2 * i), rwt_load_v8i16(line + 2 * i + 8), &ev, &od);
        rwt_store_v8i16(low + i, ev);
        rwt_store_v8i16(high + i, od);
    }
#endif
    for (; i < n_high; i++) {
        low[i] = line[2 * i];
        high[i] = line[2 * i + 1];
    }
    if (n_low > n_high) low[n_low - 1] = line[2 * (n_low - 1)];

    i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 8 < n_low && i + 8 <= n_high; i += 8) {
        rwt_v8i16 avg = rwt_hadd_v8i16(rwt_load_v8i16(low + i), rwt_load_v8i16(low + i + 1));
        rwt_store_v8i16(high + i, rwt_sub_v8i16(rwt_load_v8i16(high + i), avg));
    }
#endif
    for (; i < n_high; i++) {
        int32_t l0 = low[i];
        int32_t l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] = (int16_t)(high[i] - floor_div2(l0 + l1));
    }

    low[0] = (int16_t)(low[0] + floor_div4((int32_t)high[0] + (int32_t)high[0] + 2));
    i = 1;
#if RWT_HAS_GNU_VEC
    for (; i + 8 <= n_high; i += 8) {
        rwt_v8i16 upd = rwt_upd53_v8i16(rwt_load_v8i16(high + i - 1), rwt_load_v8i16(high + i));
        rwt_store_v8i16(low + i, rwt_add_v8i16(rwt_load_v8i16(low + i), upd));
    }
#endif
    for (; i < n_low; i++) {
        int32_t h0 = high[i - 1];
        int32_t h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] = (int16_t)(low[i] + floor_div4(h0 + h1 + 2));
    }

    memcpy(line, tmp, n * sizeof(int16_t));
}

static void lift53_inverse_1d(int16_t *line, uint32_t n, int16_t *tmp) {
    if (n <= 1) return;
    uint32_t n_low = (n + 1) / 2;
    uint32_t n_high = n / 2;
    int16_t *low = tmp;
    int16_t *high = tmp + n_low;

    memcpy(tmp, line, n * sizeof(int16_t));

    low[0] = (int16_t)(low[0] - floor_div4((int32_t)high[0] + (int32_t)high[0] + 2));
    uint32_t i = 1;
#if RWT_HAS_GNU_VEC
    for (; i + 8 <= n_high; i += 8) {
        rwt_v8i16 upd = rwt_upd53_v8i16(rwt_load_v8i16(high + i - 1), rwt_load_v8i16(high + i));
        rwt_store_v8i16(low + i, rwt_sub_v8i16(rwt_load_v8i16(low + i), upd));
    }
#endif
    for (; i < n_low; i++) {
        int32_t h0 = high[i - 1];
        int32_t h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] = (int16_t)(low[i] - floor_div4(h0 + h1 + 2));
    }

    i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 8 < n_low && i + 8 <= n_high; i += 8) {
        rwt_v8i16 avg = rwt_hadd_v8i16(rwt_load_v8i16(low + i), rwt_load_v8i16(low + i + 1));
        rwt_store_v8i16(high + i, rwt_add_v8i16(rwt_load_v8i16(high + i), avg));
    }
#endif
    for (; i < n_high; i++) {
        int32_t l0 = low[i];
        int32_t l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] = (int16_t)(high[i] + floor_div2(l0 + l1));
    }

    i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 8 <= n_high; i += 8) {
        rwt_v8i16 lo, hi;
        rwt_interleave_v8i16(rwt_load_v8i16(low + i), rwt_load_v8i16(high + i), &lo, &hi);
        rwt_store_v8i16(line + 2 * i, lo);
        rwt_store_v8i16(line + 2 * i + 8, hi);
    }
#endif
    for (; i < n_high; i++) {
        line[2 * i] = low[i];
        line[2 * i + 1] = high[i];
    }
    if (n_low > n_high) line[2 * (n_low - 1)] = low[n_low - 1];
}

static void lift53_forward_vertical(
    int16_t *plane,
    uint32_t stride,
    uint32_t w,
    uint32_t h,
    int16_t *scratch)
{
    if (h <= 1) return;
    uint32_t n_low = (h + 1) / 2;
    uint32_t n_high = h / 2;

#if RWT_HAS_GNU_VEC
    if (h <= RWT_TLS_TILE_MAX_DIM && w >= 16) {
        int16_t strip[RWT_TLS_TILE_MAX_DIM * 16];
        uint32_t x = 0;
        for (; x + 16 <= w; x += 16) {
            for (uint32_t r = 0; r < n_low; r++) {
                memcpy(strip + (size_t)r * 16, plane + (size_t)(2 * r) * stride + x, 16 * sizeof(int16_t));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                memcpy(strip + (size_t)(n_low + r) * 16, plane + (size_t)(2 * r + 1) * stride + x, 16 * sizeof(int16_t));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                const int16_t *l0 = strip + (size_t)r * 16;
                const int16_t *l1 = strip + (size_t)((r + 1 < n_low) ? (r + 1) : r) * 16;
                int16_t *hr = strip + (size_t)(n_low + r) * 16;
                rwt_store_v8i16(hr + 0, rwt_sub_v8i16(rwt_load_v8i16(hr + 0), rwt_hadd_v8i16(rwt_load_v8i16(l0 + 0), rwt_load_v8i16(l1 + 0))));
                rwt_store_v8i16(hr + 8, rwt_sub_v8i16(rwt_load_v8i16(hr + 8), rwt_hadd_v8i16(rwt_load_v8i16(l0 + 8), rwt_load_v8i16(l1 + 8))));
            }
            for (uint32_t r = 0; r < n_low; r++) {
                const int16_t *h0 = strip + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * 16;
                const int16_t *h1 = strip + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * 16;
                int16_t *lr = strip + (size_t)r * 16;
                rwt_store_v8i16(lr + 0, rwt_add_v8i16(rwt_load_v8i16(lr + 0), rwt_upd53_v8i16(rwt_load_v8i16(h0 + 0), rwt_load_v8i16(h1 + 0))));
                rwt_store_v8i16(lr + 8, rwt_add_v8i16(rwt_load_v8i16(lr + 8), rwt_upd53_v8i16(rwt_load_v8i16(h0 + 8), rwt_load_v8i16(h1 + 8))));
            }
            for (uint32_t r = 0; r < h; r++) {
                memcpy(plane + (size_t)r * stride + x, strip + (size_t)r * 16, 16 * sizeof(int16_t));
            }
        }
        if (x < w) {
            uint32_t rem = w - x;
            for (uint32_t r = 0; r < n_low; r++) memcpy(scratch + (size_t)r * rem, plane + (size_t)(2 * r) * stride + x, rem * sizeof(int16_t));
            for (uint32_t r = 0; r < n_high; r++) memcpy(scratch + (size_t)(n_low + r) * rem, plane + (size_t)(2 * r + 1) * stride + x, rem * sizeof(int16_t));
            for (uint32_t r = 0; r < n_high; r++) {
                const int16_t *l0 = scratch + (size_t)r * rem;
                const int16_t *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * rem;
                int16_t *hr = scratch + (size_t)(n_low + r) * rem;
                uint32_t c = 0;
                for (; c + 8 <= rem; c += 8) rwt_store_v8i16(hr + c, rwt_sub_v8i16(rwt_load_v8i16(hr + c), rwt_hadd_v8i16(rwt_load_v8i16(l0 + c), rwt_load_v8i16(l1 + c))));
                for (; c < rem; c++) hr[c] = (int16_t)(hr[c] - floor_div2((int32_t)l0[c] + (int32_t)l1[c]));
            }
            for (uint32_t r = 0; r < n_low; r++) {
                const int16_t *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * rem;
                const int16_t *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * rem;
                int16_t *lr = scratch + (size_t)r * rem;
                uint32_t c = 0;
                for (; c + 8 <= rem; c += 8) rwt_store_v8i16(lr + c, rwt_add_v8i16(rwt_load_v8i16(lr + c), rwt_upd53_v8i16(rwt_load_v8i16(h0 + c), rwt_load_v8i16(h1 + c))));
                for (; c < rem; c++) lr[c] = (int16_t)(lr[c] + floor_div4((int32_t)h0[c] + (int32_t)h1[c] + 2));
            }
            for (uint32_t r = 0; r < h; r++) memcpy(plane + (size_t)r * stride + x, scratch + (size_t)r * rem, rem * sizeof(int16_t));
        }
        return;
    }
#endif

    for (uint32_t r = 0; r < n_low; r++) {
        memcpy(scratch + (size_t)r * w, plane + (size_t)(2 * r) * stride, w * sizeof(int16_t));
    }
    for (uint32_t r = 0; r < n_high; r++) {
        memcpy(scratch + (size_t)(n_low + r) * w, plane + (size_t)(2 * r + 1) * stride, w * sizeof(int16_t));
    }

    for (uint32_t r = 0; r < n_high; r++) {
        const int16_t *l0 = scratch + (size_t)r * w;
        const int16_t *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * w;
        int16_t *hr = scratch + (size_t)(n_low + r) * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 8 <= w; x += 8) {
            rwt_v8i16 avg = rwt_hadd_v8i16(rwt_load_v8i16(l0 + x), rwt_load_v8i16(l1 + x));
            rwt_store_v8i16(hr + x, rwt_sub_v8i16(rwt_load_v8i16(hr + x), avg));
        }
#endif
        for (; x < w; x++) {
            hr[x] = (int16_t)(hr[x] - floor_div2((int32_t)l0[x] + (int32_t)l1[x]));
        }
    }

    for (uint32_t r = 0; r < n_low; r++) {
        const int16_t *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * w;
        const int16_t *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * w;
        int16_t *lr = scratch + (size_t)r * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 8 <= w; x += 8) {
            rwt_v8i16 upd = rwt_upd53_v8i16(rwt_load_v8i16(h0 + x), rwt_load_v8i16(h1 + x));
            rwt_store_v8i16(lr + x, rwt_add_v8i16(rwt_load_v8i16(lr + x), upd));
        }
#endif
        for (; x < w; x++) {
            lr[x] = (int16_t)(lr[x] + floor_div4((int32_t)h0[x] + (int32_t)h1[x] + 2));
        }
    }

    for (uint32_t r = 0; r < h; r++) {
        memcpy(plane + (size_t)r * stride, scratch + (size_t)r * w, w * sizeof(int16_t));
    }
}

static void lift53_inverse_vertical(
    int16_t *plane,
    uint32_t stride,
    uint32_t w,
    uint32_t h,
    int16_t *scratch)
{
    if (h <= 1) return;
    uint32_t n_low = (h + 1) / 2;
    uint32_t n_high = h / 2;

#if RWT_HAS_GNU_VEC
    if (h <= RWT_TLS_TILE_MAX_DIM && w >= 16) {
        int16_t strip[RWT_TLS_TILE_MAX_DIM * 16];
        uint32_t x = 0;
        for (; x + 16 <= w; x += 16) {
            for (uint32_t r = 0; r < h; r++) {
                memcpy(strip + (size_t)r * 16, plane + (size_t)r * stride + x, 16 * sizeof(int16_t));
            }
            for (uint32_t r = 0; r < n_low; r++) {
                const int16_t *h0 = strip + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * 16;
                const int16_t *h1 = strip + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * 16;
                int16_t *lr = strip + (size_t)r * 16;
                rwt_store_v8i16(lr + 0, rwt_sub_v8i16(rwt_load_v8i16(lr + 0), rwt_upd53_v8i16(rwt_load_v8i16(h0 + 0), rwt_load_v8i16(h1 + 0))));
                rwt_store_v8i16(lr + 8, rwt_sub_v8i16(rwt_load_v8i16(lr + 8), rwt_upd53_v8i16(rwt_load_v8i16(h0 + 8), rwt_load_v8i16(h1 + 8))));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                const int16_t *l0 = strip + (size_t)r * 16;
                const int16_t *l1 = strip + (size_t)((r + 1 < n_low) ? (r + 1) : r) * 16;
                int16_t *hr = strip + (size_t)(n_low + r) * 16;
                rwt_store_v8i16(hr + 0, rwt_add_v8i16(rwt_load_v8i16(hr + 0), rwt_hadd_v8i16(rwt_load_v8i16(l0 + 0), rwt_load_v8i16(l1 + 0))));
                rwt_store_v8i16(hr + 8, rwt_add_v8i16(rwt_load_v8i16(hr + 8), rwt_hadd_v8i16(rwt_load_v8i16(l0 + 8), rwt_load_v8i16(l1 + 8))));
            }
            for (uint32_t r = 0; r < n_low; r++) {
                memcpy(plane + (size_t)(2 * r) * stride + x, strip + (size_t)r * 16, 16 * sizeof(int16_t));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                memcpy(plane + (size_t)(2 * r + 1) * stride + x, strip + (size_t)(n_low + r) * 16, 16 * sizeof(int16_t));
            }
        }
        if (x < w) {
            uint32_t rem = w - x;
            for (uint32_t r = 0; r < h; r++) memcpy(scratch + (size_t)r * rem, plane + (size_t)r * stride + x, rem * sizeof(int16_t));
            for (uint32_t r = 0; r < n_low; r++) {
                const int16_t *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * rem;
                const int16_t *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * rem;
                int16_t *lr = scratch + (size_t)r * rem;
                uint32_t c = 0;
                for (; c + 8 <= rem; c += 8) rwt_store_v8i16(lr + c, rwt_sub_v8i16(rwt_load_v8i16(lr + c), rwt_upd53_v8i16(rwt_load_v8i16(h0 + c), rwt_load_v8i16(h1 + c))));
                for (; c < rem; c++) lr[c] = (int16_t)(lr[c] - floor_div4((int32_t)h0[c] + (int32_t)h1[c] + 2));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                const int16_t *l0 = scratch + (size_t)r * rem;
                const int16_t *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * rem;
                int16_t *hr = scratch + (size_t)(n_low + r) * rem;
                uint32_t c = 0;
                for (; c + 8 <= rem; c += 8) rwt_store_v8i16(hr + c, rwt_add_v8i16(rwt_load_v8i16(hr + c), rwt_hadd_v8i16(rwt_load_v8i16(l0 + c), rwt_load_v8i16(l1 + c))));
                for (; c < rem; c++) hr[c] = (int16_t)(hr[c] + floor_div2((int32_t)l0[c] + (int32_t)l1[c]));
            }
            for (uint32_t r = 0; r < n_low; r++) memcpy(plane + (size_t)(2 * r) * stride + x, scratch + (size_t)r * rem, rem * sizeof(int16_t));
            for (uint32_t r = 0; r < n_high; r++) memcpy(plane + (size_t)(2 * r + 1) * stride + x, scratch + (size_t)(n_low + r) * rem, rem * sizeof(int16_t));
        }
        return;
    }
#endif

    for (uint32_t r = 0; r < h; r++) {
        memcpy(scratch + (size_t)r * w, plane + (size_t)r * stride, w * sizeof(int16_t));
    }

    for (uint32_t r = 0; r < n_low; r++) {
        const int16_t *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * w;
        const int16_t *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * w;
        int16_t *lr = scratch + (size_t)r * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 8 <= w; x += 8) {
            rwt_v8i16 upd = rwt_upd53_v8i16(rwt_load_v8i16(h0 + x), rwt_load_v8i16(h1 + x));
            rwt_store_v8i16(lr + x, rwt_sub_v8i16(rwt_load_v8i16(lr + x), upd));
        }
#endif
        for (; x < w; x++) {
            lr[x] = (int16_t)(lr[x] - floor_div4((int32_t)h0[x] + (int32_t)h1[x] + 2));
        }
    }

    for (uint32_t r = 0; r < n_high; r++) {
        const int16_t *l0 = scratch + (size_t)r * w;
        const int16_t *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * w;
        int16_t *hr = scratch + (size_t)(n_low + r) * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 8 <= w; x += 8) {
            rwt_v8i16 avg = rwt_hadd_v8i16(rwt_load_v8i16(l0 + x), rwt_load_v8i16(l1 + x));
            rwt_store_v8i16(hr + x, rwt_add_v8i16(rwt_load_v8i16(hr + x), avg));
        }
#endif
        for (; x < w; x++) {
            hr[x] = (int16_t)(hr[x] + floor_div2((int32_t)l0[x] + (int32_t)l1[x]));
        }
    }

    for (uint32_t r = 0; r < n_low; r++) {
        memcpy(plane + (size_t)(2 * r) * stride, scratch + (size_t)r * w, w * sizeof(int16_t));
    }
    for (uint32_t r = 0; r < n_high; r++) {
        memcpy(plane + (size_t)(2 * r + 1) * stride, scratch + (size_t)(n_low + r) * w, w * sizeof(int16_t));
    }
}

/* === CDF 9/7 Floating-Point Lifting Wavelet (SPEC §1, §3) === */

static const float CDF97_ALPHA = -1.586134342f;
static const float CDF97_BETA  = -0.052980118f;
static const float CDF97_GAMMA =  0.882911076f;
static const float CDF97_DELTA =  0.443506852f;
static const float CDF97_K     =  1.230174105f;

static void lift97_forward_1d_f32(float *line, uint32_t n, float *tmp) {
    if (n <= 1) return;
    uint32_t n_low = (n + 1) / 2;
    uint32_t n_high = n / 2;
    float *low = tmp;
    float *high = tmp + n_low;

    uint32_t i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 4 <= n_high; i += 4) {
        rwt_v4f32 ev, od;
        rwt_deinterleave_v4f32(rwt_load_v4f32(line + 2 * i), rwt_load_v4f32(line + 2 * i + 4), &ev, &od);
        rwt_store_v4f32(low + i, ev);
        rwt_store_v4f32(high + i, od);
    }
#endif
    for (; i < n_high; i++) {
        low[i] = line[2 * i];
        high[i] = line[2 * i + 1];
    }
    if (n_low > n_high) low[n_low - 1] = line[2 * (n_low - 1)];

    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_alpha = RWT_SPLAT_V4F32(CDF97_ALPHA);
    for (; i + 4 < n_low && i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(high + i, rwt_load_v4f32(high + i) + (rwt_load_v4f32(low + i) + rwt_load_v4f32(low + i + 1)) * v_alpha);
    }
#endif
    for (; i < n_high; i++) {
        float l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] += CDF97_ALPHA * (low[i] + l1);
    }

    low[0] += CDF97_BETA * (high[0] + high[0]);
    i = 1;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_beta = RWT_SPLAT_V4F32(CDF97_BETA);
    for (; i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(low + i, rwt_load_v4f32(low + i) + (rwt_load_v4f32(high + i - 1) + rwt_load_v4f32(high + i)) * v_beta);
    }
#endif
    for (; i < n_low; i++) {
        float h0 = high[i - 1];
        float h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] += CDF97_BETA * (h0 + h1);
    }

    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_gamma = RWT_SPLAT_V4F32(CDF97_GAMMA);
    for (; i + 4 < n_low && i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(high + i, rwt_load_v4f32(high + i) + (rwt_load_v4f32(low + i) + rwt_load_v4f32(low + i + 1)) * v_gamma);
    }
#endif
    for (; i < n_high; i++) {
        float l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] += CDF97_GAMMA * (low[i] + l1);
    }

    low[0] += CDF97_DELTA * (high[0] + high[0]);
    i = 1;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_delta = RWT_SPLAT_V4F32(CDF97_DELTA);
    for (; i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(low + i, rwt_load_v4f32(low + i) + (rwt_load_v4f32(high + i - 1) + rwt_load_v4f32(high + i)) * v_delta);
    }
#endif
    for (; i < n_low; i++) {
        float h0 = high[i - 1];
        float h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] += CDF97_DELTA * (h0 + h1);
    }

    float inv_k = 1.0f / CDF97_K;
    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_invk = RWT_SPLAT_V4F32(inv_k);
    for (; i + 4 <= n_low; i += 4) rwt_store_v4f32(line + i, rwt_load_v4f32(low + i) * v_invk);
#endif
    for (; i < n_low; i++) line[i] = low[i] * inv_k;

    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_k = RWT_SPLAT_V4F32(CDF97_K);
    for (; i + 4 <= n_high; i += 4) rwt_store_v4f32(line + n_low + i, rwt_load_v4f32(high + i) * v_k);
#endif
    for (; i < n_high; i++) line[n_low + i] = high[i] * CDF97_K;
}

static void lift97_inverse_1d_f32(float *line, uint32_t n, float *tmp) {
    if (n <= 1) return;
    uint32_t n_low = (n + 1) / 2;
    uint32_t n_high = n / 2;
    float *low = tmp;
    float *high = tmp + n_low;

    float inv_k = 1.0f / CDF97_K;
    uint32_t i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_k = RWT_SPLAT_V4F32(CDF97_K);
    for (; i + 4 <= n_low; i += 4) rwt_store_v4f32(low + i, rwt_load_v4f32(line + i) * v_k);
#endif
    for (; i < n_low; i++) low[i] = line[i] * CDF97_K;

    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_invk = RWT_SPLAT_V4F32(inv_k);
    for (; i + 4 <= n_high; i += 4) rwt_store_v4f32(high + i, rwt_load_v4f32(line + n_low + i) * v_invk);
#endif
    for (; i < n_high; i++) high[i] = line[n_low + i] * inv_k;

    low[0] -= CDF97_DELTA * (high[0] + high[0]);
    i = 1;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_ndelta = RWT_SPLAT_V4F32(-CDF97_DELTA);
    for (; i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(low + i, rwt_load_v4f32(low + i) + (rwt_load_v4f32(high + i - 1) + rwt_load_v4f32(high + i)) * v_ndelta);
    }
#endif
    for (; i < n_low; i++) {
        float h0 = high[i - 1];
        float h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] -= CDF97_DELTA * (h0 + h1);
    }

    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_ngamma = RWT_SPLAT_V4F32(-CDF97_GAMMA);
    for (; i + 4 < n_low && i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(high + i, rwt_load_v4f32(high + i) + (rwt_load_v4f32(low + i) + rwt_load_v4f32(low + i + 1)) * v_ngamma);
    }
#endif
    for (; i < n_high; i++) {
        float l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] -= CDF97_GAMMA * (low[i] + l1);
    }

    low[0] -= CDF97_BETA * (high[0] + high[0]);
    i = 1;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_nbeta = RWT_SPLAT_V4F32(-CDF97_BETA);
    for (; i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(low + i, rwt_load_v4f32(low + i) + (rwt_load_v4f32(high + i - 1) + rwt_load_v4f32(high + i)) * v_nbeta);
    }
#endif
    for (; i < n_low; i++) {
        float h0 = high[i - 1];
        float h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] -= CDF97_BETA * (h0 + h1);
    }

    i = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 v_nalpha = RWT_SPLAT_V4F32(-CDF97_ALPHA);
    for (; i + 4 < n_low && i + 4 <= n_high; i += 4) {
        rwt_store_v4f32(high + i, rwt_load_v4f32(high + i) + (rwt_load_v4f32(low + i) + rwt_load_v4f32(low + i + 1)) * v_nalpha);
    }
#endif
    for (; i < n_high; i++) {
        float l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] -= CDF97_ALPHA * (low[i] + l1);
    }

    i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 4 <= n_high; i += 4) {
        rwt_v4f32 lo, hi;
        rwt_interleave_v4f32(rwt_load_v4f32(low + i), rwt_load_v4f32(high + i), &lo, &hi);
        rwt_store_v4f32(line + 2 * i, lo);
        rwt_store_v4f32(line + 2 * i + 4, hi);
    }
#endif
    for (; i < n_high; i++) {
        line[2 * i] = low[i];
        line[2 * i + 1] = high[i];
    }
    if (n_low > n_high) line[2 * (n_low - 1)] = low[n_low - 1];
}

static inline void lift97_vertical_predict_step(
    float *scratch, uint32_t w, uint32_t n_low, uint32_t n_high, float coef)
{
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 vc = RWT_SPLAT_V4F32(coef);
#endif
    for (uint32_t r = 0; r < n_high; r++) {
        const float *l0 = scratch + (size_t)r * w;
        const float *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * w;
        float *hr = scratch + (size_t)(n_low + r) * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 8 <= w; x += 8) {
            rwt_store_v4f32(hr + x,     rwt_load_v4f32(hr + x)     + (rwt_load_v4f32(l0 + x)     + rwt_load_v4f32(l1 + x))     * vc);
            rwt_store_v4f32(hr + x + 4, rwt_load_v4f32(hr + x + 4) + (rwt_load_v4f32(l0 + x + 4) + rwt_load_v4f32(l1 + x + 4)) * vc);
        }
        for (; x + 4 <= w; x += 4) {
            rwt_store_v4f32(hr + x, rwt_load_v4f32(hr + x) + (rwt_load_v4f32(l0 + x) + rwt_load_v4f32(l1 + x)) * vc);
        }
#endif
        for (; x < w; x++) hr[x] += coef * (l0[x] + l1[x]);
    }
}

static inline void lift97_vertical_update_step(
    float *scratch, uint32_t w, uint32_t n_low, uint32_t n_high, float coef)
{
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 vc = RWT_SPLAT_V4F32(coef);
#endif
    for (uint32_t r = 0; r < n_low; r++) {
        const float *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * w;
        const float *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * w;
        float *lr = scratch + (size_t)r * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 8 <= w; x += 8) {
            rwt_store_v4f32(lr + x,     rwt_load_v4f32(lr + x)     + (rwt_load_v4f32(h0 + x)     + rwt_load_v4f32(h1 + x))     * vc);
            rwt_store_v4f32(lr + x + 4, rwt_load_v4f32(lr + x + 4) + (rwt_load_v4f32(h0 + x + 4) + rwt_load_v4f32(h1 + x + 4)) * vc);
        }
        for (; x + 4 <= w; x += 4) {
            rwt_store_v4f32(lr + x, rwt_load_v4f32(lr + x) + (rwt_load_v4f32(h0 + x) + rwt_load_v4f32(h1 + x)) * vc);
        }
#endif
        for (; x < w; x++) lr[x] += coef * (h0[x] + h1[x]);
    }
}

static inline void convert_s16_to_f32(const int16_t *src, float *dst, uint32_t w) {
    uint32_t x = 0;
#if RWT_HAS_NEON
    for (; x + 8 <= w; x += 8) {
        int16x8_t v = vld1q_s16(src + x);
        vst1q_f32(dst + x,     vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))));
        vst1q_f32(dst + x + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))));
    }
#elif RWT_HAS_AVX2
    for (; x + 8 <= w; x += 8) {
        __m128i v16 = _mm_loadu_si128((const __m128i *)(src + x));
        __m256i v32 = _mm256_cvtepi16_epi32(v16);
        _mm256_storeu_ps(dst + x, _mm256_cvtepi32_ps(v32));
    }
#elif RWT_HAS_SSE2
    for (; x + 8 <= w; x += 8) {
        __m128i v16 = _mm_loadu_si128((const __m128i *)(src + x));
        __m128i lo32 = _mm_srai_epi32(_mm_unpacklo_epi16(v16, v16), 16);
        __m128i hi32 = _mm_srai_epi32(_mm_unpackhi_epi16(v16, v16), 16);
        _mm_storeu_ps(dst + x,     _mm_cvtepi32_ps(lo32));
        _mm_storeu_ps(dst + x + 4, _mm_cvtepi32_ps(hi32));
    }
#endif
    for (; x < w; x++) dst[x] = (float)src[x];
}

static inline void convert_f32_to_s16(const float *src, int16_t *dst, uint32_t w) {
    uint32_t x = 0;
#if RWT_HAS_NEON
    for (; x + 8 <= w; x += 8) {
        int32x4_t q0 = vcvtnq_s32_f32(vld1q_f32(src + x));
        int32x4_t q1 = vcvtnq_s32_f32(vld1q_f32(src + x + 4));
        vst1q_s16(dst + x, vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
    }
#elif RWT_HAS_AVX2
    for (; x + 8 <= w; x += 8) {
        __m256i q = _mm256_cvtps_epi32(_mm256_loadu_ps(src + x));
        __m128i lo = _mm256_castsi256_si128(q);
        __m128i hi = _mm256_extracti128_si256(q, 1);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packs_epi32(lo, hi));
    }
#elif RWT_HAS_SSE2
    for (; x + 8 <= w; x += 8) {
        __m128i lo = _mm_cvtps_epi32(_mm_loadu_ps(src + x));
        __m128i hi = _mm_cvtps_epi32(_mm_loadu_ps(src + x + 4));
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packs_epi32(lo, hi));
    }
#endif
    for (; x < w; x++) {
        long v = lrintf(src[x]);
        if (v < -32768L) v = -32768L;
        if (v > 32767L) v = 32767L;
        dst[x] = (int16_t)v;
    }
}

static inline void scale_f32_row(const float *src, float *dst, uint32_t w, float scale) {
    uint32_t x = 0;
#if RWT_HAS_GNU_VEC
    const rwt_v4f32 vs = RWT_SPLAT_V4F32(scale);
    for (; x + 8 <= w; x += 8) {
        rwt_store_v4f32(dst + x,     rwt_load_v4f32(src + x)     * vs);
        rwt_store_v4f32(dst + x + 4, rwt_load_v4f32(src + x + 4) * vs);
    }
    for (; x + 4 <= w; x += 4) {
        rwt_store_v4f32(dst + x, rwt_load_v4f32(src + x) * vs);
    }
#endif
    for (; x < w; x++) dst[x] = src[x] * scale;
}

#if RWT_HAS_GNU_VEC
static inline void lift97_strip16_predict(float *strip, uint32_t n_low, uint32_t n_high, float coef) {
    const rwt_v4f32 vc = RWT_SPLAT_V4F32(coef);
    for (uint32_t r = 0; r < n_high; r++) {
        const float *l0 = strip + (size_t)r * 16;
        const float *l1 = strip + (size_t)((r + 1 < n_low) ? (r + 1) : r) * 16;
        float *hr = strip + (size_t)(n_low + r) * 16;
        for (int k = 0; k < 16; k += 4) {
            rwt_store_v4f32(hr + k, rwt_load_v4f32(hr + k) + (rwt_load_v4f32(l0 + k) + rwt_load_v4f32(l1 + k)) * vc);
        }
    }
}

static inline void lift97_strip16_update(float *strip, uint32_t n_low, uint32_t n_high, float coef) {
    const rwt_v4f32 vc = RWT_SPLAT_V4F32(coef);
    for (uint32_t r = 0; r < n_low; r++) {
        const float *h0 = strip + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * 16;
        const float *h1 = strip + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * 16;
        float *lr = strip + (size_t)r * 16;
        for (int k = 0; k < 16; k += 4) {
            rwt_store_v4f32(lr + k, rwt_load_v4f32(lr + k) + (rwt_load_v4f32(h0 + k) + rwt_load_v4f32(h1 + k)) * vc);
        }
    }
}
#endif

static void lift97_forward_vertical_f32(
    float *plane, uint32_t stride, uint32_t w, uint32_t h, float *scratch)
{
    if (h <= 1) return;
    uint32_t n_low = (h + 1) / 2;
    uint32_t n_high = h / 2;
    float inv_k = 1.0f / CDF97_K;

#if RWT_HAS_GNU_VEC
    if (h <= RWT_TLS_TILE_MAX_DIM && w >= 16) {
        float strip[RWT_TLS_TILE_MAX_DIM * 16];
        const rwt_v4f32 v_invk = RWT_SPLAT_V4F32(inv_k);
        const rwt_v4f32 v_k = RWT_SPLAT_V4F32(CDF97_K);
        uint32_t x = 0;
        for (; x + 16 <= w; x += 16) {
            for (uint32_t r = 0; r < n_low; r++) {
                memcpy(strip + (size_t)r * 16, plane + (size_t)(2 * r) * stride + x, 16 * sizeof(float));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                memcpy(strip + (size_t)(n_low + r) * 16, plane + (size_t)(2 * r + 1) * stride + x, 16 * sizeof(float));
            }
            lift97_strip16_predict(strip, n_low, n_high, CDF97_ALPHA);
            lift97_strip16_update(strip, n_low, n_high, CDF97_BETA);
            lift97_strip16_predict(strip, n_low, n_high, CDF97_GAMMA);
            lift97_strip16_update(strip, n_low, n_high, CDF97_DELTA);
            for (uint32_t r = 0; r < n_low; r++) {
                const float *src = strip + (size_t)r * 16;
                float *dst = plane + (size_t)r * stride + x;
                for (int k = 0; k < 16; k += 4) rwt_store_v4f32(dst + k, rwt_load_v4f32(src + k) * v_invk);
            }
            for (uint32_t r = 0; r < n_high; r++) {
                const float *src = strip + (size_t)(n_low + r) * 16;
                float *dst = plane + (size_t)(n_low + r) * stride + x;
                for (int k = 0; k < 16; k += 4) rwt_store_v4f32(dst + k, rwt_load_v4f32(src + k) * v_k);
            }
        }
        if (x < w) {
            uint32_t rem = w - x;
            for (uint32_t r = 0; r < n_low; r++) memcpy(scratch + (size_t)r * rem, plane + (size_t)(2 * r) * stride + x, rem * sizeof(float));
            for (uint32_t r = 0; r < n_high; r++) memcpy(scratch + (size_t)(n_low + r) * rem, plane + (size_t)(2 * r + 1) * stride + x, rem * sizeof(float));
            lift97_vertical_predict_step(scratch, rem, n_low, n_high, CDF97_ALPHA);
            lift97_vertical_update_step(scratch, rem, n_low, n_high, CDF97_BETA);
            lift97_vertical_predict_step(scratch, rem, n_low, n_high, CDF97_GAMMA);
            lift97_vertical_update_step(scratch, rem, n_low, n_high, CDF97_DELTA);
            for (uint32_t r = 0; r < n_low; r++) scale_f32_row(scratch + (size_t)r * rem, plane + (size_t)r * stride + x, rem, inv_k);
            for (uint32_t r = 0; r < n_high; r++) scale_f32_row(scratch + (size_t)(n_low + r) * rem, plane + (size_t)(n_low + r) * stride + x, rem, CDF97_K);
        }
        return;
    }
#endif

    for (uint32_t r = 0; r < n_low; r++) {
        memcpy(scratch + (size_t)r * w, plane + (size_t)(2 * r) * stride, w * sizeof(float));
    }
    for (uint32_t r = 0; r < n_high; r++) {
        memcpy(scratch + (size_t)(n_low + r) * w, plane + (size_t)(2 * r + 1) * stride, w * sizeof(float));
    }

    lift97_vertical_predict_step(scratch, w, n_low, n_high, CDF97_ALPHA);
    lift97_vertical_update_step(scratch, w, n_low, n_high, CDF97_BETA);
    lift97_vertical_predict_step(scratch, w, n_low, n_high, CDF97_GAMMA);
    lift97_vertical_update_step(scratch, w, n_low, n_high, CDF97_DELTA);

    for (uint32_t r = 0; r < n_low; r++) {
        scale_f32_row(scratch + (size_t)r * w, plane + (size_t)r * stride, w, inv_k);
    }
    for (uint32_t r = 0; r < n_high; r++) {
        scale_f32_row(scratch + (size_t)(n_low + r) * w, plane + (size_t)(n_low + r) * stride, w, CDF97_K);
    }
}

static void lift97_inverse_vertical_f32(
    float *plane, uint32_t stride, uint32_t w, uint32_t h, float *scratch)
{
    if (h <= 1) return;
    uint32_t n_low = (h + 1) / 2;
    uint32_t n_high = h / 2;
    float inv_k = 1.0f / CDF97_K;

#if RWT_HAS_GNU_VEC
    if (h <= RWT_TLS_TILE_MAX_DIM && w >= 16) {
        float strip[RWT_TLS_TILE_MAX_DIM * 16];
        const rwt_v4f32 v_k = RWT_SPLAT_V4F32(CDF97_K);
        const rwt_v4f32 v_invk = RWT_SPLAT_V4F32(inv_k);
        uint32_t x = 0;
        for (; x + 16 <= w; x += 16) {
            for (uint32_t r = 0; r < n_low; r++) {
                const float *src = plane + (size_t)r * stride + x;
                float *dst = strip + (size_t)r * 16;
                for (int k = 0; k < 16; k += 4) rwt_store_v4f32(dst + k, rwt_load_v4f32(src + k) * v_k);
            }
            for (uint32_t r = 0; r < n_high; r++) {
                const float *src = plane + (size_t)(n_low + r) * stride + x;
                float *dst = strip + (size_t)(n_low + r) * 16;
                for (int k = 0; k < 16; k += 4) rwt_store_v4f32(dst + k, rwt_load_v4f32(src + k) * v_invk);
            }
            lift97_strip16_update(strip, n_low, n_high, -CDF97_DELTA);
            lift97_strip16_predict(strip, n_low, n_high, -CDF97_GAMMA);
            lift97_strip16_update(strip, n_low, n_high, -CDF97_BETA);
            lift97_strip16_predict(strip, n_low, n_high, -CDF97_ALPHA);
            for (uint32_t r = 0; r < n_low; r++) {
                memcpy(plane + (size_t)(2 * r) * stride + x, strip + (size_t)r * 16, 16 * sizeof(float));
            }
            for (uint32_t r = 0; r < n_high; r++) {
                memcpy(plane + (size_t)(2 * r + 1) * stride + x, strip + (size_t)(n_low + r) * 16, 16 * sizeof(float));
            }
        }
        if (x < w) {
            uint32_t rem = w - x;
            for (uint32_t r = 0; r < n_low; r++) scale_f32_row(plane + (size_t)r * stride + x, scratch + (size_t)r * rem, rem, CDF97_K);
            for (uint32_t r = 0; r < n_high; r++) scale_f32_row(plane + (size_t)(n_low + r) * stride + x, scratch + (size_t)(n_low + r) * rem, rem, inv_k);
            lift97_vertical_update_step(scratch, rem, n_low, n_high, -CDF97_DELTA);
            lift97_vertical_predict_step(scratch, rem, n_low, n_high, -CDF97_GAMMA);
            lift97_vertical_update_step(scratch, rem, n_low, n_high, -CDF97_BETA);
            lift97_vertical_predict_step(scratch, rem, n_low, n_high, -CDF97_ALPHA);
            for (uint32_t r = 0; r < n_low; r++) memcpy(plane + (size_t)(2 * r) * stride + x, scratch + (size_t)r * rem, rem * sizeof(float));
            for (uint32_t r = 0; r < n_high; r++) memcpy(plane + (size_t)(2 * r + 1) * stride + x, scratch + (size_t)(n_low + r) * rem, rem * sizeof(float));
        }
        return;
    }
#endif

    for (uint32_t r = 0; r < n_low; r++) {
        scale_f32_row(plane + (size_t)r * stride, scratch + (size_t)r * w, w, CDF97_K);
    }
    for (uint32_t r = 0; r < n_high; r++) {
        scale_f32_row(plane + (size_t)(n_low + r) * stride, scratch + (size_t)(n_low + r) * w, w, inv_k);
    }

    lift97_vertical_update_step(scratch, w, n_low, n_high, -CDF97_DELTA);
    lift97_vertical_predict_step(scratch, w, n_low, n_high, -CDF97_GAMMA);
    lift97_vertical_update_step(scratch, w, n_low, n_high, -CDF97_BETA);
    lift97_vertical_predict_step(scratch, w, n_low, n_high, -CDF97_ALPHA);

    for (uint32_t r = 0; r < n_low; r++) {
        memcpy(plane + (size_t)(2 * r) * stride, scratch + (size_t)r * w, w * sizeof(float));
    }
    for (uint32_t r = 0; r < n_high; r++) {
        memcpy(plane + (size_t)(2 * r + 1) * stride, scratch + (size_t)(n_low + r) * w, w * sizeof(float));
    }
}

/* === 2D Multi-Level Wavelet Drivers (int16) (SPEC §3) === */

static RWT_TLS union {
    int16_t s53[RWT_TLS_TILE_MAX_PIXELS];
    float f97[RWT_TLS_TILE_MAX_PIXELS];
} tls_plane_u;
#define tls_scratch_53 (tls_plane_u.s53)
#define tls_plane_97   (tls_plane_u.f97)
static RWT_TLS union {
    float f[RWT_TLS_TILE_MAX_PIXELS];
    int32_t i32[RWT_TLS_TILE_MAX_PIXELS];
} tls_scratch_97_u;
#define tls_scratch_97 (tls_scratch_97_u.f)

rwt_status_t rwt_wavelet_forward_2d(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type)
{
    if (!plane || width <= 1 || height <= 1 || levels == 0) return RWT_OK;

    if (wavelet_type == RWT_WAVELET_53) {
        size_t need = (size_t)width * (size_t)height;
        int16_t *heap_scratch = NULL;
        int16_t *scratch = (need <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_53
            : (heap_scratch = (int16_t *)malloc(need * sizeof(int16_t)));
        if (!scratch) return RWT_ERR_OOM;
        uint32_t w = width, h = height;
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            for (uint32_t r = 0; r < h; r++) {
                lift53_forward_1d(plane + (size_t)r * width, w, scratch);
            }
            lift53_forward_vertical(plane, width, w, h, scratch);
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
        free(heap_scratch);
    } else {
        size_t need = (size_t)width * (size_t)height;
        float *heap_plane = NULL;
        float *heap_scratch = NULL;
        float *fplane = (need <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_plane_97
            : (heap_plane = (float *)malloc(need * sizeof(float)));
        float *scratch = (need <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_97
            : (heap_scratch = (float *)malloc(need * sizeof(float)));
        if (!fplane || !scratch) { free(heap_plane); free(heap_scratch); return RWT_ERR_OOM; }

        convert_s16_to_f32(plane, fplane, (uint32_t)need);

        uint32_t w = width, h = height;
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            for (uint32_t r = 0; r < h; r++) {
                lift97_forward_1d_f32(fplane + (size_t)r * width, w, scratch);
            }
            lift97_forward_vertical_f32(fplane, width, w, h, scratch);
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }

        convert_f32_to_s16(fplane, plane, (uint32_t)need);
        free(heap_plane);
        free(heap_scratch);
    }
    return RWT_OK;
}

rwt_status_t rwt_wavelet_inverse_2d(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type)
{
    if (!plane || width <= 1 || height <= 1 || levels == 0) return RWT_OK;

    uint32_t ws[RWT_WAVELET_MAX_LEVELS_CAP], hs[RWT_WAVELET_MAX_LEVELS_CAP];
    uint8_t actual = 0;
    uint32_t w = width, h = height;
    for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
        if (w <= 1 && h <= 1) break;
        ws[actual] = w;
        hs[actual] = h;
        actual++;
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }

    if (wavelet_type == RWT_WAVELET_53) {
        size_t need = (size_t)width * (size_t)height;
        int16_t *heap_scratch = NULL;
        int16_t *scratch = (need <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_53
            : (heap_scratch = (int16_t *)malloc(need * sizeof(int16_t)));
        if (!scratch) return RWT_ERR_OOM;
        for (int lv = (int)actual - 1; lv >= 0; lv--) {
            lift53_inverse_vertical(plane, width, ws[lv], hs[lv], scratch);
            for (uint32_t r = 0; r < hs[lv]; r++) {
                lift53_inverse_1d(plane + (size_t)r * width, ws[lv], scratch);
            }
        }
        free(heap_scratch);
    } else {
        size_t need = (size_t)width * (size_t)height;
        float *heap_plane = NULL;
        float *heap_scratch = NULL;
        float *fplane = (need <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_plane_97
            : (heap_plane = (float *)malloc(need * sizeof(float)));
        float *scratch = (need <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_97
            : (heap_scratch = (float *)malloc(need * sizeof(float)));
        if (!fplane || !scratch) { free(heap_plane); free(heap_scratch); return RWT_ERR_OOM; }

        convert_s16_to_f32(plane, fplane, (uint32_t)need);

        for (int lv = (int)actual - 1; lv >= 0; lv--) {
            lift97_inverse_vertical_f32(fplane, width, ws[lv], hs[lv], scratch);
            if (lv == 0) {
                for (uint32_t r = 0; r < hs[0]; r++) {
                    float *frow = fplane + (size_t)r * width;
                    lift97_inverse_1d_f32(frow, ws[0], scratch);
                    convert_f32_to_s16(frow, plane + (size_t)r * width, ws[0]);
                }
            } else {
                for (uint32_t r = 0; r < hs[lv]; r++) {
                    lift97_inverse_1d_f32(fplane + (size_t)r * width, ws[lv], scratch);
                }
            }
        }
        free(heap_plane);
        free(heap_scratch);
    }
    return RWT_OK;
}

/* === Perceptual Subband Quantization & Dequantization (int16) (SPEC §3) === */

static void quantize_rect_uniform(
    int16_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    int32_t qstep)
{
    if (qstep <= 1) return;
    int32_t half = qstep / 2;
    /* Granlund-Montgomery reciprocal: exact for all a in [0, 65535], qstep >= 2 */
    uint64_t rcp = ((1ULL << 32) + (uint64_t)(uint32_t)qstep - 1ULL) / (uint64_t)(uint32_t)qstep;
    for (uint32_t y = y0; y < y1; y++) {
        int16_t *row = plane + (size_t)y * stride;
        for (uint32_t x = x0; x < x1; x++) {
            int32_t v = row[x];
            int32_t sign = (v < 0) ? -1 : 0;
            uint32_t a = (uint32_t)((v ^ sign) - sign + half);
            int32_t q = (int32_t)(((uint64_t)a * rcp) >> 32);
            row[x] = (int16_t)((q ^ sign) - sign);
        }
    }
}

static inline int32_t clamp_i64_to_i32(int64_t v) {
    if (v < (int64_t)INT32_MIN) return INT32_MIN;
    if (v > (int64_t)INT32_MAX) return INT32_MAX;
    return (int32_t)v;
}

static void dequantize_rect_uniform(
    int16_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    int32_t qstep)
{
    if (qstep <= 1) return;
    /* Clamping qstep <= 65535 guarantees |int16 * qstep| <= 32768*65535 < INT32_MAX (no 32-bit UB)
     * and any |row[x]| >= 1 with qstep >= 32768 saturates identically to [-32768, 32767]. */
    if (qstep > 65535) qstep = 65535;
#if RWT_HAS_NEON
    const int32x4_t vq = vdupq_n_s32(qstep);
#elif RWT_HAS_AVX2
    const __m256i vq = _mm256_set1_epi32(qstep);
#elif RWT_HAS_SSE2
    const __m128i vq16 = _mm_set1_epi16((short)qstep);
#endif
    for (uint32_t y = y0; y < y1; y++) {
        int16_t *row = plane + (size_t)y * stride;
        uint32_t x = x0;
#if RWT_HAS_NEON
        for (; x + 8 <= x1; x += 8) {
            int16x8_t q16 = vld1q_s16(row + x);
            int32x4_t lo = vmulq_s32(vmovl_s16(vget_low_s16(q16)), vq);
            int32x4_t hi = vmulq_s32(vmovl_s16(vget_high_s16(q16)), vq);
            vst1q_s16(row + x, vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
        }
#elif RWT_HAS_AVX2
        for (; x + 8 <= x1; x += 8) {
            __m128i q16 = _mm_loadu_si128((const __m128i *)(const void *)(row + x));
            __m256i val = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(q16), vq);
            __m256i packed = _mm256_packs_epi32(val, val);
            packed = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm_storeu_si128((__m128i *)(void *)(row + x), _mm256_castsi256_si128(packed));
        }
#elif RWT_HAS_SSE2
        if (qstep <= 32767) {
            for (; x + 8 <= x1; x += 8) {
                __m128i q16  = _mm_loadu_si128((const __m128i *)(const void *)(row + x));
                __m128i lo16 = _mm_mullo_epi16(q16, vq16);
                __m128i hi16 = _mm_mulhi_epi16(q16, vq16);
                __m128i p_lo = _mm_unpacklo_epi16(lo16, hi16);
                __m128i p_hi = _mm_unpackhi_epi16(lo16, hi16);
                _mm_storeu_si128((__m128i *)(void *)(row + x), _mm_packs_epi32(p_lo, p_hi));
            }
        }
#endif
        for (; x < x1; x++) {
            int32_t val = (int32_t)row[x] * qstep;
            if (val < -32768) val = -32768;
            else if (val > 32767) val = 32767;
            row[x] = (int16_t)val;
        }
    }
}

static void quantize_rect_soft_deadzone(
    int16_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    int32_t qstep)
{
    if (qstep <= 1) return;
    int32_t dz = qstep / 4;
    uint64_t rcp = ((1ULL << 32) + (uint64_t)(uint32_t)qstep - 1ULL) / (uint64_t)(uint32_t)qstep;
    for (uint32_t y = y0; y < y1; y++) {
        int16_t *row = plane + (size_t)y * stride;
        for (uint32_t x = x0; x < x1; x++) {
            int32_t v = row[x];
            int32_t sign = (v < 0) ? -1 : 0;
            uint32_t a = (uint32_t)((v ^ sign) - sign + dz);
            int32_t q = (int32_t)(((uint64_t)a * rcp) >> 32);
            row[x] = (int16_t)((q ^ sign) - sign);
        }
    }
}

static void dequantize_rect_soft_deadzone(
    int16_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    int32_t qstep)
{
    if (qstep <= 1) return;
    if (qstep > 32767) qstep = 32767;
    /* Intentional Laplacian MMSE centroid bias (q/8) for 8-bit/i16 1.5*qstep deadzone
     * (bin [q*Q - Q/4, q*Q + 3Q/4]); HBD/i32 uses midpoint bias (q/4) in dequant_rect_deadzone_i32. */
    int32_t bias = qstep / 8;
#if RWT_HAS_NEON
    const int32x4_t vq        = vdupq_n_s32(qstep);
    const int32x4_t vpos_bias = vdupq_n_s32(bias);
    const int32x4_t vneg_bias = vdupq_n_s32(-bias);
    const int32x4_t vzero     = vdupq_n_s32(0);
#elif RWT_HAS_AVX2
    const __m256i vq        = _mm256_set1_epi32(qstep);
    const __m256i vpos_bias = _mm256_set1_epi32(bias);
    const __m256i vneg_bias = _mm256_set1_epi32(-bias);
    const __m256i vzero     = _mm256_setzero_si256();
#elif RWT_HAS_SSE2
    const __m128i vq16      = _mm_set1_epi16((short)qstep);
    const __m128i vpos_bias = _mm_set1_epi32(bias);
    const __m128i vneg_bias = _mm_set1_epi32(-bias);
    const __m128i vzero     = _mm_setzero_si128();
#endif
    for (uint32_t y = y0; y < y1; y++) {
        int16_t *row = plane + (size_t)y * stride;
        uint32_t x = x0;
#if RWT_HAS_NEON
        for (; x + 8 <= x1; x += 8) {
            int16x8_t q16 = vld1q_s16(row + x);
            int32x4_t q_lo = vmovl_s16(vget_low_s16(q16));
            int32x4_t q_hi = vmovl_s16(vget_high_s16(q16));
            int32x4_t adj_lo = vorrq_s32(
                vandq_s32(vreinterpretq_s32_u32(vcgtq_s32(q_lo, vzero)), vpos_bias),
                vandq_s32(vreinterpretq_s32_u32(vcltq_s32(q_lo, vzero)), vneg_bias));
            int32x4_t adj_hi = vorrq_s32(
                vandq_s32(vreinterpretq_s32_u32(vcgtq_s32(q_hi, vzero)), vpos_bias),
                vandq_s32(vreinterpretq_s32_u32(vcltq_s32(q_hi, vzero)), vneg_bias));
            int32x4_t val_lo = vmlaq_s32(adj_lo, q_lo, vq);
            int32x4_t val_hi = vmlaq_s32(adj_hi, q_hi, vq);
            vst1q_s16(row + x, vcombine_s16(vqmovn_s32(val_lo), vqmovn_s32(val_hi)));
        }
#elif RWT_HAS_AVX2
        for (; x + 8 <= x1; x += 8) {
            __m128i q16 = _mm_loadu_si128((const __m128i *)(const void *)(row + x));
            __m256i q32 = _mm256_cvtepi16_epi32(q16);
            __m256i adj = _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpgt_epi32(q32, vzero), vpos_bias),
                _mm256_and_si256(_mm256_cmpgt_epi32(vzero, q32), vneg_bias));
            __m256i val = _mm256_add_epi32(_mm256_mullo_epi32(q32, vq), adj);
            __m256i packed = _mm256_packs_epi32(val, val);
            packed = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm_storeu_si128((__m128i *)(void *)(row + x), _mm256_castsi256_si128(packed));
        }
#elif RWT_HAS_SSE2
        for (; x + 8 <= x1; x += 8) {
            __m128i q16    = _mm_loadu_si128((const __m128i *)(const void *)(row + x));
            __m128i lo16   = _mm_mullo_epi16(q16, vq16);
            __m128i hi16   = _mm_mulhi_epi16(q16, vq16);
            __m128i p_lo   = _mm_unpacklo_epi16(lo16, hi16);
            __m128i p_hi   = _mm_unpackhi_epi16(lo16, hi16);
            __m128i sign16 = _mm_srai_epi16(q16, 15);
            __m128i q_lo   = _mm_unpacklo_epi16(q16, sign16);
            __m128i q_hi   = _mm_unpackhi_epi16(q16, sign16);
            __m128i adj_lo = _mm_or_si128(
                _mm_and_si128(_mm_cmpgt_epi32(q_lo, vzero), vpos_bias),
                _mm_and_si128(_mm_cmpgt_epi32(vzero, q_lo), vneg_bias));
            __m128i adj_hi = _mm_or_si128(
                _mm_and_si128(_mm_cmpgt_epi32(q_hi, vzero), vpos_bias),
                _mm_and_si128(_mm_cmpgt_epi32(vzero, q_hi), vneg_bias));
            p_lo = _mm_add_epi32(p_lo, adj_lo);
            p_hi = _mm_add_epi32(p_hi, adj_hi);
            _mm_storeu_si128((__m128i *)(void *)(row + x), _mm_packs_epi32(p_lo, p_hi));
        }
#endif
        for (; x < x1; x++) {
            int32_t q = row[x];
            int32_t sign = (q > 0) - (q < 0);
            int32_t val = q * qstep + sign * bias;
            if (val < -32768) val = -32768;
            if (val > 32767) val = 32767;
            row[x] = (int16_t)val;
        }
    }
}

static inline void compute_subband_qsteps(
    uint8_t lv, uint16_t base_qstep, uint8_t channel, uint8_t wavelet_type,
    int32_t *out_lh_hl, int32_t *out_hh)
{
    /*
     * Exact inverse 2D synthesis L2-norm ratios (normalized to HL0 = 1.0):
     *   5/3: HL0=1.000 HH0=1.445 | HL1=0.652 HH1=1.127 | HL2=0.356 HH2=0.655 | HL3=0.193 HH3=0.356
     *   9/7: HL0=1.000 HH0=1.942 | HL1=0.506 HH1=1.045 | HL2=0.242 HH2=0.486 | HL3=0.120 HH3=0.242
     */
    double s_lh_hl, s_hh;
    if (wavelet_type == RWT_WAVELET_97) {
        if (lv == 0)      { s_lh_hl = 1.000; s_hh = 1.942; }
        else if (lv == 1) { s_lh_hl = 0.506; s_hh = 1.045; }
        else if (lv == 2) { s_lh_hl = 0.242; s_hh = 0.486; }
        else              { s_lh_hl = 0.120; s_hh = 0.242; }
    } else {
        if (lv == 0)      { s_lh_hl = 1.000; s_hh = 1.445; }
        else if (lv == 1) { s_lh_hl = 0.652; s_hh = 1.127; }
        else if (lv == 2) { s_lh_hl = 0.356; s_hh = 0.655; }
        else              { s_lh_hl = 0.193; s_hh = 0.356; }
    }

    /* Exact YCoCg-R inverse L2 channel norm ratios: Y=1.00, Cg=2.00, Co=2.45 */
    double ch_mult = 1.0;
    if (channel == 1)      ch_mult = 2.45;
    else if (channel == 2) ch_mult = 2.00;

    int32_t q_lh_hl = (int32_t)((double)base_qstep * s_lh_hl * ch_mult + 0.5);
    int32_t q_hh    = (int32_t)((double)base_qstep * s_hh * ch_mult + 0.5);
    if (q_lh_hl < 1) q_lh_hl = 1;
    if (q_hh < 1) q_hh = 1;
    *out_lh_hl = q_lh_hl;
    *out_hh = q_hh;
}

void rwt_quantize_plane(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type)
{
    if (!plane || base_qstep <= 1) return;

    uint32_t w = width, h = height;
    for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
        if (w <= 1 && h <= 1) break;
        uint32_t nw = (w + 1) / 2;
        uint32_t nh = (h + 1) / 2;

        int32_t q_lh_hl, q_hh;
        compute_subband_qsteps(lv, base_qstep, channel, wavelet_type, &q_lh_hl, &q_hh);

        if (lv == 0) {
            quantize_rect_soft_deadzone(plane, width, nw, 0,  w, nh, q_lh_hl);
            quantize_rect_soft_deadzone(plane, width, 0,  nh, nw, h, q_lh_hl);
            quantize_rect_soft_deadzone(plane, width, nw, nh, w,  h, q_hh);
        } else {
            quantize_rect_uniform(plane, width, nw, 0,  w, nh, q_lh_hl);
            quantize_rect_uniform(plane, width, 0,  nh, nw, h, q_lh_hl);
            quantize_rect_uniform(plane, width, nw, nh, w,  h, q_hh);
        }

        w = nw;
        h = nh;
    }

    int32_t q_ll = (base_qstep >= 32) ? 2 : 1;
    quantize_rect_uniform(plane, width, 0, 0, w, h, q_ll);
}

void rwt_dequantize_plane(
    int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type)
{
    if (!plane || base_qstep <= 1) return;

    uint32_t w = width, h = height;
    for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
        if (w <= 1 && h <= 1) break;
        uint32_t nw = (w + 1) / 2;
        uint32_t nh = (h + 1) / 2;

        int32_t q_lh_hl, q_hh;
        compute_subband_qsteps(lv, base_qstep, channel, wavelet_type, &q_lh_hl, &q_hh);

        if (lv == 0) {
            dequantize_rect_soft_deadzone(plane, width, nw, 0,  w, nh, q_lh_hl);
            dequantize_rect_soft_deadzone(plane, width, 0,  nh, nw, h, q_lh_hl);
            dequantize_rect_soft_deadzone(plane, width, nw, nh, w,  h, q_hh);
        } else {
            dequantize_rect_uniform(plane, width, nw, 0,  w, nh, q_lh_hl);
            dequantize_rect_uniform(plane, width, 0,  nh, nw, h, q_lh_hl);
            dequantize_rect_uniform(plane, width, nw, nh, w,  h, q_hh);
        }

        w = nw;
        h = nh;
    }

    int32_t q_ll = (base_qstep >= 32) ? 2 : 1;
    dequantize_rect_uniform(plane, width, 0, 0, w, h, q_ll);
}

/* === Subband Packing & LL MED Spatial Prediction (int16) (SPEC §3) === */

static inline int16_t med_predict(int16_t a, int16_t b, int16_t c) {
    int32_t mn = (a < b) ? a : b;
    int32_t mx = (a > b) ? a : b;
    int32_t p = (int32_t)a + (int32_t)b - (int32_t)c;
    if (p < mn) p = mn;
    if (p > mx) p = mx;
    return (int16_t)p;
}

static inline size_t pack_rect(
    const int16_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    int16_t *dst)
{
    size_t k = 0;
    uint32_t rw = x1 - x0;
    for (uint32_t y = y0; y < y1; y++) {
        memcpy(dst + k, plane + (size_t)y * stride + x0, rw * sizeof(int16_t));
        k += rw;
    }
    return k;
}

static inline size_t unpack_rect(
    const int16_t *src,
    int16_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
    size_t k = 0;
    uint32_t rw = x1 - x0;
    for (uint32_t y = y0; y < y1; y++) {
        memcpy(plane + (size_t)y * stride + x0, src + k, rw * sizeof(int16_t));
        k += rw;
    }
    return k;
}

void rwt_subband_pack_with_med(
    const int16_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int16_t *out_linear,
    size_t *out_ll_count)
{
    uint32_t ws[RWT_WAVELET_MAX_LEVELS_CAP], hs[RWT_WAVELET_MAX_LEVELS_CAP];
    uint8_t actual = 0;
    uint32_t w = width, h = height;
    if (width > 1 && height > 1) {
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            ws[actual] = w;
            hs[actual] = h;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }

    size_t pos = 0;
    if (h > 0 && w > 0) {
        const int16_t *row0 = plane;
        out_linear[pos++] = row0[0];
        for (uint32_t x = 1; x < w; x++) {
            out_linear[pos++] = (int16_t)(row0[x] - row0[x - 1]);
        }
        for (uint32_t y = 1; y < h; y++) {
            const int16_t *row = plane + (size_t)y * width;
            const int16_t *prev = plane + (size_t)(y - 1) * width;
            out_linear[pos++] = (int16_t)(row[0] - prev[0]);
            for (uint32_t x = 1; x < w; x++) {
                out_linear[pos++] = (int16_t)(row[x] - med_predict(row[x - 1], prev[x], prev[x - 1]));
            }
        }
    }
    if (out_ll_count) *out_ll_count = pos;

    for (int lv = (int)actual - 1; lv >= 0; lv--) {
        uint32_t cw = ws[lv], ch = hs[lv];
        uint32_t nw = (cw + 1) / 2, nh = (ch + 1) / 2;
        pos += pack_rect(plane, width, nw, 0,  cw, nh, out_linear + pos);
        pos += pack_rect(plane, width, 0,  nh, nw, ch, out_linear + pos);
        pos += pack_rect(plane, width, nw, nh, cw, ch, out_linear + pos);
    }
}

void rwt_subband_unpack_with_med(
    const int16_t *in_linear,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int16_t *plane)
{
    uint32_t ws[RWT_WAVELET_MAX_LEVELS_CAP], hs[RWT_WAVELET_MAX_LEVELS_CAP];
    uint8_t actual = 0;
    uint32_t w = width, h = height;
    if (width > 1 && height > 1) {
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            ws[actual] = w;
            hs[actual] = h;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }

    size_t pos = 0;
    if (h > 0 && w > 0) {
        int16_t *row0 = plane;
        row0[0] = in_linear[pos++];
        for (uint32_t x = 1; x < w; x++) {
            row0[x] = (int16_t)(in_linear[pos++] + row0[x - 1]);
        }
        for (uint32_t y = 1; y < h; y++) {
            int16_t *row = plane + (size_t)y * width;
            const int16_t *prev = plane + (size_t)(y - 1) * width;
            row[0] = (int16_t)(in_linear[pos++] + prev[0]);
            for (uint32_t x = 1; x < w; x++) {
                row[x] = (int16_t)(in_linear[pos++] + med_predict(row[x - 1], prev[x], prev[x - 1]));
            }
        }
    }

    for (int lv = (int)actual - 1; lv >= 0; lv--) {
        uint32_t cw = ws[lv], ch = hs[lv];
        uint32_t nw = (cw + 1) / 2, nh = (ch + 1) / 2;
        pos += unpack_rect(in_linear + pos, plane, width, nw, 0,  cw, nh);
        pos += unpack_rect(in_linear + pos, plane, width, 0,  nh, nw, ch);
        pos += unpack_rect(in_linear + pos, plane, width, nw, nh, cw, ch);
    }
}

/* === High-Bit-Depth (10/12/16-bit & FP16) Color Transform (SPEC §4) === */

static inline uint16_t f16_to_ordered_u16(uint16_t h) {
    uint16_t mask = (uint16_t)(-(int16_t)(h >> 15)) | 0x8000u;
    return (uint16_t)(h ^ mask);
}

static inline uint16_t ordered_u16_to_f16(uint16_t u) {
    uint16_t mask = (uint16_t)(((u >> 15) - 1u) | 0x8000u);
    return (uint16_t)(u ^ mask);
}

static inline uint16_t clamp_hbd_sample(int64_t v, int64_t min_val, int64_t max_val) {
    if (v < min_val) return (uint16_t)min_val;
    if (v > max_val) return (uint16_t)max_val;
    return (uint16_t)v;
}

void rwt_rgb16_to_ycocg_r_i32(
    const uint16_t *src,
    uint32_t width,
    uint32_t height,
    uint32_t stride_samples,
    uint8_t channels,
    uint8_t is_float,
    int32_t *y_out,
    int32_t *co_out,
    int32_t *cg_out,
    int32_t *a_out)
{
    if (channels == 1) {
        for (uint32_t row = 0; row < height; row++) {
            const uint16_t *sp = src + (size_t)row * stride_samples;
            int32_t *yp = y_out + (size_t)row * width;
            if (is_float) {
                for (uint32_t x = 0; x < width; x++) yp[x] = (int32_t)f16_to_ordered_u16(sp[x]);
            } else {
                for (uint32_t x = 0; x < width; x++) yp[x] = (int32_t)sp[x];
            }
        }
        return;
    }

    for (uint32_t row = 0; row < height; row++) {
        const uint16_t *sp = src + (size_t)row * stride_samples;
        int32_t *yp = y_out + (size_t)row * width;
        int32_t *cop = co_out + (size_t)row * width;
        int32_t *cgp = cg_out + (size_t)row * width;
        int32_t *ap = a_out ? (a_out + (size_t)row * width) : NULL;
        for (uint32_t x = 0; x < width; x++) {
            const uint16_t *p = sp + (size_t)x * channels;
            int32_t r = (int32_t)(is_float ? f16_to_ordered_u16(p[0]) : p[0]);
            int32_t g = (int32_t)(is_float ? f16_to_ordered_u16(p[1]) : p[1]);
            int32_t b = (int32_t)(is_float ? f16_to_ordered_u16(p[2]) : p[2]);
            int32_t co = r - b;
            int32_t t  = b + (co >> 1);
            int32_t cg = g - t;
            int32_t y  = t + (cg >> 1);
            yp[x] = y;
            cop[x] = co;
            cgp[x] = cg;
            if (ap) {
                ap[x] = (int32_t)(is_float ? f16_to_ordered_u16(p[3]) : p[3]);
            }
        }
    }
}

void rwt_ycocg_r_to_rgb16_i32(
    const int32_t *y_in,
    const int32_t *co_in,
    const int32_t *cg_in,
    const int32_t *a_in,
    uint32_t width,
    uint32_t height,
    uint32_t stride_samples,
    uint8_t channels,
    uint8_t bit_depth,
    uint8_t is_float,
    uint8_t is_lossless,
    uint16_t *dst)
{
    /* In lossy float16 mode, clamp ordered u16 to finite binary16 [-65504, +65504] = [0x0400, 0xFBFF] */
    int64_t min_val = (is_float && !is_lossless) ? 0x0400 : 0;
    int64_t max_val = (is_float && !is_lossless) ? 0xFBFF : ((1 << bit_depth) - 1);

    if (channels == 1) {
        for (uint32_t row = 0; row < height; row++) {
            const int32_t *yp = y_in + (size_t)row * width;
            uint16_t *dp = dst + (size_t)row * stride_samples;
            if (is_float) {
                for (uint32_t x = 0; x < width; x++) {
                    dp[x] = ordered_u16_to_f16(clamp_hbd_sample((int64_t)yp[x], min_val, max_val));
                }
            } else {
                for (uint32_t x = 0; x < width; x++) {
                    dp[x] = clamp_hbd_sample((int64_t)yp[x], min_val, max_val);
                }
            }
        }
        return;
    }

    for (uint32_t row = 0; row < height; row++) {
        const int32_t *yp = y_in + (size_t)row * width;
        const int32_t *cop = co_in + (size_t)row * width;
        const int32_t *cgp = cg_in + (size_t)row * width;
        const int32_t *ap = a_in ? (a_in + (size_t)row * width) : NULL;
        uint16_t *dp = dst + (size_t)row * stride_samples;
        for (uint32_t x = 0; x < width; x++) {
            int64_t y  = (int64_t)yp[x];
            int64_t co = (int64_t)cop[x];
            int64_t cg = (int64_t)cgp[x];
            int64_t t  = y - (cg >> 1);
            int64_t g  = cg + t;
            int64_t b  = t - (co >> 1);
            int64_t r  = b + co;
            uint16_t ru = clamp_hbd_sample(r, min_val, max_val);
            uint16_t gu = clamp_hbd_sample(g, min_val, max_val);
            uint16_t bu = clamp_hbd_sample(b, min_val, max_val);
            uint16_t *p = dp + (size_t)x * channels;
            p[0] = is_float ? ordered_u16_to_f16(ru) : ru;
            p[1] = is_float ? ordered_u16_to_f16(gu) : gu;
            p[2] = is_float ? ordered_u16_to_f16(bu) : bu;
            if (channels == 4) {
                uint16_t au = ap ? clamp_hbd_sample((int64_t)ap[x], min_val, max_val) : (uint16_t)max_val;
                p[3] = is_float ? ordered_u16_to_f16(au) : au;
            }
        }
    }
}

/* === High-Bit-Depth 5/3 & 9/7 Wavelet Lifting (int32) (SPEC §4) === */

static void lift53_forward_1d_i32(int32_t *line, uint32_t n, int32_t *tmp) {
    if (n <= 1) return;
    uint32_t n_low = (n + 1) / 2;
    uint32_t n_high = n / 2;
    int32_t *low = tmp;
    int32_t *high = tmp + n_low;

    uint32_t i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 4 <= n_high; i += 4) {
        rwt_v4i32 ev, od;
        rwt_deinterleave_v4i32(rwt_load_v4i32(line + 2 * i), rwt_load_v4i32(line + 2 * i + 4), &ev, &od);
        rwt_store_v4i32(low + i, ev);
        rwt_store_v4i32(high + i, od);
    }
#endif
    for (; i < n_high; i++) {
        low[i] = line[2 * i];
        high[i] = line[2 * i + 1];
    }
    if (n_low > n_high) low[n_low - 1] = line[2 * (n_low - 1)];

    i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 4 < n_low && i + 4 <= n_high; i += 4) {
        rwt_v4i32 avg = rwt_hadd_v4i32(rwt_load_v4i32(low + i), rwt_load_v4i32(low + i + 1));
        rwt_store_v4i32(high + i, rwt_load_v4i32(high + i) - avg);
    }
#endif
    for (; i < n_high; i++) {
        int32_t l1 = (i + 1 < n_low) ? low[i + 1] : low[i];
        high[i] -= (low[i] + l1) >> 1;
    }

    low[0] += (high[0] + high[0] + 2) >> 2;
    i = 1;
#if RWT_HAS_GNU_VEC
    const rwt_v4i32 two = RWT_SPLAT_V4I32(2);
    for (; i + 4 <= n_high; i += 4) {
        rwt_v4i32 s = rwt_load_v4i32(high + i - 1) + rwt_load_v4i32(high + i) + two;
        rwt_store_v4i32(low + i, rwt_load_v4i32(low + i) + (s >> 2));
    }
#endif
    for (; i < n_low; i++) {
        int32_t h0 = high[i - 1];
        int32_t h1 = (i < n_high) ? high[i] : high[n_high - 1];
        low[i] += (h0 + h1 + 2) >> 2;
    }
    memcpy(line, tmp, n * sizeof(int32_t));
}

static void lift53_inverse_1d_i32(int32_t *line, uint32_t n, int32_t *tmp) {
    if (n <= 1) return;
    uint32_t n_low = (n + 1) / 2;
    uint32_t n_high = n / 2;
    memcpy(tmp, line, n * sizeof(int32_t));
    int32_t *low = tmp;
    int32_t *high = tmp + n_low;

    low[0] = clamp_i64_to_i32((int64_t)low[0] - (((int64_t)high[0] + (int64_t)high[0] + 2) >> 2));
    for (uint32_t i = 1; i < n_low; i++) {
        int64_t h0 = (int64_t)high[i - 1];
        int64_t h1 = (int64_t)((i < n_high) ? high[i] : high[n_high - 1]);
        low[i] = clamp_i64_to_i32((int64_t)low[i] - ((h0 + h1 + 2) >> 2));
    }

    for (uint32_t i = 0; i < n_high; i++) {
        int64_t l0 = (int64_t)low[i];
        int64_t l1 = (int64_t)((i + 1 < n_low) ? low[i + 1] : low[i]);
        high[i] = clamp_i64_to_i32((int64_t)high[i] + ((l0 + l1) >> 1));
    }

    uint32_t i = 0;
#if RWT_HAS_GNU_VEC
    for (; i + 4 <= n_high; i += 4) {
        rwt_v4i32 lo, hi;
        rwt_interleave_v4i32(rwt_load_v4i32(low + i), rwt_load_v4i32(high + i), &lo, &hi);
        rwt_store_v4i32(line + 2 * i, lo);
        rwt_store_v4i32(line + 2 * i + 4, hi);
    }
#endif
    for (; i < n_high; i++) {
        line[2 * i] = low[i];
        line[2 * i + 1] = high[i];
    }
    if (n_low > n_high) line[2 * (n_low - 1)] = low[n_low - 1];
}

static void lift53_forward_vert_i32(int32_t *plane, uint32_t stride, uint32_t w, uint32_t h, int32_t *scratch) {
    if (h <= 1) return;
    uint32_t n_low = (h + 1) / 2;
    uint32_t n_high = h / 2;

    for (uint32_t r = 0; r < n_low; r++) {
        memcpy(scratch + (size_t)r * w, plane + (size_t)(2 * r) * stride, w * sizeof(int32_t));
    }
    for (uint32_t r = 0; r < n_high; r++) {
        memcpy(scratch + (size_t)(n_low + r) * w, plane + (size_t)(2 * r + 1) * stride, w * sizeof(int32_t));
    }

    for (uint32_t r = 0; r < n_high; r++) {
        const int32_t *l0 = scratch + (size_t)r * w;
        const int32_t *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * w;
        int32_t *hp = scratch + (size_t)(n_low + r) * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        for (; x + 4 <= w; x += 4) {
            rwt_v4i32 avg = rwt_hadd_v4i32(rwt_load_v4i32(l0 + x), rwt_load_v4i32(l1 + x));
            rwt_store_v4i32(hp + x, rwt_load_v4i32(hp + x) - avg);
        }
#endif
        for (; x < w; x++) hp[x] -= (l0[x] + l1[x]) >> 1;
    }

    for (uint32_t r = 0; r < n_low; r++) {
        const int32_t *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * w;
        const int32_t *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * w;
        int32_t *lp = scratch + (size_t)r * w;
        uint32_t x = 0;
#if RWT_HAS_GNU_VEC
        const rwt_v4i32 two = RWT_SPLAT_V4I32(2);
        for (; x + 4 <= w; x += 4) {
            rwt_v4i32 s = rwt_load_v4i32(h0 + x) + rwt_load_v4i32(h1 + x) + two;
            rwt_store_v4i32(lp + x, rwt_load_v4i32(lp + x) + (s >> 2));
        }
#endif
        for (; x < w; x++) lp[x] += (h0[x] + h1[x] + 2) >> 2;
    }

    for (uint32_t r = 0; r < h; r++) {
        memcpy(plane + (size_t)r * stride, scratch + (size_t)r * w, w * sizeof(int32_t));
    }
}

static void lift53_inverse_vert_i32(int32_t *plane, uint32_t stride, uint32_t w, uint32_t h, int32_t *scratch) {
    if (h <= 1) return;
    uint32_t n_low = (h + 1) / 2;
    uint32_t n_high = h / 2;

    for (uint32_t r = 0; r < h; r++) {
        memcpy(scratch + (size_t)r * w, plane + (size_t)r * stride, w * sizeof(int32_t));
    }

    for (uint32_t r = 0; r < n_low; r++) {
        const int32_t *h0 = scratch + (size_t)(n_low + ((r > 0) ? (r - 1) : 0)) * w;
        const int32_t *h1 = scratch + (size_t)(n_low + ((r < n_high) ? r : (n_high - 1))) * w;
        int32_t *lp = scratch + (size_t)r * w;
        for (uint32_t x = 0; x < w; x++) {
            lp[x] = clamp_i64_to_i32((int64_t)lp[x] - (((int64_t)h0[x] + (int64_t)h1[x] + 2) >> 2));
        }
    }

    for (uint32_t r = 0; r < n_high; r++) {
        const int32_t *l0 = scratch + (size_t)r * w;
        const int32_t *l1 = scratch + (size_t)((r + 1 < n_low) ? (r + 1) : r) * w;
        int32_t *hp = scratch + (size_t)(n_low + r) * w;
        for (uint32_t x = 0; x < w; x++) {
            hp[x] = clamp_i64_to_i32((int64_t)hp[x] + (((int64_t)l0[x] + (int64_t)l1[x]) >> 1));
        }
    }

    for (uint32_t r = 0; r < n_low; r++) {
        memcpy(plane + (size_t)(2 * r) * stride, scratch + (size_t)r * w, w * sizeof(int32_t));
    }
    for (uint32_t r = 0; r < n_high; r++) {
        memcpy(plane + (size_t)(2 * r + 1) * stride, scratch + (size_t)(n_low + r) * w, w * sizeof(int32_t));
    }
}

rwt_status_t rwt_wavelet_forward_2d_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type)
{
    if (!plane || width <= 1 || height <= 1 || levels == 0) return RWT_OK;
    size_t max_elems = (size_t)width * (size_t)height;

    if (wavelet_type == RWT_WAVELET_53) {
        /* Reuse tls_scratch_97 (same 256 KB size) to add 0 KB TLS footprint */
        int32_t *heap = NULL;
        int32_t *scratch = (max_elems <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_97_u.i32
            : (heap = (int32_t *)malloc(max_elems * sizeof(int32_t)));
        if (!scratch) return RWT_ERR_OOM;
        uint32_t w = width, h = height;
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            for (uint32_t y = 0; y < h; y++) {
                lift53_forward_1d_i32(plane + (size_t)y * width, w, scratch);
            }
            lift53_forward_vert_i32(plane, width, w, h, scratch);
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
        free(heap);
    } else {
        float *heap_p = NULL, *heap_s = NULL;
        float *fplane = (max_elems <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_plane_97
            : (heap_p = (float *)malloc(max_elems * sizeof(float)));
        float *fscratch = (max_elems <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_97
            : (heap_s = (float *)malloc(max_elems * sizeof(float)));
        if (!fplane || !fscratch) { free(heap_p); free(heap_s); return RWT_ERR_OOM; }

        for (size_t i = 0; i < max_elems; i++) fplane[i] = (float)plane[i];
        uint32_t w = width, h = height;
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            for (uint32_t y = 0; y < h; y++) {
                lift97_forward_1d_f32(fplane + (size_t)y * width, w, fscratch);
            }
            lift97_forward_vertical_f32(fplane, width, w, h, fscratch);
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
        for (size_t i = 0; i < max_elems; i++) {
            float v = fplane[i];
            if (v > 2147483520.0f) v = 2147483520.0f;
            if (v < -2147483520.0f) v = -2147483520.0f;
            int32_t r = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            plane[i] = r;
        }
        free(heap_p);
        free(heap_s);
    }
    return RWT_OK;
}

rwt_status_t rwt_wavelet_inverse_2d_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint8_t wavelet_type)
{
    if (!plane || width <= 1 || height <= 1 || levels == 0) return RWT_OK;
    uint32_t ws[RWT_WAVELET_MAX_LEVELS_CAP], hs[RWT_WAVELET_MAX_LEVELS_CAP];
    uint8_t actual = 0;
    uint32_t w = width, h = height;
    for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
        if (w <= 1 && h <= 1) break;
        ws[actual] = w;
        hs[actual] = h;
        actual++;
        w = (w + 1) / 2;
        h = (h + 1) / 2;
    }
    size_t max_elems = (size_t)width * (size_t)height;

    if (wavelet_type == RWT_WAVELET_53) {
        int32_t *heap = NULL;
        int32_t *scratch = (max_elems <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_97_u.i32
            : (heap = (int32_t *)malloc(max_elems * sizeof(int32_t)));
        if (!scratch) return RWT_ERR_OOM;
        for (int lv = (int)actual - 1; lv >= 0; lv--) {
            uint32_t cw = ws[lv], ch = hs[lv];
            lift53_inverse_vert_i32(plane, width, cw, ch, scratch);
            for (uint32_t y = 0; y < ch; y++) {
                lift53_inverse_1d_i32(plane + (size_t)y * width, cw, scratch);
            }
        }
        free(heap);
    } else {
        float *heap_p = NULL, *heap_s = NULL;
        float *fplane = (max_elems <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_plane_97
            : (heap_p = (float *)malloc(max_elems * sizeof(float)));
        float *fscratch = (max_elems <= RWT_TLS_TILE_MAX_PIXELS)
            ? tls_scratch_97
            : (heap_s = (float *)malloc(max_elems * sizeof(float)));
        if (!fplane || !fscratch) { free(heap_p); free(heap_s); return RWT_ERR_OOM; }

        for (size_t i = 0; i < max_elems; i++) fplane[i] = (float)plane[i];
        for (int lv = (int)actual - 1; lv >= 0; lv--) {
            uint32_t cw = ws[lv], ch = hs[lv];
            lift97_inverse_vertical_f32(fplane, width, cw, ch, fscratch);
            for (uint32_t y = 0; y < ch; y++) {
                lift97_inverse_1d_f32(fplane + (size_t)y * width, cw, fscratch);
            }
        }
        for (size_t i = 0; i < max_elems; i++) {
            float v = fplane[i];
            if (v > 2147483520.0f) v = 2147483520.0f;
            if (v < -2147483520.0f) v = -2147483520.0f;
            int32_t r = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            plane[i] = r;
        }
        free(heap_p);
        free(heap_s);
    }
    return RWT_OK;
}

/* === High-Bit-Depth Quantization & Subband Packing (int32) (SPEC §4) === */

static void quant_rect_uniform_i32(
    int32_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int32_t q)
{
    if (q <= 1) return;
    int32_t half = q / 2;
    uint32_t uq = (uint32_t)q;
    uint32_t sh = 0;
    while (sh < 20u && (1u << sh) < uq) sh++;
    uint64_t rcp = ((1ULL << (32u + sh)) + (uint64_t)uq - 1ULL) / (uint64_t)uq;
    uint32_t rshift = 32u + sh;
    for (uint32_t y = y0; y < y1; y++) {
        int32_t *row = plane + (size_t)y * stride;
        for (uint32_t x = x0; x < x1; x++) {
            int32_t v = row[x];
            int32_t sign = (v < 0) ? -1 : 0;
            uint32_t a = (uint32_t)((v ^ sign) - sign) + (uint32_t)half;
            int32_t quot = (int32_t)(((uint64_t)a * rcp) >> rshift);
            row[x] = (quot ^ sign) - sign;
        }
    }
}

static void quant_rect_deadzone_i32(
    int32_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int32_t q)
{
    if (q <= 1) return;
    int32_t bias = q / 4;
    uint32_t uq = (uint32_t)q;
    uint32_t sh = 0;
    while (sh < 20u && (1u << sh) < uq) sh++;
    uint64_t rcp = ((1ULL << (32u + sh)) + (uint64_t)uq - 1ULL) / (uint64_t)uq;
    uint32_t rshift = 32u + sh;
    for (uint32_t y = y0; y < y1; y++) {
        int32_t *row = plane + (size_t)y * stride;
        for (uint32_t x = x0; x < x1; x++) {
            int32_t v = row[x];
            int32_t sign = (v < 0) ? -1 : 0;
            uint32_t a = (uint32_t)((v ^ sign) - sign) + (uint32_t)bias;
            int32_t quot = (int32_t)(((uint64_t)a * rcp) >> rshift);
            row[x] = (quot ^ sign) - sign;
        }
    }
}

static void dequant_rect_uniform_i32(
    int32_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int32_t q)
{
    if (q <= 1) return;
    for (uint32_t y = y0; y < y1; y++) {
        int32_t *row = plane + (size_t)y * stride;
        for (uint32_t x = x0; x < x1; x++) {
            row[x] = clamp_i64_to_i32((int64_t)row[x] * (int64_t)q);
        }
    }
}

static void dequant_rect_deadzone_i32(
    int32_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int32_t q)
{
    if (q <= 1) return;
    /* Intentional midpoint reconstruction bias (q/4) for HBD/i32 (vs q/8 Laplacian MMSE centroid on 8-bit/i16). */
    int64_t off = (int64_t)(q / 4);
    for (uint32_t y = y0; y < y1; y++) {
        int32_t *row = plane + (size_t)y * stride;
        for (uint32_t x = x0; x < x1; x++) {
            int64_t v = (int64_t)row[x];
            if (v > 0)      row[x] = clamp_i64_to_i32(v * (int64_t)q + off);
            else if (v < 0) row[x] = clamp_i64_to_i32(v * (int64_t)q - off);
        }
    }
}

void rwt_quantize_plane_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type,
    uint8_t bit_depth)
{
    if (!plane || base_qstep <= 1) return;
    uint32_t w = width, h = height;
    for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
        if (w <= 1 && h <= 1) break;
        uint32_t nw = (w + 1) / 2, nh = (h + 1) / 2;
        int32_t q_hv, q_hh;
        compute_subband_qsteps(lv, base_qstep, channel, wavelet_type, &q_hv, &q_hh);
        if (lv == 0) {
            quant_rect_deadzone_i32(plane, width, nw, 0,  w,  nh, q_hv);
            quant_rect_deadzone_i32(plane, width, 0,  nh, nw, h,  q_hv);
            quant_rect_deadzone_i32(plane, width, nw, nh, w,  h,  q_hh);
        } else {
            quant_rect_uniform_i32(plane, width, nw, 0,  w,  nh, q_hv);
            quant_rect_uniform_i32(plane, width, 0,  nh, nw, h,  q_hv);
            quant_rect_uniform_i32(plane, width, nw, nh, w,  h,  q_hh);
        }
        w = nw; h = nh;
    }
    int32_t ll_thresh = 32 * (1 << (bit_depth > 8 ? (bit_depth - 8) : 0));
    int32_t q_ll = ((int32_t)base_qstep >= ll_thresh) ? 2 : 1;
    quant_rect_uniform_i32(plane, width, 0, 0, w, h, q_ll);
}

void rwt_dequantize_plane_i32(
    int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    uint16_t base_qstep,
    uint8_t channel,
    uint8_t wavelet_type,
    uint8_t bit_depth)
{
    if (!plane || base_qstep <= 1) return;
    uint32_t w = width, h = height;
    for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
        if (w <= 1 && h <= 1) break;
        uint32_t nw = (w + 1) / 2, nh = (h + 1) / 2;
        int32_t q_hv, q_hh;
        compute_subband_qsteps(lv, base_qstep, channel, wavelet_type, &q_hv, &q_hh);
        if (lv == 0) {
            dequant_rect_deadzone_i32(plane, width, nw, 0,  w,  nh, q_hv);
            dequant_rect_deadzone_i32(plane, width, 0,  nh, nw, h,  q_hv);
            dequant_rect_deadzone_i32(plane, width, nw, nh, w,  h,  q_hh);
        } else {
            dequant_rect_uniform_i32(plane, width, nw, 0,  w,  nh, q_hv);
            dequant_rect_uniform_i32(plane, width, 0,  nh, nw, h,  q_hv);
            dequant_rect_uniform_i32(plane, width, nw, nh, w,  h,  q_hh);
        }
        w = nw; h = nh;
    }
    int32_t ll_thresh = 32 * (1 << (bit_depth > 8 ? (bit_depth - 8) : 0));
    int32_t q_ll = ((int32_t)base_qstep >= ll_thresh) ? 2 : 1;
    dequant_rect_uniform_i32(plane, width, 0, 0, w, h, q_ll);
}

static inline int32_t med_predict_i32(int32_t a, int32_t b, int32_t c) {
    int64_t mn = (a < b) ? (int64_t)a : (int64_t)b;
    int64_t mx = (a > b) ? (int64_t)a : (int64_t)b;
    int64_t p = (int64_t)a + (int64_t)b - (int64_t)c;
    if (p < mn) p = mn;
    if (p > mx) p = mx;
    return (int32_t)p;
}

static size_t pack_rect_i32(
    const int32_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, int32_t *dst)
{
    size_t k = 0;
    uint32_t rw = x1 - x0;
    for (uint32_t y = y0; y < y1; y++) {
        memcpy(dst + k, plane + (size_t)y * stride + x0, rw * sizeof(int32_t));
        k += rw;
    }
    return k;
}

static size_t unpack_rect_i32(
    const int32_t *src, int32_t *plane, uint32_t stride,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
{
    size_t k = 0;
    uint32_t rw = x1 - x0;
    for (uint32_t y = y0; y < y1; y++) {
        memcpy(plane + (size_t)y * stride + x0, src + k, rw * sizeof(int32_t));
        k += rw;
    }
    return k;
}

void rwt_subband_pack_with_med_i32(
    const int32_t *plane,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int32_t *out_linear,
    size_t *out_ll_count)
{
    uint32_t ws[RWT_WAVELET_MAX_LEVELS_CAP], hs[RWT_WAVELET_MAX_LEVELS_CAP];
    uint8_t actual = 0;
    uint32_t w = width, h = height;
    if (width > 1 && height > 1) {
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            ws[actual] = w;
            hs[actual] = h;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }

    size_t pos = 0;
    for (uint32_t y = 0; y < h; y++) {
        const int32_t *row = plane + (size_t)y * width;
        const int32_t *prev = (y > 0) ? (plane + (size_t)(y - 1) * width) : NULL;
        for (uint32_t x = 0; x < w; x++) {
            int32_t pred;
            if (y == 0 && x == 0) pred = 0;
            else if (y == 0) pred = row[x - 1];
            else if (x == 0) pred = prev[0];
            else pred = med_predict_i32(row[x - 1], prev[x], prev[x - 1]);
            out_linear[pos++] = (int32_t)((uint32_t)row[x] - (uint32_t)pred);
        }
    }
    if (out_ll_count) *out_ll_count = pos;

    for (int lv = (int)actual - 1; lv >= 0; lv--) {
        uint32_t cw = ws[lv], ch = hs[lv];
        uint32_t nw = (cw + 1) / 2, nh = (ch + 1) / 2;
        pos += pack_rect_i32(plane, width, nw, 0,  cw, nh, out_linear + pos);
        pos += pack_rect_i32(plane, width, 0,  nh, nw, ch, out_linear + pos);
        pos += pack_rect_i32(plane, width, nw, nh, cw, ch, out_linear + pos);
    }
}

void rwt_subband_unpack_with_med_i32(
    const int32_t *in_linear,
    uint32_t width,
    uint32_t height,
    uint8_t levels,
    int32_t *plane)
{
    uint32_t ws[RWT_WAVELET_MAX_LEVELS_CAP], hs[RWT_WAVELET_MAX_LEVELS_CAP];
    uint8_t actual = 0;
    uint32_t w = width, h = height;
    if (width > 1 && height > 1) {
        for (uint8_t lv = 0; lv < levels && lv < RWT_WAVELET_MAX_LEVELS_CAP; lv++) {
            if (w <= 1 && h <= 1) break;
            ws[actual] = w;
            hs[actual] = h;
            actual++;
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
    }

    size_t pos = 0;
    for (uint32_t y = 0; y < h; y++) {
        int32_t *row = plane + (size_t)y * width;
        const int32_t *prev = (y > 0) ? (plane + (size_t)(y - 1) * width) : NULL;
        for (uint32_t x = 0; x < w; x++) {
            int32_t pred;
            if (y == 0 && x == 0) pred = 0;
            else if (y == 0) pred = row[x - 1];
            else if (x == 0) pred = prev[0];
            else pred = med_predict_i32(row[x - 1], prev[x], prev[x - 1]);
            row[x] = (int32_t)((uint32_t)in_linear[pos++] + (uint32_t)pred);
        }
    }

    for (int lv = (int)actual - 1; lv >= 0; lv--) {
        uint32_t cw = ws[lv], ch = hs[lv];
        uint32_t nw = (cw + 1) / 2, nh = (ch + 1) / 2;
        pos += unpack_rect_i32(in_linear + pos, plane, width, nw, 0,  cw, nh);
        pos += unpack_rect_i32(in_linear + pos, plane, width, 0,  nh, nw, ch);
        pos += unpack_rect_i32(in_linear + pos, plane, width, nw, nh, cw, ch);
    }
}
