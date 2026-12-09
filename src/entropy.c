/* SPDX-License-Identifier: Apache-2.0 */
#include "ranset.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#ifndef RWT_NOINLINE
#if defined(__GNUC__) || defined(__clang__)
#define RWT_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define RWT_NOINLINE __declspec(noinline)
#else
#define RWT_NOINLINE
#endif
#endif

/* === Entropy Constants, TLS Scratch & HybridUint Tables (SPEC §3) === */

#define RWT_STREAM_MODE_HUFF4 0x00u
#define RWT_STREAM_MODE_BLOCK_QR 0x01u
#define RWT_QR_HEADER_SIZE (25u)
#define RWT_QR_BLOCK_SIZE (64u)
#define RWT_QR_Q_MAX (15u)
#define RWT_QR_MIN_COUNT (256u)
/* Max fast-path bytes per lane in one 64-coeff block: 16 quotients * 2 B (16b unary) + 8 B u64 lookahead + 8 B slack. */
#define RWT_QR_LANE_FAST_GUARD (48u)
/* Max fast-path bytes for Dense-QR remainders (k <= 14): 64 * 14 bits = 112 B + 8 B u64 lookahead. */
#define RWT_QR_REM_FAST_GUARD (120u)

#define RWT_HUFF4_BASE_HEADER_SIZE (10u)
#define RWT_HUFF_MAX_BITS 11u
#define RWT_HUFF_LUT_SIZE (1u << RWT_HUFF_MAX_BITS)
#define RWT_HUFF_LUT_MASK (RWT_HUFF_LUT_SIZE - 1u)
#define RWT_HUFF_LUT_LEN_MASK (15u)
#define RWT_HUFF_SYM_BATCH (512u)

#define RWT_HYB_DIRECT_MAX (8u)
#define RWT_HYB_ZRUN_BASE_I16 (34u)
#define RWT_HYB_ZRUN_MAX_SYM_I16 (47u)
#define RWT_HYB_ZRUN_BASE_I32 (52u)

#define RWT_ALPHABET RWT_ENTROPY_ALPHABET_SIZE
#define RWT_ALPHABET_HBD RWT_ENTROPY_ALPHABET_SIZE_HBD
#define RWT_LANES RWT_ENTROPY_LANES
#define RWT_ZRUN_MAX 32767u
#define RWT_ENTROPY_MAX_COUNT 0x1FFFFFFFu
#define RWT_HBD_COEFF_MIN (-8388608)
#define RWT_HBD_COEFF_MAX (8388607)

#define RWT_ENTROPY_TLS_MAX_COUNT 65536
static RWT_TLS uint8_t tls_extra_buf[RWT_ENTROPY_TLS_MAX_COUNT * 3 + 16];
static RWT_TLS uint8_t tls_lane_buf[RWT_ENTROPY_TLS_MAX_COUNT * 4 + 128];

static const int16_t RWT_ZIGZAG8[8] = {
    0, -1, 1, -2, 2, -3, 3, -4
};

static const uint8_t RWT_HYB_EB[52] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 3, 3, 4, 4, 5, 5,
    6, 6, 7, 7, 8, 8, 9, 9,
    10, 10, 11, 11, 12, 12, 13, 13,
    14, 14, 15, 15, 16, 16, 17, 17,
    18, 18, 19, 19, 20, 20, 21, 21,
    22, 22, 23, 23
};

static const uint32_t RWT_HYB_BASE[52] = {
    0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
    8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u,
    128u, 192u, 256u, 384u, 512u, 768u, 1024u, 1536u,
    2048u, 3072u, 4096u, 6144u, 8192u, 12288u, 16384u, 24576u,
    32768u, 49152u, 65536u, 98304u, 131072u, 196608u, 262144u, 393216u,
    524288u, 786432u, 1048576u, 1572864u, 2097152u, 3145728u, 4194304u, 6291456u,
    8388608u, 12582912u, 16777216u, 25165824u
};

static const uint32_t RWT_BIT_MASK[24] = {
    0x000000u, 0x000001u, 0x000003u, 0x000007u,
    0x00000Fu, 0x00001Fu, 0x00003Fu, 0x00007Fu,
    0x0000FFu, 0x0001FFu, 0x0003FFu, 0x0007FFu,
    0x000FFFu, 0x001FFFu, 0x003FFFu, 0x007FFFu,
    0x00FFFFu, 0x01FFFFu, 0x03FFFFu, 0x07FFFFu,
    0x0FFFFFu, 0x1FFFFFu, 0x3FFFFFu, 0x7FFFFFu
};

/* Unified token extra-bit counts and bases for 16-bit Huff4 alphabet (0..47):
 * 0..33 = hybrid coeff tokens, 34..47 = zero-run tokens (r = sym - 33 = 1..14). */
static const uint8_t RWT_TOK_EB[48] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 3, 3, 4, 4, 5, 5,
    6, 6, 7, 7, 8, 8, 9, 9,
    10, 10, 11, 11, 12, 12, 13, 13,
    14, 14,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
};

static const uint32_t RWT_TOK_BASE[48] = {
    0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
    8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u,
    128u, 192u, 256u, 384u, 512u, 768u, 1024u, 1536u,
    2048u, 3072u, 4096u, 6144u, 8192u, 12288u, 16384u, 24576u,
    32768u, 49152u,
    2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u,
    512u, 1024u, 2048u, 4096u, 8192u, 16384u
};

/* === Little-Endian, ZigZag & Bit-Scan Primitives === */

static inline void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t get_u64_le(const uint8_t *p) {
#if (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
     (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) || defined(_MSC_VER) || defined(_WIN32)
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
#else
    return (uint64_t)p[0] |
           ((uint64_t)p[1] << 8) |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
#endif
}

static inline uint16_t zigzag_encode(int16_t v) {
    uint32_t u = (uint32_t)(int32_t)v;
    return (uint16_t)((u << 1) ^ (0u - (u >> 31)));
}

static inline int16_t zigzag_decode(uint16_t z) {
    return (int16_t)((z >> 1) ^ (uint16_t)(-(int16_t)(z & 1u)));
}

static inline uint32_t zigzag_encode_i32(int32_t v) {
    uint32_t u = (uint32_t)v;
    return (u << 1) ^ (0u - (u >> 31));
}

static inline int32_t zigzag_decode_i32(uint32_t z) {
    return (int32_t)((z >> 1) ^ (0u - (z & 1u)));
}

static inline int floor_log2_u32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return 31 - __builtin_clz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse(&idx, (unsigned long)x);
    return (int)idx;
#else
    int n = 0;
    while (x > 1u) { x >>= 1; n++; }
    return n;
#endif
}

static inline int ctz32_nz(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, (unsigned long)x);
    return (int)idx;
#else
    int n = 0;
    while ((x & 1u) == 0) { x >>= 1; n++; }
    return n;
#endif
}

static inline int ctz64_nz(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int)idx;
#else
    int n = 0;
    while ((x & 1ULL) == 0) { x >>= 1; n++; }
    return n;
#endif
}

static inline uint32_t popcount8(uint8_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcount((unsigned int)x);
#else
    uint32_t c = 0;
    while (x) { x &= (uint8_t)(x - 1u); c++; }
    return c;
#endif
}

/* === Bitstream Reader / Writer Primitives === */

typedef struct {
    uint8_t *buf;
    size_t pos;
    uint64_t acc;
    int cnt;
} qr_bw_t;

static inline void qr_bw_init(qr_bw_t *bw, uint8_t *buf) {
    bw->buf = buf;
    bw->pos = 0;
    bw->acc = 0;
    bw->cnt = 0;
}

static inline void qr_bw_put(qr_bw_t *bw, uint32_t bits, int nbits) {
    bw->acc |= ((uint64_t)bits << bw->cnt);
    bw->cnt += nbits;
    if (bw->cnt >= 32) {
        put_u32_le(bw->buf + bw->pos, (uint32_t)bw->acc);
        bw->pos += 4;
        bw->acc >>= 32;
        bw->cnt -= 32;
    }
}

static inline void qr_bw_flush(qr_bw_t *bw) {
    while (bw->cnt >= 8) {
        bw->buf[bw->pos++] = (uint8_t)(bw->acc & 0xFFu);
        bw->acc >>= 8;
        bw->cnt -= 8;
    }
    if (bw->cnt > 0) {
        bw->buf[bw->pos++] = (uint8_t)(bw->acc & 0xFFu);
        bw->acc = 0;
        bw->cnt = 0;
    }
}

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    uint64_t acc;
    int cnt;
} qr_br_t;

static inline void qr_br_init(qr_br_t *br, const uint8_t *buf, size_t len) {
    br->p = buf;
    br->end = buf + len;
    br->acc = 0;
    br->cnt = 0;
}

static inline void qr_br_refill(qr_br_t *br) {
    if ((size_t)(br->end - br->p) >= 8u) {
        uint64_t word = get_u64_le(br->p);
        br->acc |= (word << br->cnt);
        size_t consumed = (size_t)((63 - br->cnt) >> 3);
        br->p += consumed;
        br->cnt += (int)(consumed << 3);
    } else {
        br->acc &= (br->cnt == 0) ? 0ULL : ((1ULL << br->cnt) - 1ULL);
        while (br->cnt <= 55 && br->p < br->end) {
            br->acc |= ((uint64_t)(*br->p++) << br->cnt);
            br->cnt += 8;
        }
    }
}

static inline bool qr_br_read(qr_br_t *br, int nbits, uint32_t *out) {
    if (br->cnt < nbits) {
        qr_br_refill(br);
        if (br->cnt < nbits) return false;
    }
    *out = (uint32_t)(br->acc & ((1ULL << nbits) - 1ULL));
    br->acc >>= nbits;
    br->cnt -= nbits;
    return true;
}

static inline bool qr_br_check_eof(const qr_br_t *br) {
    if (br->p != br->end || br->cnt > 7) return false;
    if (br->cnt > 0 && (br->acc & ((1ULL << br->cnt) - 1ULL)) != 0ULL) return false;
    return true;
}

/* === Block Quotient-Remainder (mode = 0x01) Codec (SPEC §3) === */

static inline void qr_encode_capped_unary(qr_bw_t *bw, uint16_t v, int k) {
    uint32_t q = (uint32_t)v >> k;
    if (q < RWT_QR_Q_MAX) {
        qr_bw_put(bw, 1u << q, (int)q + 1);
    } else {
        uint32_t esc = (1u << RWT_QR_Q_MAX) | ((uint32_t)v << 16);
        qr_bw_put(bw, esc, 32);
    }
}

static inline bool qr_decode_one(qr_br_t *br, int k, uint16_t rem, uint16_t *out_val) {
    if (br->cnt < 32) {
        qr_br_refill(br);
    }
    int tz = ctz64_nz(br->acc | (1ULL << RWT_QR_Q_MAX));
    if (tz < (int)RWT_QR_Q_MAX) {
        if (br->cnt < tz + 1) return false;
        br->acc >>= (tz + 1);
        br->cnt -= (tz + 1);
        *out_val = (uint16_t)(((uint32_t)tz << k) | (uint32_t)rem);
        return true;
    }
    if (br->cnt < 32 || ((br->acc >> RWT_QR_Q_MAX) & 1ULL) == 0) return false;
    *out_val = (uint16_t)((br->acc >> 16) & 0xFFFFu);
    br->acc >>= 32;
    br->cnt -= 32;
    return true;
}

static inline uint32_t qr_cost_vals(const uint16_t *vals, size_t cnt, int k) {
    uint32_t bits = (uint32_t)cnt * (uint32_t)k;
    for (size_t i = 0; i < cnt; i++) {
        uint32_t q = (uint32_t)vals[i] >> k;
        bits += (q < RWT_QR_Q_MAX) ? (q + 1u) : 32u;
    }
    return bits;
}

static inline int qr_pick_best_k(const uint16_t *vals, size_t cnt, uint32_t sum, uint32_t *out_bits) {
    uint32_t mean = sum / (uint32_t)cnt;
    int k0 = (mean > 0u) ? floor_log2_u32(mean) : 0;
    if (k0 > (int)RWT_QR_Q_MAX) k0 = (int)RWT_QR_Q_MAX;
    int k_lo = (k0 > 0) ? (k0 - 1) : 0;
    int k_hi = (k0 < (int)RWT_QR_Q_MAX) ? (k0 + 1) : (int)RWT_QR_Q_MAX;

    int best_k = k_lo;
    uint32_t best_bits = qr_cost_vals(vals, cnt, k_lo);
    for (int k = k_lo + 1; k <= k_hi; k++) {
        uint32_t c = qr_cost_vals(vals, cnt, k);
        if (c < best_bits) {
            best_bits = c;
            best_k = k;
        }
    }
    if (k_lo > 0) {
        uint32_t c0 = qr_cost_vals(vals, cnt, 0);
        if (c0 < best_bits) {
            best_bits = c0;
            best_k = 0;
        }
    }
    *out_bits = best_bits;
    return best_k;
}

typedef struct {
    uint8_t mode;
    uint8_t k;
    uint8_t gmask;
    uint8_t nz_cnt;
    uint8_t smask[8];
    uint32_t bits;
} qr_block_plan_t;

static RWT_TLS union {
    uint8_t tokens[RWT_ENTROPY_TLS_MAX_COUNT];
    qr_block_plan_t qr_plans[RWT_ENTROPY_TLS_MAX_COUNT / RWT_QR_BLOCK_SIZE];
} tls_tok_plan_u;
#define tls_tokens (tls_tok_plan_u.tokens)
#define tls_qr_plans (tls_tok_plan_u.qr_plans)

static inline void qr_plan_block(
    const int16_t *blk,
    size_t n,
    uint16_t zv[RWT_QR_BLOCK_SIZE],
    uint16_t nzv[RWT_QR_BLOCK_SIZE],
    qr_block_plan_t *plan)
{
    uint32_t sum_z = 0;
    uint32_t sum_nz = 0;
    size_t nz_cnt = 0;
    uint8_t gmask = 0;
    uint8_t smask[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (size_t i = 0; i < n; i++) {
        uint16_t z = zigzag_encode(blk[i]);
        zv[i] = z;
        sum_z += z;
        if (z != 0) {
            uint16_t nz = (uint16_t)(z - 1u);
            nzv[nz_cnt++] = nz;
            sum_nz += nz;
            size_t g = i >> 3;
            gmask |= (uint8_t)(1u << g);
            smask[g] |= (uint8_t)(1u << (i & 7u));
        }
    }

    plan->nz_cnt = (uint8_t)nz_cnt;
    plan->gmask = gmask;
    memcpy(plan->smask, smask, 8);

    if (nz_cnt == 0) {
        plan->mode = 0;
        plan->k = 0;
        plan->bits = 2u;
        return;
    }

    uint32_t dense_val_bits = 0;
    int dense_k = qr_pick_best_k(zv, n, sum_z, &dense_val_bits);
    uint32_t dense_bits = 6u + dense_val_bits;

    uint32_t sparse_val_bits = 0;
    int sparse_k = qr_pick_best_k(nzv, nz_cnt, sum_nz, &sparse_val_bits);
    uint32_t sparse_bits = 14u + popcount8(gmask) * 8u + sparse_val_bits;

    if (sparse_bits < dense_bits) {
        plan->mode = 1;
        plan->k = (uint8_t)sparse_k;
        plan->bits = sparse_bits;
    } else {
        plan->mode = 2;
        plan->k = (uint8_t)dense_k;
        plan->bits = dense_bits;
    }
}

static bool qr_should_use_block_qr(
    const int16_t *coeffs,
    size_t count,
    qr_block_plan_t *plans)
{
    uint64_t b_qr = RWT_QR_HEADER_SIZE * 8u;
    uint32_t counts[RWT_ALPHABET];
    memset(counts, 0, sizeof(counts));
    size_t total_tokens = 0;
    uint64_t extra_bits = 0;
    size_t cur_zrun = 0;

    uint16_t zv[RWT_QR_BLOCK_SIZE];
    uint16_t nzv[RWT_QR_BLOCK_SIZE];
    size_t bidx = 0;

    for (size_t off = 0; off < count; off += RWT_QR_BLOCK_SIZE, bidx++) {
        size_t n = count - off;
        if (n > RWT_QR_BLOCK_SIZE) n = RWT_QR_BLOCK_SIZE;

        qr_block_plan_t plan;
        qr_plan_block(coeffs + off, n, zv, nzv, &plan);
        if (plans) plans[bidx] = plan;
        b_qr += plan.bits;

        if (plan.nz_cnt == 0) {
            cur_zrun += n;
            while (cur_zrun >= RWT_ZRUN_MAX) {
                counts[RWT_HYB_ZRUN_MAX_SYM_I16]++;
                total_tokens++;
                extra_bits += 14u;
                cur_zrun -= RWT_ZRUN_MAX;
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                uint16_t z = zv[i];
                if (z == 0) {
                    cur_zrun++;
                    if (cur_zrun == RWT_ZRUN_MAX) {
                        counts[RWT_HYB_ZRUN_MAX_SYM_I16]++;
                        total_tokens++;
                        extra_bits += 14u;
                        cur_zrun = 0;
                    }
                } else {
                    if (cur_zrun > 0) {
                        if (cur_zrun == 1u) {
                            counts[0]++;
                            total_tokens++;
                        } else {
                            int r = floor_log2_u32((uint32_t)cur_zrun);
                            counts[(RWT_HYB_ZRUN_BASE_I16 - 1u) + (uint32_t)r]++;
                            total_tokens++;
                            extra_bits += (uint64_t)r;
                        }
                        cur_zrun = 0;
                    }
                    if (z < RWT_HYB_DIRECT_MAX) {
                        counts[z]++;
                        total_tokens++;
                    } else {
                        int bl = floor_log2_u32((uint32_t)z);
                        uint32_t msb = ((uint32_t)z >> (bl - 1)) & 1u;
                        counts[RWT_HYB_DIRECT_MAX + (uint32_t)(bl - 3) * 2u + msb]++;
                        total_tokens++;
                        extra_bits += (uint64_t)(bl - 1);
                    }
                }
            }
        }
    }

    if (cur_zrun > 0) {
        if (cur_zrun == 1u) {
            counts[0]++;
            total_tokens++;
        } else {
            int r = floor_log2_u32((uint32_t)cur_zrun);
            counts[(RWT_HYB_ZRUN_BASE_I16 - 1u) + (uint32_t)r]++;
            total_tokens++;
            extra_bits += (uint64_t)r;
        }
    }

    uint32_t num_nonzero = 0;
    double ent_bits = 0.0;
    double inv_tot = (total_tokens > 0) ? (1.0 / (double)total_tokens) : 0.0;
    for (int s = 0; s < RWT_ALPHABET; s++) {
        if (counts[s] > 0) {
            num_nonzero++;
            double c = (double)counts[s];
            ent_bits -= c * log2(c * inv_tot);
        }
    }

    double header_bits = (double)(RWT_HUFF4_BASE_HEADER_SIZE + RWT_LANES * 4u + num_nonzero * 2u) * 8.0;
    double b_huff_est = header_bits + (double)extra_bits + ent_bits;
    return (double)b_qr <= b_huff_est * 1.03;
}

static rwt_status_t encode_block_qr(
    const int16_t *coeffs,
    size_t count,
    const qr_block_plan_t *plans,
    uint8_t **out_buf,
    size_t *out_size)
{
    size_t num_blocks = (count + RWT_QR_BLOCK_SIZE - 1u) / RWT_QR_BLOCK_SIZE;
    size_t hdr_r_cap = num_blocks * 132u + 16u;
    size_t q_lane_cap = num_blocks * RWT_QR_BLOCK_SIZE + 16u;
    size_t q_total_cap = q_lane_cap * RWT_LANES;

    bool use_tls_hdr = (hdr_r_cap <= sizeof(tls_extra_buf));
    bool use_tls_q = (q_total_cap <= sizeof(tls_lane_buf));

    uint8_t *hdr_r_buf = use_tls_hdr ? tls_extra_buf : (uint8_t *)malloc(hdr_r_cap);
    uint8_t *q_buf = use_tls_q ? tls_lane_buf : (uint8_t *)malloc(q_total_cap);
    if (!hdr_r_buf || !q_buf) {
        if (!use_tls_hdr) free(hdr_r_buf);
        if (!use_tls_q) free(q_buf);
        return RWT_ERR_OOM;
    }

    qr_bw_t hdr_bw;
    qr_bw_init(&hdr_bw, hdr_r_buf);

    qr_bw_t q_bw[RWT_LANES];
    for (int l = 0; l < RWT_LANES; l++) {
        qr_bw_init(&q_bw[l], q_buf + (size_t)l * q_lane_cap);
    }

    uint16_t zv[RWT_QR_BLOCK_SIZE];
    uint16_t nzv[RWT_QR_BLOCK_SIZE];
    size_t bidx = 0;

    for (size_t off = 0; off < count; off += RWT_QR_BLOCK_SIZE, bidx++) {
        size_t n = count - off;
        if (n > RWT_QR_BLOCK_SIZE) n = RWT_QR_BLOCK_SIZE;

        qr_block_plan_t plan;
        if (plans) {
            plan = plans[bidx];
        } else {
            qr_plan_block(coeffs + off, n, zv, nzv, &plan);
        }

        if (plan.mode == 0) {
            qr_bw_put(&hdr_bw, 0u, 2);
        } else if (plan.mode == 1) {
            int k = (int)plan.k;
            qr_bw_put(&hdr_bw, 1u, 2);
            qr_bw_put(&hdr_bw, (uint32_t)k, 4);
            qr_bw_put(&hdr_bw, (uint32_t)plan.gmask, 8);
            if (plans) {
                size_t nz_idx = 0;
                uint32_t gm = plan.gmask;
                while (gm) {
                    int g = ctz32_nz(gm);
                    gm &= gm - 1u;
                    uint8_t sm = plan.smask[g];
                    qr_bw_put(&hdr_bw, (uint32_t)sm, 8);
                    uint32_t sm_bits = sm;
                    while (sm_bits) {
                        int b = ctz32_nz(sm_bits);
                        sm_bits &= sm_bits - 1u;
                        uint16_t z = zigzag_encode(coeffs[off + (size_t)(g * 8 + b)]);
                        nzv[nz_idx++] = (uint16_t)(z - 1u);
                    }
                }
            } else {
                uint32_t gm = plan.gmask;
                while (gm) {
                    int g = ctz32_nz(gm);
                    gm &= gm - 1u;
                    qr_bw_put(&hdr_bw, (uint32_t)plan.smask[g], 8);
                }
            }
            if (k > 0) {
                uint32_t rmask = RWT_BIT_MASK[k];
                for (size_t idx = 0; idx < plan.nz_cnt; idx++) {
                    qr_bw_put(&hdr_bw, (uint32_t)nzv[idx] & rmask, k);
                }
            }
            for (size_t idx = 0; idx < plan.nz_cnt; idx++) {
                qr_encode_capped_unary(&q_bw[idx & 3u], nzv[idx], k);
            }
        } else {
            int k = (int)plan.k;
            if (plans) {
                for (size_t i = 0; i < n; i++) {
                    zv[i] = zigzag_encode(coeffs[off + i]);
                }
            }
            qr_bw_put(&hdr_bw, 2u, 2);
            qr_bw_put(&hdr_bw, (uint32_t)k, 4);
            if (k > 0) {
                uint32_t rmask = RWT_BIT_MASK[k];
                for (size_t i = 0; i < n; i++) {
                    qr_bw_put(&hdr_bw, (uint32_t)zv[i] & rmask, k);
                }
            }
            for (size_t i = 0; i < n; i++) {
                qr_encode_capped_unary(&q_bw[i & 3u], zv[i], k);
            }
        }
    }

    qr_bw_flush(&hdr_bw);
    size_t hdr_r_bytes = hdr_bw.pos;
    size_t total_q_bytes = 0;
    if (count > (size_t)UINT32_MAX || hdr_r_bytes > (size_t)UINT32_MAX) {
        if (!use_tls_hdr) free(hdr_r_buf);
        if (!use_tls_q) free(q_buf);
        return RWT_ERR_UNSUPPORTED;
    }
    for (int l = 0; l < RWT_LANES; l++) {
        qr_bw_flush(&q_bw[l]);
        if (q_bw[l].pos > (size_t)UINT32_MAX) {
            if (!use_tls_hdr) free(hdr_r_buf);
            if (!use_tls_q) free(q_buf);
            return RWT_ERR_UNSUPPORTED;
        }
        total_q_bytes += q_bw[l].pos;
    }

    size_t total_sz = RWT_QR_HEADER_SIZE + hdr_r_bytes + total_q_bytes;
    uint8_t *out = (uint8_t *)malloc(total_sz);
    if (!out) {
        if (!use_tls_hdr) free(hdr_r_buf);
        if (!use_tls_q) free(q_buf);
        return RWT_ERR_OOM;
    }

    out[0] = RWT_STREAM_MODE_BLOCK_QR;
    put_u32_le(out + 1, (uint32_t)count);
    put_u32_le(out + 5, (uint32_t)hdr_r_bytes);
    for (int l = 0; l < RWT_LANES; l++) {
        put_u32_le(out + 9 + (size_t)l * 4u, (uint32_t)q_bw[l].pos);
    }

    size_t wp = RWT_QR_HEADER_SIZE;
    if (hdr_r_bytes > 0) {
        memcpy(out + wp, hdr_r_buf, hdr_r_bytes);
        wp += hdr_r_bytes;
    }
    for (int l = 0; l < RWT_LANES; l++) {
        if (q_bw[l].pos > 0) {
            memcpy(out + wp, q_bw[l].buf, q_bw[l].pos);
            wp += q_bw[l].pos;
        }
    }

    if (!use_tls_hdr) free(hdr_r_buf);
    if (!use_tls_q) free(q_buf);

    *out_buf = out;
    *out_size = total_sz;
    return RWT_OK;
}

static RWT_NOINLINE rwt_status_t decode_block_qr(
    const uint8_t *in_buf,
    size_t in_size,
    int16_t *out_coeffs,
    size_t count)
{
    if (in_size < RWT_QR_HEADER_SIZE) return RWT_ERR_CORRUPT;

    uint32_t orig_count = get_u32_le(in_buf + 1);
    if ((size_t)orig_count != count) return RWT_ERR_CORRUPT;

    uint32_t hdr_r_bytes = get_u32_le(in_buf + 5);
    uint32_t q_lane_bytes[RWT_LANES];
    uint64_t total_payload = (uint64_t)hdr_r_bytes;
    for (int l = 0; l < RWT_LANES; l++) {
        q_lane_bytes[l] = get_u32_le(in_buf + 9 + (size_t)l * 4u);
        total_payload += q_lane_bytes[l];
    }
    if ((uint64_t)RWT_QR_HEADER_SIZE + total_payload != (uint64_t)in_size) {
        return RWT_ERR_CORRUPT;
    }

    qr_br_t hdr_br;
    qr_br_init(&hdr_br, in_buf + RWT_QR_HEADER_SIZE, hdr_r_bytes);

    qr_br_t q_br[RWT_LANES];
    const uint8_t *cur = in_buf + RWT_QR_HEADER_SIZE + hdr_r_bytes;
    for (int l = 0; l < RWT_LANES; l++) {
        qr_br_init(&q_br[l], cur, q_lane_bytes[l]);
        cur += q_lane_bytes[l];
    }

    uint16_t rems[RWT_QR_BLOCK_SIZE];
    uint8_t pos[RWT_QR_BLOCK_SIZE];

    for (size_t off = 0; off < count; off += RWT_QR_BLOCK_SIZE) {
        size_t n = count - off;
        if (n > RWT_QR_BLOCK_SIZE) n = RWT_QR_BLOCK_SIZE;

        uint32_t bmode = 0;
        if (!qr_br_read(&hdr_br, 2, &bmode)) return RWT_ERR_CORRUPT;

        if (bmode == 0u) {
            memset(out_coeffs + off, 0, n * sizeof(int16_t));
        } else if (bmode == 1u) {
            uint32_t ku = 0, gmask = 0;
            if (!qr_br_read(&hdr_br, 4, &ku)) return RWT_ERR_CORRUPT;
            if (!qr_br_read(&hdr_br, 8, &gmask)) return RWT_ERR_CORRUPT;
            int k = (int)ku;

            memset(out_coeffs + off, 0, n * sizeof(int16_t));

            size_t nz_cnt = 0;
            uint32_t gm = gmask;
            while (gm) {
                int g = ctz32_nz(gm);
                gm &= gm - 1u;
                uint32_t sm = 0;
                if (!qr_br_read(&hdr_br, 8, &sm)) return RWT_ERR_CORRUPT;
                while (sm) {
                    int b = ctz32_nz(sm);
                    sm &= sm - 1u;
                    size_t p = (size_t)(g * 8 + b);
                    if (p >= n) return RWT_ERR_CORRUPT;
                    pos[nz_cnt++] = (uint8_t)p;
                }
            }

            if (k > 0) {
                uint32_t rmask = RWT_BIT_MASK[k];
                size_t idx = 0;
                if (k <= 14) {
                    int tot = k * 4;
                    for (; idx + 4 <= nz_cnt; idx += 4) {
                        if (hdr_br.cnt < tot) qr_br_refill(&hdr_br);
                        if (RWT_LIKELY(hdr_br.cnt >= tot)) {
                            uint64_t bits = hdr_br.acc;
                            rems[idx + 0] = (uint16_t)(bits & rmask);
                            rems[idx + 1] = (uint16_t)((bits >> k) & rmask);
                            rems[idx + 2] = (uint16_t)((bits >> (2 * k)) & rmask);
                            rems[idx + 3] = (uint16_t)((bits >> (3 * k)) & rmask);
                            hdr_br.acc = bits >> tot;
                            hdr_br.cnt -= tot;
                        } else {
                            break;
                        }
                    }
                }
                for (; idx < nz_cnt; idx++) {
                    uint32_t rv = 0;
                    if (!qr_br_read(&hdr_br, k, &rv)) return RWT_ERR_CORRUPT;
                    rems[idx] = (uint16_t)rv;
                }
            } else {
                memset(rems, 0, nz_cnt * sizeof(uint16_t));
            }

            size_t idx = 0;
            {
                size_t min_b = (size_t)(q_br[0].end - q_br[0].p);
                size_t b1 = (size_t)(q_br[1].end - q_br[1].p); if (b1 < min_b) min_b = b1;
                size_t b2 = (size_t)(q_br[2].end - q_br[2].p); if (b2 < min_b) min_b = b2;
                size_t b3 = (size_t)(q_br[3].end - q_br[3].p); if (b3 < min_b) min_b = b3;
                if (RWT_LIKELY(min_b >= RWT_QR_LANE_FAST_GUARD)) {
                    const uint8_t *p0 = q_br[0].p, *p1 = q_br[1].p, *p2 = q_br[2].p, *p3 = q_br[3].p;
                    uint64_t acc0 = q_br[0].acc, acc1 = q_br[1].acc, acc2 = q_br[2].acc, acc3 = q_br[3].acc;
                    int cnt0 = q_br[0].cnt, cnt1 = q_br[1].cnt, cnt2 = q_br[2].cnt, cnt3 = q_br[3].cnt;
                    for (; idx + 4 <= nz_cnt; idx += 4) {
                        if (RWT_UNLIKELY(((cnt0 - 16) | (cnt1 - 16) | (cnt2 - 16) | (cnt3 - 16)) < 0)) {
                            acc0 |= get_u64_le(p0) << cnt0; size_t adv0 = (size_t)((63 - cnt0) >> 3); p0 += adv0; cnt0 += (int)(adv0 << 3);
                            acc1 |= get_u64_le(p1) << cnt1; size_t adv1 = (size_t)((63 - cnt1) >> 3); p1 += adv1; cnt1 += (int)(adv1 << 3);
                            acc2 |= get_u64_le(p2) << cnt2; size_t adv2 = (size_t)((63 - cnt2) >> 3); p2 += adv2; cnt2 += (int)(adv2 << 3);
                            acc3 |= get_u64_le(p3) << cnt3; size_t adv3 = (size_t)((63 - cnt3) >> 3); p3 += adv3; cnt3 += (int)(adv3 << 3);
                        }

                        int tz0 = ctz64_nz(acc0 | (1ULL << RWT_QR_Q_MAX));
                        int tz1 = ctz64_nz(acc1 | (1ULL << RWT_QR_Q_MAX));
                        int tz2 = ctz64_nz(acc2 | (1ULL << RWT_QR_Q_MAX));
                        int tz3 = ctz64_nz(acc3 | (1ULL << RWT_QR_Q_MAX));

                        if (RWT_LIKELY(((tz0 - (int)RWT_QR_Q_MAX) & (tz1 - (int)RWT_QR_Q_MAX) &
                                        (tz2 - (int)RWT_QR_Q_MAX) & (tz3 - (int)RWT_QR_Q_MAX)) < 0)) {
                            acc0 >>= (tz0 + 1); cnt0 -= (tz0 + 1);
                            acc1 >>= (tz1 + 1); cnt1 -= (tz1 + 1);
                            acc2 >>= (tz2 + 1); cnt2 -= (tz2 + 1);
                            acc3 >>= (tz3 + 1); cnt3 -= (tz3 + 1);

                            uint16_t nz0 = (uint16_t)(((uint32_t)tz0 << k) | rems[idx + 0]);
                            uint16_t nz1 = (uint16_t)(((uint32_t)tz1 << k) | rems[idx + 1]);
                            uint16_t nz2 = (uint16_t)(((uint32_t)tz2 << k) | rems[idx + 2]);
                            uint16_t nz3 = (uint16_t)(((uint32_t)tz3 << k) | rems[idx + 3]);

                            out_coeffs[off + pos[idx + 0]] = zigzag_decode((uint16_t)(nz0 + 1u));
                            out_coeffs[off + pos[idx + 1]] = zigzag_decode((uint16_t)(nz1 + 1u));
                            out_coeffs[off + pos[idx + 2]] = zigzag_decode((uint16_t)(nz2 + 1u));
                            out_coeffs[off + pos[idx + 3]] = zigzag_decode((uint16_t)(nz3 + 1u));
                        } else {
                            break;
                        }
                    }
                    q_br[0].p = p0; q_br[0].acc = acc0; q_br[0].cnt = cnt0;
                    q_br[1].p = p1; q_br[1].acc = acc1; q_br[1].cnt = cnt1;
                    q_br[2].p = p2; q_br[2].acc = acc2; q_br[2].cnt = cnt2;
                    q_br[3].p = p3; q_br[3].acc = acc3; q_br[3].cnt = cnt3;
                }
            }
            for (; idx < nz_cnt; idx++) {
                uint16_t nz = 0;
                if (!qr_decode_one(&q_br[idx & 3u], k, rems[idx], &nz)) {
                    return RWT_ERR_CORRUPT;
                }
                out_coeffs[off + pos[idx]] = zigzag_decode((uint16_t)(nz + 1u));
            }
        } else if (bmode == 2u) {
            uint32_t ku = 0;
            if (!qr_br_read(&hdr_br, 4, &ku)) return RWT_ERR_CORRUPT;
            int k = (int)ku;

            if (k > 0) {
                uint32_t rmask = RWT_BIT_MASK[k];
                size_t ri = 0;
                if (k <= 14 && (size_t)(hdr_br.end - hdr_br.p) >= RWT_QR_REM_FAST_GUARD) {
                    const uint8_t *hp = hdr_br.p;
                    uint64_t hacc = hdr_br.acc;
                    int hcnt = hdr_br.cnt;
                    int tot = k * 4;
                    for (; ri + 4 <= n; ri += 4) {
                        if (RWT_UNLIKELY(hcnt < tot)) {
                            hacc |= get_u64_le(hp) << hcnt;
                            size_t hadv = (size_t)((63 - hcnt) >> 3);
                            hp += hadv;
                            hcnt += (int)(hadv << 3);
                        }
                        uint64_t rbits = hacc;
                        rems[ri + 0] = (uint16_t)(rbits & rmask); rbits >>= k;
                        rems[ri + 1] = (uint16_t)(rbits & rmask); rbits >>= k;
                        rems[ri + 2] = (uint16_t)(rbits & rmask); rbits >>= k;
                        rems[ri + 3] = (uint16_t)(rbits & rmask);
                        hacc >>= tot;
                        hcnt -= tot;
                    }
                    hdr_br.p = hp; hdr_br.acc = hacc; hdr_br.cnt = hcnt;
                }
                for (; ri < n; ri++) {
                    uint32_t rv = 0;
                    if (!qr_br_read(&hdr_br, k, &rv)) return RWT_ERR_CORRUPT;
                    rems[ri] = (uint16_t)rv;
                }
            } else {
                memset(rems, 0, n * sizeof(uint16_t));
            }

            size_t i = 0;
            {
                size_t min_b = (size_t)(q_br[0].end - q_br[0].p);
                size_t b1 = (size_t)(q_br[1].end - q_br[1].p); if (b1 < min_b) min_b = b1;
                size_t b2 = (size_t)(q_br[2].end - q_br[2].p); if (b2 < min_b) min_b = b2;
                size_t b3 = (size_t)(q_br[3].end - q_br[3].p); if (b3 < min_b) min_b = b3;

                if (RWT_LIKELY(min_b >= RWT_QR_LANE_FAST_GUARD)) {
                    const uint8_t *p0 = q_br[0].p, *p1 = q_br[1].p, *p2 = q_br[2].p, *p3 = q_br[3].p;
                    uint64_t acc0 = q_br[0].acc, acc1 = q_br[1].acc, acc2 = q_br[2].acc, acc3 = q_br[3].acc;
                    int cnt0 = q_br[0].cnt, cnt1 = q_br[1].cnt, cnt2 = q_br[2].cnt, cnt3 = q_br[3].cnt;

                    for (; i + 4 <= n; i += 4) {
                        if (RWT_UNLIKELY(((cnt0 - 16) | (cnt1 - 16) | (cnt2 - 16) | (cnt3 - 16)) < 0)) {
                            acc0 |= get_u64_le(p0) << cnt0; size_t adv0 = (size_t)((63 - cnt0) >> 3); p0 += adv0; cnt0 += (int)(adv0 << 3);
                            acc1 |= get_u64_le(p1) << cnt1; size_t adv1 = (size_t)((63 - cnt1) >> 3); p1 += adv1; cnt1 += (int)(adv1 << 3);
                            acc2 |= get_u64_le(p2) << cnt2; size_t adv2 = (size_t)((63 - cnt2) >> 3); p2 += adv2; cnt2 += (int)(adv2 << 3);
                            acc3 |= get_u64_le(p3) << cnt3; size_t adv3 = (size_t)((63 - cnt3) >> 3); p3 += adv3; cnt3 += (int)(adv3 << 3);
                        }

                        int tz0 = ctz64_nz(acc0 | (1ULL << RWT_QR_Q_MAX));
                        int tz1 = ctz64_nz(acc1 | (1ULL << RWT_QR_Q_MAX));
                        int tz2 = ctz64_nz(acc2 | (1ULL << RWT_QR_Q_MAX));
                        int tz3 = ctz64_nz(acc3 | (1ULL << RWT_QR_Q_MAX));

                        if (RWT_LIKELY(((tz0 - (int)RWT_QR_Q_MAX) & (tz1 - (int)RWT_QR_Q_MAX) &
                                        (tz2 - (int)RWT_QR_Q_MAX) & (tz3 - (int)RWT_QR_Q_MAX)) < 0)) {
                            acc0 >>= (tz0 + 1); cnt0 -= (tz0 + 1);
                            acc1 >>= (tz1 + 1); cnt1 -= (tz1 + 1);
                            acc2 >>= (tz2 + 1); cnt2 -= (tz2 + 1);
                            acc3 >>= (tz3 + 1); cnt3 -= (tz3 + 1);

                            uint16_t z0 = (uint16_t)(((uint32_t)tz0 << k) | rems[i + 0]);
                            uint16_t z1 = (uint16_t)(((uint32_t)tz1 << k) | rems[i + 1]);
                            uint16_t z2 = (uint16_t)(((uint32_t)tz2 << k) | rems[i + 2]);
                            uint16_t z3 = (uint16_t)(((uint32_t)tz3 << k) | rems[i + 3]);

                            out_coeffs[off + i + 0] = zigzag_decode(z0);
                            out_coeffs[off + i + 1] = zigzag_decode(z1);
                            out_coeffs[off + i + 2] = zigzag_decode(z2);
                            out_coeffs[off + i + 3] = zigzag_decode(z3);
                        } else {
                            break;
                        }
                    }
                    q_br[0].p = p0; q_br[0].acc = acc0; q_br[0].cnt = cnt0;
                    q_br[1].p = p1; q_br[1].acc = acc1; q_br[1].cnt = cnt1;
                    q_br[2].p = p2; q_br[2].acc = acc2; q_br[2].cnt = cnt2;
                    q_br[3].p = p3; q_br[3].acc = acc3; q_br[3].cnt = cnt3;
                }
            }
            for (; i < n; i++) {
                uint16_t z = 0;
                if (!qr_decode_one(&q_br[i & 3u], k, rems[i], &z)) {
                    return RWT_ERR_CORRUPT;
                }
                out_coeffs[off + i] = zigzag_decode(z);
            }
        } else {
            return RWT_ERR_CORRUPT;
        }
    }

    if (!qr_br_check_eof(&hdr_br)) return RWT_ERR_CORRUPT;
    for (int l = 0; l < RWT_LANES; l++) {
        if (!qr_br_check_eof(&q_br[l])) return RWT_ERR_CORRUPT;
    }

    return RWT_OK;
}

/* === 4-Stream Canonical Huffman (mode = 0x00) Core (SPEC §3) === */

static inline uint32_t bitrev_n(uint32_t v, uint32_t nbits) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < nbits; i++) {
        r = (r << 1) | (v & 1u);
        v >>= 1;
    }
    return r;
}

static uint8_t huff_build_lengths(
    const uint32_t *counts,
    int alphabet,
    uint8_t *lens,
    uint8_t *out_single_sym)
{
    uint8_t syms[RWT_ALPHABET_HBD];
    uint64_t weight[2 * RWT_ALPHABET_HBD];
    int parent[2 * RWT_ALPHABET_HBD];
    uint32_t depth[2 * RWT_ALPHABET_HBD];

    memset(lens, 0, (size_t)alphabet);
    uint8_t num_nz = 0;
    for (int s = 0; s < alphabet; s++) {
        if (counts[s] > 0) {
            syms[num_nz] = (uint8_t)s;
            weight[num_nz] = (uint64_t)counts[s];
            parent[num_nz] = -1;
            num_nz++;
        }
    }
    if (num_nz == 0) {
        *out_single_sym = 0;
        return 0;
    }
    if (num_nz == 1) {
        *out_single_sym = syms[0];
        return 1;
    }
    *out_single_sym = syms[0];

    int total_nodes = (int)num_nz;
    for (int step = 0; step < (int)num_nz - 1; step++) {
        int m1 = -1;
        int m2 = -1;
        uint64_t w1 = UINT64_MAX;
        uint64_t w2 = UINT64_MAX;
        for (int idx = 0; idx < total_nodes; idx++) {
            uint64_t w = weight[idx];
            if (w < w1) {
                w2 = w1;
                m2 = m1;
                w1 = w;
                m1 = idx;
            } else if (w < w2) {
                w2 = w;
                m2 = idx;
            }
        }
        if (m1 < 0 || m2 < 0) break;
        int nid = total_nodes++;
        weight[nid] = w1 + w2;
        parent[m1] = nid;
        parent[m2] = nid;
        parent[nid] = -1;
        weight[m1] = UINT64_MAX;
        weight[m2] = UINT64_MAX;
    }

    int root = total_nodes - 1;
    depth[root] = 0;
    for (int idx = root - 1; idx >= 0; idx--) {
        depth[idx] = depth[parent[idx]] + 1u;
    }

    uint32_t kraft = 0;
    for (int idx = 0; idx < (int)num_nz; idx++) {
        uint32_t d = depth[idx];
        if (d > RWT_HUFF_MAX_BITS) d = RWT_HUFF_MAX_BITS;
        lens[syms[idx]] = (uint8_t)d;
        kraft += (1u << (RWT_HUFF_MAX_BITS - d));
    }

    while (kraft > RWT_HUFF_LUT_SIZE) {
        int best = -1;
        uint8_t best_len = 0;
        uint32_t best_cnt = UINT32_MAX;
        for (int idx = 0; idx < (int)num_nz; idx++) {
            uint8_t sym = syms[idx];
            uint8_t lv = lens[sym];
            if (lv < RWT_HUFF_MAX_BITS) {
                if (lv > best_len || (lv == best_len && counts[sym] < best_cnt)) {
                    best_len = lv;
                    best_cnt = counts[sym];
                    best = (int)sym;
                }
            }
        }
        if (best < 0) break;
        lens[best]++;
        kraft -= (1u << (RWT_HUFF_MAX_BITS - lens[best]));
    }

    while (kraft < RWT_HUFF_LUT_SIZE) {
        uint32_t rem = RWT_HUFF_LUT_SIZE - kraft;
        int best = -1;
        uint8_t best_len = 255u;
        uint32_t best_cnt = 0;
        for (int idx = 0; idx < (int)num_nz; idx++) {
            uint8_t sym = syms[idx];
            uint8_t lv = lens[sym];
            if (lv > 1u) {
                uint32_t delta = 1u << (RWT_HUFF_MAX_BITS - lv);
                if (delta <= rem) {
                    if (lv < best_len || (lv == best_len && counts[sym] > best_cnt)) {
                        best_len = lv;
                        best_cnt = counts[sym];
                        best = (int)sym;
                    }
                }
            }
        }
        if (best < 0) break;
        uint32_t delta = 1u << (RWT_HUFF_MAX_BITS - lens[best]);
        lens[best]--;
        kraft += delta;
    }

    return num_nz;
}

static void huff_build_rev_codes(const uint8_t *lens, int alphabet, uint16_t *rev_codes) {
    uint32_t bl_count[RWT_HUFF_MAX_BITS + 1];
    memset(bl_count, 0, sizeof(bl_count));
    for (int s = 0; s < alphabet; s++) {
        if (lens[s] > 0) {
            bl_count[lens[s]]++;
        }
    }

    uint32_t next_code[RWT_HUFF_MAX_BITS + 1];
    uint32_t code = 0;
    next_code[0] = 0;
    for (uint32_t bits = 1; bits <= RWT_HUFF_MAX_BITS; bits++) {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }

    for (int s = 0; s < alphabet; s++) {
        uint8_t lv = lens[s];
        if (lv > 0) {
            uint32_t c = next_code[lv]++;
            rev_codes[s] = (uint16_t)bitrev_n(c, lv);
        } else {
            rev_codes[s] = 0;
        }
    }
}

static void huff_build_decode_lut(const uint8_t *lens, int alphabet, uint16_t lut[RWT_HUFF_LUT_SIZE]) {
    uint16_t rev_codes[RWT_ALPHABET_HBD];
    huff_build_rev_codes(lens, alphabet, rev_codes);

    for (int s = 0; s < alphabet; s++) {
        uint8_t lv = lens[s];
        if (lv > 0) {
            uint16_t entry = (uint16_t)(((uint16_t)s << 8) | (uint16_t)lv);
            uint32_t step = 1u << lv;
            for (uint32_t idx = (uint32_t)rev_codes[s]; idx < RWT_HUFF_LUT_SIZE; idx += step) {
                lut[idx] = entry;
            }
        }
    }
}

static inline bool huff_decode_one(
    const uint16_t lut[RWT_HUFF_LUT_SIZE],
    const uint8_t **pp,
    const uint8_t *end,
    uint64_t *pacc,
    int *pcnt,
    uint8_t *out_sym)
{
    const uint8_t *p = *pp;
    uint64_t acc = *pacc;
    int cnt = *pcnt;
    if (cnt < (int)RWT_HUFF_MAX_BITS) {
        acc &= (cnt == 0) ? 0ULL : ((1ULL << cnt) - 1ULL);
        while (cnt <= 55 && p < end) {
            acc |= ((uint64_t)(*p++) << cnt);
            cnt += 8;
        }
    }
    uint16_t e = lut[acc & RWT_HUFF_LUT_MASK];
    int lv = (int)(e & RWT_HUFF_LUT_LEN_MASK);
    if (cnt < lv) return false;
    *out_sym = (uint8_t)(e >> 8);
    *pp = p;
    *pacc = acc >> lv;
    *pcnt = cnt - lv;
    return true;
}

static rwt_status_t encode_tokens_huff4(
    const uint8_t *tokens,
    size_t num_tokens,
    const uint8_t *extra_buf,
    size_t extra_byte_pos,
    const uint32_t *counts,
    int alphabet,
    uint8_t **out_buf,
    size_t *out_size)
{
    uint8_t lens[RWT_ALPHABET_HBD];
    uint8_t single_sym = 0;
    uint8_t num_nonzero = huff_build_lengths(counts, alphabet, lens, &single_sym);

    size_t lane_bytes[RWT_LANES] = {0, 0, 0, 0};
    uint8_t *lane_buf[RWT_LANES] = {NULL, NULL, NULL, NULL};
    uint8_t *huff_buf = NULL;
    bool use_tls_huff = false;
    size_t total_lane_bytes = 0;

    if (num_nonzero >= 2) {
        uint16_t rev_codes[RWT_ALPHABET_HBD];
        huff_build_rev_codes(lens, alphabet, rev_codes);

        size_t lane_cap = ((num_tokens + 3u) >> 2) * 2u + 16u;
        size_t huff_cap = lane_cap * RWT_LANES;
        use_tls_huff = (huff_cap <= sizeof(tls_lane_buf));
        huff_buf = use_tls_huff ? tls_lane_buf : (uint8_t *)malloc(huff_cap);
        if (!huff_buf) {
            return RWT_ERR_OOM;
        }

        qr_bw_t bw[RWT_LANES];
        for (int l = 0; l < RWT_LANES; l++) {
            lane_buf[l] = huff_buf + (size_t)l * lane_cap;
            qr_bw_init(&bw[l], lane_buf[l]);
        }

        size_t idx = 0;
        for (; idx + 4 <= num_tokens; idx += 4) {
            uint8_t s0 = tokens[idx + 0];
            uint8_t s1 = tokens[idx + 1];
            uint8_t s2 = tokens[idx + 2];
            uint8_t s3 = tokens[idx + 3];
            qr_bw_put(&bw[0], rev_codes[s0], (int)lens[s0]);
            qr_bw_put(&bw[1], rev_codes[s1], (int)lens[s1]);
            qr_bw_put(&bw[2], rev_codes[s2], (int)lens[s2]);
            qr_bw_put(&bw[3], rev_codes[s3], (int)lens[s3]);
        }
        for (; idx < num_tokens; idx++) {
            uint8_t s = tokens[idx];
            qr_bw_put(&bw[idx & 3u], rev_codes[s], (int)lens[s]);
        }

        for (int l = 0; l < RWT_LANES; l++) {
            qr_bw_flush(&bw[l]);
            lane_bytes[l] = bw[l].pos;
            total_lane_bytes += lane_bytes[l];
        }
    }

    if (num_tokens > (size_t)UINT32_MAX || extra_byte_pos > (size_t)UINT32_MAX) {
        if (huff_buf && !use_tls_huff) free(huff_buf);
        return RWT_ERR_UNSUPPORTED;
    }
    for (int l = 0; l < RWT_LANES; l++) {
        if (lane_bytes[l] > (size_t)UINT32_MAX) {
            if (huff_buf && !use_tls_huff) free(huff_buf);
            return RWT_ERR_UNSUPPORTED;
        }
    }

    size_t header_sz = RWT_HUFF4_BASE_HEADER_SIZE + (size_t)num_nonzero * 2u + RWT_LANES * 4u;
    size_t total_sz = header_sz + total_lane_bytes + extra_byte_pos;
    uint8_t *out = (uint8_t *)malloc(total_sz);
    if (!out) {
        if (huff_buf && !use_tls_huff) free(huff_buf);
        return RWT_ERR_OOM;
    }

    out[0] = RWT_STREAM_MODE_HUFF4;
    put_u32_le(out + 1, (uint32_t)num_tokens);
    put_u32_le(out + 5, (uint32_t)extra_byte_pos);
    out[9] = num_nonzero;

    size_t wp = RWT_HUFF4_BASE_HEADER_SIZE;
    if (num_nonzero == 1) {
        out[wp++] = single_sym;
        out[wp++] = 0;
    } else {
        for (int s = 0; s < alphabet; s++) {
            if (lens[s] > 0) {
                out[wp++] = (uint8_t)s;
                out[wp++] = lens[s];
            }
        }
    }
    for (int l = 0; l < RWT_LANES; l++) {
        put_u32_le(out + wp, (uint32_t)lane_bytes[l]);
        wp += 4;
    }
    for (int l = 0; l < RWT_LANES; l++) {
        if (lane_bytes[l] > 0) {
            memcpy(out + wp, lane_buf[l], lane_bytes[l]);
            wp += lane_bytes[l];
        }
    }
    if (extra_byte_pos > 0) {
        memcpy(out + wp, extra_buf, extra_byte_pos);
    }

    if (huff_buf && !use_tls_huff) free(huff_buf);

    *out_buf = out;
    *out_size = total_sz;
    return RWT_OK;
}

/* === Public 16-bit Coefficient Entropy API (SPEC §3) === */

rwt_status_t rwt_entropy_encode_coeffs(
    const int16_t *coeffs,
    size_t count,
    uint8_t **out_buf,
    size_t *out_size)
{
    if (!out_buf || !out_size) return RWT_ERR_INVALID_ARG;
    if (count > 0 && !coeffs) return RWT_ERR_INVALID_ARG;
    if (count > (size_t)RWT_ENTROPY_MAX_COUNT) return RWT_ERR_UNSUPPORTED;

    if (count == 0) {
        uint8_t *empty = (uint8_t *)calloc(1, RWT_HUFF4_BASE_HEADER_SIZE);
        if (!empty) return RWT_ERR_OOM;
        empty[0] = RWT_STREAM_MODE_HUFF4;
        *out_buf = empty;
        *out_size = RWT_HUFF4_BASE_HEADER_SIZE;
        return RWT_OK;
    }

    if (count >= RWT_QR_MIN_COUNT) {
        qr_block_plan_t *plans = (count <= RWT_ENTROPY_TLS_MAX_COUNT) ? tls_qr_plans : NULL;
        if (qr_should_use_block_qr(coeffs, count, plans)) {
            return encode_block_qr(coeffs, count, plans, out_buf, out_size);
        }
    }

    bool use_tls = (count <= RWT_ENTROPY_TLS_MAX_COUNT);
    uint8_t *tokens = use_tls ? tls_tokens : (uint8_t *)malloc(count);
    uint8_t *extra_buf = use_tls ? tls_extra_buf : (uint8_t *)malloc(count * 2 + 16);
    if (!tokens || !extra_buf) {
        if (!use_tls) {
            free(tokens);
            free(extra_buf);
        }
        return RWT_ERR_OOM;
    }

    uint32_t counts[RWT_ALPHABET];
    memset(counts, 0, sizeof(counts));

    size_t num_tokens = 0;
    size_t extra_byte_pos = 0;
    uint64_t bit_acc = 0;
    int bit_cnt = 0;

    size_t i = 0;
    while (i < count) {
        if (coeffs[i] == 0) {
            size_t run = 1;
            while (i + run + 4 <= count && run + 4 <= RWT_ZRUN_MAX) {
                uint64_t w;
                memcpy(&w, coeffs + i + run, 8);
                if (w != 0) break;
                run += 4;
            }
            while (i + run < count && coeffs[i + run] == 0 && run < RWT_ZRUN_MAX) {
                run++;
            }
            if (run == 1) {
                tokens[num_tokens++] = 0;
                counts[0]++;
            } else {
                int r = floor_log2_u32((uint32_t)run);
                uint8_t sym = (uint8_t)((RWT_HYB_ZRUN_BASE_I16 - 1u) + (uint32_t)r);
                tokens[num_tokens++] = sym;
                counts[sym]++;
                uint32_t extra = (uint32_t)run - (1u << r);
                bit_acc |= ((uint64_t)extra << bit_cnt);
                bit_cnt += r;
                if (bit_cnt >= 32) {
                    put_u32_le(extra_buf + extra_byte_pos, (uint32_t)bit_acc);
                    extra_byte_pos += 4;
                    bit_acc >>= 32;
                    bit_cnt -= 32;
                }
            }
            i += run;
        } else {
            uint16_t z = zigzag_encode(coeffs[i]);
            if (z < RWT_HYB_DIRECT_MAX) {
                uint8_t sym = (uint8_t)z;
                tokens[num_tokens++] = sym;
                counts[sym]++;
            } else {
                int bl = floor_log2_u32((uint32_t)z);
                uint32_t msb = ((uint32_t)z >> (bl - 1)) & 1u;
                uint8_t sym = (uint8_t)(RWT_HYB_DIRECT_MAX + (uint32_t)(bl - 3) * 2u + msb);
                tokens[num_tokens++] = sym;
                counts[sym]++;
                int eb = bl - 1;
                uint32_t base = (1u << bl) | (msb << eb);
                uint32_t extra = (uint32_t)z - base;
                bit_acc |= ((uint64_t)extra << bit_cnt);
                bit_cnt += eb;
                if (bit_cnt >= 32) {
                    put_u32_le(extra_buf + extra_byte_pos, (uint32_t)bit_acc);
                    extra_byte_pos += 4;
                    bit_acc >>= 32;
                    bit_cnt -= 32;
                }
            }
            i++;
        }
    }
    while (bit_cnt >= 8) {
        extra_buf[extra_byte_pos++] = (uint8_t)(bit_acc & 0xFFu);
        bit_acc >>= 8;
        bit_cnt -= 8;
    }
    if (bit_cnt > 0) {
        extra_buf[extra_byte_pos++] = (uint8_t)(bit_acc & 0xFFu);
    }

    rwt_status_t st = encode_tokens_huff4(
        tokens, num_tokens, extra_buf, extra_byte_pos,
        counts, RWT_ALPHABET, out_buf, out_size);

    if (!use_tls) {
        free(tokens);
        free(extra_buf);
    }
    return st;
}

static inline bool read_bits(
    const uint8_t *buf,
    size_t buf_len,
    size_t *byte_pos,
    uint64_t *bit_acc,
    int *bit_cnt,
    int nbits,
    uint32_t *out)
{
    if (*bit_cnt < nbits) {
        if (buf_len - *byte_pos >= 8u) {
            uint64_t word = get_u64_le(buf + *byte_pos);
            *bit_acc |= (word << *bit_cnt);
            size_t consumed = (size_t)((63 - *bit_cnt) >> 3);
            *byte_pos += consumed;
            *bit_cnt += (int)(consumed << 3);
        } else {
            *bit_acc &= (*bit_cnt == 0) ? 0ULL : ((1ULL << *bit_cnt) - 1ULL);
            while (*bit_cnt <= 55 && *byte_pos < buf_len) {
                *bit_acc |= ((uint64_t)buf[(*byte_pos)++] << *bit_cnt);
                *bit_cnt += 8;
            }
            if (*bit_cnt < nbits) return false;
        }
    }
    *out = (uint32_t)(*bit_acc & ((1ULL << nbits) - 1ULL));
    *bit_acc >>= nbits;
    *bit_cnt -= nbits;
    return true;
}

static inline void refill_bits_64(
    const uint8_t *buf,
    size_t buf_len,
    size_t *byte_pos,
    uint64_t *bit_acc,
    int *bit_cnt)
{
    if (buf_len - *byte_pos >= 8u) {
        uint64_t word = get_u64_le(buf + *byte_pos);
        *bit_acc |= (word << *bit_cnt);
        size_t consumed = (size_t)((63 - *bit_cnt) >> 3);
        *byte_pos += consumed;
        *bit_cnt += (int)(consumed << 3);
    } else {
        *bit_acc &= (*bit_cnt == 0) ? 0ULL : ((1ULL << *bit_cnt) - 1ULL);
        while (*bit_cnt <= 55 && *byte_pos < buf_len) {
            *bit_acc |= ((uint64_t)buf[(*byte_pos)++] << *bit_cnt);
            *bit_cnt += 8;
        }
    }
}

rwt_status_t rwt_entropy_decode_coeffs(
    const uint8_t *in_buf,
    size_t in_size,
    int16_t *out_coeffs,
    size_t count)
{
    if (!in_buf || (count > 0 && !out_coeffs)) return RWT_ERR_INVALID_ARG;
    if (in_size < 1u) return RWT_ERR_CORRUPT;

    if (in_buf[0] == RWT_STREAM_MODE_BLOCK_QR) {
        return decode_block_qr(in_buf, in_size, out_coeffs, count);
    }
    if (in_buf[0] != RWT_STREAM_MODE_HUFF4) return RWT_ERR_CORRUPT;
    if (in_size < RWT_HUFF4_BASE_HEADER_SIZE) return RWT_ERR_CORRUPT;

    uint32_t num_tokens = get_u32_le(in_buf + 1);
    uint32_t extra_len = get_u32_le(in_buf + 5);
    uint8_t num_nonzero = in_buf[9];

    if (count == 0) {
        return (num_tokens == 0) ? RWT_OK : RWT_ERR_CORRUPT;
    }
    if (num_nonzero == 0 || num_nonzero > RWT_ALPHABET) return RWT_ERR_CORRUPT;
    if (num_tokens > count) return RWT_ERR_CORRUPT;

    size_t header_sz = RWT_HUFF4_BASE_HEADER_SIZE + (size_t)num_nonzero * 2u + RWT_LANES * 4u;
    if (header_sz > in_size) return RWT_ERR_CORRUPT;

    uint8_t lens[RWT_ALPHABET];
    memset(lens, 0, sizeof(lens));

    size_t rp = RWT_HUFF4_BASE_HEADER_SIZE;
    uint8_t last_sym = 0;
    bool has_zrun = false;
    if (num_nonzero == 1) {
        uint8_t sym = in_buf[rp++];
        uint8_t lv = in_buf[rp++];
        if (sym >= RWT_ALPHABET || lv != 0u) return RWT_ERR_CORRUPT;
        last_sym = sym;
    } else {
        uint32_t kraft = 0;
        for (uint8_t n = 0; n < num_nonzero; n++) {
            uint8_t sym = in_buf[rp++];
            uint8_t lv = in_buf[rp++];
            if (sym >= RWT_ALPHABET || lv == 0u || lv > RWT_HUFF_MAX_BITS || lens[sym] != 0u) {
                return RWT_ERR_CORRUPT;
            }
            lens[sym] = lv;
            kraft += (1u << (RWT_HUFF_MAX_BITS - lv));
            last_sym = sym;
            if (sym >= RWT_HYB_ZRUN_BASE_I16) has_zrun = true;
        }
        if (kraft != RWT_HUFF_LUT_SIZE) return RWT_ERR_CORRUPT;
    }

    uint32_t lane_bytes[RWT_LANES];
    uint64_t total_lane_bytes = 0;
    for (int l = 0; l < RWT_LANES; l++) {
        lane_bytes[l] = get_u32_le(in_buf + rp);
        rp += 4;
        total_lane_bytes += lane_bytes[l];
    }
    if ((uint64_t)header_sz + total_lane_bytes + (uint64_t)extra_len > (uint64_t)in_size) {
        return RWT_ERR_CORRUPT;
    }

    const uint8_t *lane_ptr[RWT_LANES];
    const uint8_t *lane_end[RWT_LANES];
    const uint8_t *cur = in_buf + rp;
    for (int l = 0; l < RWT_LANES; l++) {
        lane_ptr[l] = cur;
        lane_end[l] = cur + lane_bytes[l];
        cur = lane_end[l];
    }
    const uint8_t *extra_ptr = cur;

    if (num_nonzero == 1) {
        for (int l = 0; l < RWT_LANES; l++) {
            if (lane_bytes[l] != 0u) return RWT_ERR_CORRUPT;
        }
        if (last_sym == 0) {
            if (num_tokens != count) return RWT_ERR_CORRUPT;
            memset(out_coeffs, 0, count * sizeof(int16_t));
            return RWT_OK;
        }
        if (last_sym >= RWT_HYB_ZRUN_BASE_I16) {
            memset(out_coeffs, 0, count * sizeof(int16_t));
            size_t extra_byte_pos = 0;
            uint64_t bit_acc = 0;
            int bit_cnt = 0;
            int r = (int)last_sym - (int)(RWT_HYB_ZRUN_BASE_I16 - 1u);
            size_t out_pos = 0;
            for (uint32_t t = 0; t < num_tokens; t++) {
                uint32_t extra = 0;
                if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, r, &extra)) {
                    return RWT_ERR_CORRUPT;
                }
                uint32_t run = (1u << r) + extra;
                if (run > count - out_pos) return RWT_ERR_CORRUPT;
                out_pos += run;
            }
            return (out_pos == count) ? RWT_OK : RWT_ERR_CORRUPT;
        }
        if (num_tokens != count) return RWT_ERR_CORRUPT;
        int eb = RWT_HYB_EB[last_sym];
        if (eb == 0) {
            int16_t val = RWT_ZIGZAG8[last_sym];
            for (size_t i = 0; i < count; i++) {
                out_coeffs[i] = val;
            }
            return RWT_OK;
        }
        size_t extra_byte_pos = 0;
        uint64_t bit_acc = 0;
        int bit_cnt = 0;
        uint16_t base = (uint16_t)RWT_HYB_BASE[last_sym];
        for (size_t i = 0; i < count; i++) {
            uint32_t extra = 0;
            if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, eb, &extra)) {
                return RWT_ERR_CORRUPT;
            }
            uint16_t z = (uint16_t)(base + extra);
            out_coeffs[i] = zigzag_decode(z);
        }
        return RWT_OK;
    }

    uint16_t lut[RWT_HUFF_LUT_SIZE];
    huff_build_decode_lut(lens, RWT_ALPHABET, lut);

    if (has_zrun) {
        memset(out_coeffs, 0, count * sizeof(int16_t));
    }

    size_t extra_byte_pos = 0;
    uint64_t bit_acc = 0;
    int bit_cnt = 0;
    size_t out_pos = 0;
    uint32_t t = 0;

    const uint8_t *p0 = lane_ptr[0], *p1 = lane_ptr[1], *p2 = lane_ptr[2], *p3 = lane_ptr[3];
    const uint8_t *end0 = lane_end[0], *end1 = lane_end[1], *end2 = lane_end[2], *end3 = lane_end[3];
    uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int cnt0 = 0, cnt1 = 0, cnt2 = 0, cnt3 = 0;
    uint8_t sym_buf[RWT_HUFF_SYM_BATCH];

    while (t + 4 <= num_tokens) {
        uint32_t chunk = num_tokens - t;
        if (chunk > RWT_HUFF_SYM_BATCH) chunk = RWT_HUFF_SYM_BATCH;
        chunk &= ~3u;

        uint32_t k = 0;
        size_t min_b = (size_t)(end0 - p0);
        size_t b1 = (size_t)(end1 - p1); if (b1 < min_b) min_b = b1;
        size_t b2 = (size_t)(end2 - p2); if (b2 < min_b) min_b = b2;
        size_t b3 = (size_t)(end3 - p3); if (b3 < min_b) min_b = b3;

        uint32_t max_steps16 = chunk >> 4;
        uint32_t safe_steps16 = 0;
        if (min_b >= 8u) {
            size_t s = (min_b - 8u) / 7u + 1u;
            safe_steps16 = (s > (size_t)max_steps16) ? max_steps16 : (uint32_t)s;
        }
        uint32_t safe_chunk = safe_steps16 << 4;

        for (; k < safe_chunk; k += 16) {
            acc0 |= get_u64_le(p0) << cnt0; int adv0 = (63 - cnt0) >> 3; p0 += adv0; cnt0 += adv0 << 3;
            acc1 |= get_u64_le(p1) << cnt1; int adv1 = (63 - cnt1) >> 3; p1 += adv1; cnt1 += adv1 << 3;
            acc2 |= get_u64_le(p2) << cnt2; int adv2 = (63 - cnt2) >> 3; p2 += adv2; cnt2 += adv2 << 3;
            acc3 |= get_u64_le(p3) << cnt3; int adv3 = (63 - cnt3) >> 3; p3 += adv3; cnt3 += adv3 << 3;

            uint16_t e0, e1, e2, e3;
            int l0, l1, l2, l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 0] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 1] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 2] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 3] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 4] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 5] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 6] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 7] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 8] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 9] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 10] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 11] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 12] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 13] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 14] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 15] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;
        }
        while (k < chunk) {
            if (!huff_decode_one(lut, &p0, end0, &acc0, &cnt0, &sym_buf[k + 0]) ||
                !huff_decode_one(lut, &p1, end1, &acc1, &cnt1, &sym_buf[k + 1]) ||
                !huff_decode_one(lut, &p2, end2, &acc2, &cnt2, &sym_buf[k + 2]) ||
                !huff_decode_one(lut, &p3, end3, &acc3, &cnt3, &sym_buf[k + 3])) {
                return RWT_ERR_CORRUPT;
            }
            k += 4;
        }

        size_t ep = extra_byte_pos;
        uint64_t bacc = bit_acc;
        int bcnt = bit_cnt;
        if (!has_zrun) {
            if (RWT_UNLIKELY((size_t)chunk > count - out_pos)) return RWT_ERR_CORRUPT;
            for (uint32_t j = 0; j < chunk; j += 4) {
                uint8_t a0 = sym_buf[j + 0];
                uint8_t a1 = sym_buf[j + 1];
                uint8_t a2 = sym_buf[j + 2];
                uint8_t a3 = sym_buf[j + 3];

                int eb0 = RWT_TOK_EB[a0];
                int eb1 = RWT_TOK_EB[a1];
                int eb2 = RWT_TOK_EB[a2];
                int eb3 = RWT_TOK_EB[a3];
                int sh1 = eb0;
                int sh2 = sh1 + eb1;
                int sh3 = sh2 + eb2;
                int tot = sh3 + eb3;

                if (RWT_UNLIKELY(bcnt < tot)) {
                    if (RWT_LIKELY(extra_len - ep >= 8u)) {
                        bacc |= get_u64_le(extra_ptr + ep) << bcnt;
                        size_t adv = (size_t)((63 - bcnt) >> 3);
                        ep += adv;
                        bcnt += (int)(adv << 3);
                    } else {
                        bacc &= (bcnt == 0) ? 0ULL : ((1ULL << bcnt) - 1ULL);
                        while (bcnt <= 55 && ep < extra_len) {
                            bacc |= ((uint64_t)extra_ptr[ep++] << bcnt);
                            bcnt += 8;
                        }
                        if (RWT_UNLIKELY(bcnt < tot)) return RWT_ERR_CORRUPT;
                    }
                }

                uint64_t bits = bacc;
                uint16_t z0 = (uint16_t)(RWT_TOK_BASE[a0] + (uint32_t)(bits & RWT_BIT_MASK[eb0]));
                uint16_t z1 = (uint16_t)(RWT_TOK_BASE[a1] + (uint32_t)((bits >> sh1) & RWT_BIT_MASK[eb1]));
                uint16_t z2 = (uint16_t)(RWT_TOK_BASE[a2] + (uint32_t)((bits >> sh2) & RWT_BIT_MASK[eb2]));
                uint16_t z3 = (uint16_t)(RWT_TOK_BASE[a3] + (uint32_t)((bits >> sh3) & RWT_BIT_MASK[eb3]));
                bacc = bits >> tot;
                bcnt -= tot;

                out_coeffs[out_pos + 0] = zigzag_decode(z0);
                out_coeffs[out_pos + 1] = zigzag_decode(z1);
                out_coeffs[out_pos + 2] = zigzag_decode(z2);
                out_coeffs[out_pos + 3] = zigzag_decode(z3);
                out_pos += 4;
            }
        } else {
            for (uint32_t j = 0; j < chunk; j += 4) {
                uint8_t a0 = sym_buf[j + 0];
                uint8_t a1 = sym_buf[j + 1];
                uint8_t a2 = sym_buf[j + 2];
                uint8_t a3 = sym_buf[j + 3];

                int eb0 = RWT_TOK_EB[a0];
                int eb1 = RWT_TOK_EB[a1];
                int eb2 = RWT_TOK_EB[a2];
                int eb3 = RWT_TOK_EB[a3];
                int sh1 = eb0;
                int sh2 = sh1 + eb1;
                int sh3 = sh2 + eb2;
                int tot = sh3 + eb3;

                if (RWT_UNLIKELY(bcnt < tot)) {
                    if (RWT_LIKELY(extra_len - ep >= 8u)) {
                        bacc |= get_u64_le(extra_ptr + ep) << bcnt;
                        size_t adv = (size_t)((63 - bcnt) >> 3);
                        ep += adv;
                        bcnt += (int)(adv << 3);
                    } else {
                        bacc &= (bcnt == 0) ? 0ULL : ((1ULL << bcnt) - 1ULL);
                        while (bcnt <= 55 && ep < extra_len) {
                            bacc |= ((uint64_t)extra_ptr[ep++] << bcnt);
                            bcnt += 8;
                        }
                        if (RWT_UNLIKELY(bcnt < tot)) return RWT_ERR_CORRUPT;
                    }
                }

                uint64_t bits = bacc;
                uint32_t v0 = RWT_TOK_BASE[a0] + (uint32_t)(bits & RWT_BIT_MASK[eb0]);
                uint32_t v1 = RWT_TOK_BASE[a1] + (uint32_t)((bits >> sh1) & RWT_BIT_MASK[eb1]);
                uint32_t v2 = RWT_TOK_BASE[a2] + (uint32_t)((bits >> sh2) & RWT_BIT_MASK[eb2]);
                uint32_t v3 = RWT_TOK_BASE[a3] + (uint32_t)((bits >> sh3) & RWT_BIT_MASK[eb3]);
                bacc = bits >> tot;
                bcnt -= tot;

                uint32_t s0 = (a0 < RWT_HYB_ZRUN_BASE_I16) ? 1u : v0;
                uint32_t s1 = (a1 < RWT_HYB_ZRUN_BASE_I16) ? 1u : v1;
                uint32_t s2 = (a2 < RWT_HYB_ZRUN_BASE_I16) ? 1u : v2;
                uint32_t s3 = (a3 < RWT_HYB_ZRUN_BASE_I16) ? 1u : v3;

                uint32_t total_step = s0 + s1 + s2 + s3;
                if (RWT_UNLIKELY((size_t)total_step > count - out_pos)) return RWT_ERR_CORRUPT;

                uint16_t m0 = (uint16_t)(0u - (uint32_t)(a0 < RWT_HYB_ZRUN_BASE_I16));
                uint16_t m1 = (uint16_t)(0u - (uint32_t)(a1 < RWT_HYB_ZRUN_BASE_I16));
                uint16_t m2 = (uint16_t)(0u - (uint32_t)(a2 < RWT_HYB_ZRUN_BASE_I16));
                uint16_t m3 = (uint16_t)(0u - (uint32_t)(a3 < RWT_HYB_ZRUN_BASE_I16));

                int16_t d0 = (int16_t)((uint16_t)zigzag_decode((uint16_t)v0) & m0);
                int16_t d1 = (int16_t)((uint16_t)zigzag_decode((uint16_t)v1) & m1);
                int16_t d2 = (int16_t)((uint16_t)zigzag_decode((uint16_t)v2) & m2);
                int16_t d3 = (int16_t)((uint16_t)zigzag_decode((uint16_t)v3) & m3);

                out_coeffs[out_pos] = d0; out_pos += s0;
                out_coeffs[out_pos] = d1; out_pos += s1;
                out_coeffs[out_pos] = d2; out_pos += s2;
                out_coeffs[out_pos] = d3; out_pos += s3;
            }
        }
        extra_byte_pos = ep;
        bit_acc = bacc;
        bit_cnt = bcnt;
        t += chunk;
    }

    lane_ptr[0] = p0; lane_ptr[1] = p1; lane_ptr[2] = p2; lane_ptr[3] = p3;
    uint64_t lane_acc[RWT_LANES] = {acc0, acc1, acc2, acc3};
    int lane_cnt[RWT_LANES] = {cnt0, cnt1, cnt2, cnt3};

    for (; t < num_tokens; t++) {
        uint32_t lane = t & (RWT_LANES - 1u);
        uint8_t sym = 0;
        if (!huff_decode_one(lut, &lane_ptr[lane], lane_end[lane], &lane_acc[lane], &lane_cnt[lane], &sym)) {
            return RWT_ERR_CORRUPT;
        }

        if (sym < RWT_HYB_ZRUN_BASE_I16) {
            if (out_pos >= count) return RWT_ERR_CORRUPT;
            int eb = RWT_HYB_EB[sym];
            uint16_t z = (uint16_t)RWT_HYB_BASE[sym];
            if (eb > 0) {
                uint32_t extra = 0;
                if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, eb, &extra)) {
                    return RWT_ERR_CORRUPT;
                }
                z = (uint16_t)(z + extra);
            }
            out_coeffs[out_pos++] = zigzag_decode(z);
        } else {
            int r = (int)sym - (int)(RWT_HYB_ZRUN_BASE_I16 - 1u);
            uint32_t extra = 0;
            if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, r, &extra)) {
                return RWT_ERR_CORRUPT;
            }
            uint32_t run = (1u << r) + extra;
            if (run > count - out_pos) return RWT_ERR_CORRUPT;
            out_pos += run;
        }
    }

    if (out_pos != count) return RWT_ERR_CORRUPT;
    for (int l = 0; l < RWT_LANES; l++) {
        if (lane_ptr[l] != lane_end[l] || lane_cnt[l] > 7) {
            return RWT_ERR_CORRUPT;
        }
        if (lane_cnt[l] > 0 && (lane_acc[l] & ((1ULL << lane_cnt[l]) - 1ULL)) != 0ULL) {
            return RWT_ERR_CORRUPT;
        }
    }
    return RWT_OK;
}

/* === Public 32-bit High-Bit-Depth Coefficient Entropy API (SPEC §3, §4) === */

rwt_status_t rwt_entropy_encode_coeffs_i32(
    const int32_t *coeffs,
    size_t count,
    uint8_t **out_buf,
    size_t *out_size)
{
    if (!out_buf || !out_size) return RWT_ERR_INVALID_ARG;
    if (count > 0 && !coeffs) return RWT_ERR_INVALID_ARG;
    if (count > (size_t)RWT_ENTROPY_MAX_COUNT) return RWT_ERR_UNSUPPORTED;

    if (count == 0) {
        uint8_t *buf = (uint8_t *)calloc(1, RWT_HUFF4_BASE_HEADER_SIZE);
        if (!buf) return RWT_ERR_OOM;
        buf[0] = RWT_STREAM_MODE_HUFF4;
        *out_buf = buf;
        *out_size = RWT_HUFF4_BASE_HEADER_SIZE;
        return RWT_OK;
    }

    bool use_tls = (count <= RWT_ENTROPY_TLS_MAX_COUNT);
    uint8_t *tokens = use_tls ? tls_tokens : (uint8_t *)malloc(count);
    size_t extra_cap = count * 3 + 16;
    uint8_t *extra_buf = use_tls ? tls_extra_buf : (uint8_t *)malloc(extra_cap);
    if (!tokens || !extra_buf) {
        if (!use_tls) {
            free(tokens);
            free(extra_buf);
        }
        return RWT_ERR_OOM;
    }

    uint32_t counts[RWT_ALPHABET_HBD];
    memset(counts, 0, sizeof(counts));

    size_t num_tokens = 0;
    size_t extra_byte_pos = 0;
    uint64_t bit_acc = 0;
    int bit_cnt = 0;

    size_t i = 0;
    while (i < count) {
        if (coeffs[i] == 0) {
            size_t run = 1;
            while (i + run + 2 <= count && run + 2 <= RWT_ZRUN_MAX) {
                uint64_t w;
                memcpy(&w, coeffs + i + run, 8);
                if (w != 0) break;
                run += 2;
            }
            while (i + run < count && coeffs[i + run] == 0 && run < RWT_ZRUN_MAX) {
                run++;
            }
            if (run == 1) {
                tokens[num_tokens++] = 0;
                counts[0]++;
            } else {
                int r = floor_log2_u32((uint32_t)run);
                uint8_t sym = (uint8_t)((RWT_HYB_ZRUN_BASE_I32 - 1u) + (uint32_t)r);
                tokens[num_tokens++] = sym;
                counts[sym]++;
                uint32_t rem = (uint32_t)run - (1u << r);
                bit_acc |= ((uint64_t)rem << bit_cnt);
                bit_cnt += r;
                if (bit_cnt >= 32) {
                    put_u32_le(extra_buf + extra_byte_pos, (uint32_t)bit_acc);
                    extra_byte_pos += 4;
                    bit_acc >>= 32;
                    bit_cnt -= 32;
                }
            }
            i += run;
        } else {
            int32_t v = coeffs[i];
            if (v < RWT_HBD_COEFF_MIN || v > RWT_HBD_COEFF_MAX) {
                if (!use_tls) {
                    free(tokens);
                    free(extra_buf);
                }
                return RWT_ERR_UNSUPPORTED;
            }
            uint32_t z = zigzag_encode_i32(v);
            if (z < RWT_HYB_DIRECT_MAX) {
                uint8_t sym = (uint8_t)z;
                tokens[num_tokens++] = sym;
                counts[sym]++;
            } else {
                int bl = floor_log2_u32(z);
                uint32_t msb = (z >> (bl - 1)) & 1u;
                uint8_t sym = (uint8_t)(RWT_HYB_DIRECT_MAX + (uint32_t)(bl - 3) * 2u + msb);
                tokens[num_tokens++] = sym;
                counts[sym]++;
                int eb = bl - 1;
                uint32_t base = (1u << bl) | (msb << eb);
                uint32_t rem = z - base;
                bit_acc |= ((uint64_t)rem << bit_cnt);
                bit_cnt += eb;
                if (bit_cnt >= 32) {
                    put_u32_le(extra_buf + extra_byte_pos, (uint32_t)bit_acc);
                    extra_byte_pos += 4;
                    bit_acc >>= 32;
                    bit_cnt -= 32;
                }
            }
            i++;
        }
    }
    while (bit_cnt >= 8) {
        extra_buf[extra_byte_pos++] = (uint8_t)(bit_acc & 0xFFu);
        bit_acc >>= 8;
        bit_cnt -= 8;
    }
    if (bit_cnt > 0) {
        extra_buf[extra_byte_pos++] = (uint8_t)(bit_acc & 0xFFu);
    }

    rwt_status_t st = encode_tokens_huff4(
        tokens, num_tokens, extra_buf, extra_byte_pos,
        counts, RWT_ALPHABET_HBD, out_buf, out_size);

    if (!use_tls) {
        free(tokens);
        free(extra_buf);
    }
    return st;
}

rwt_status_t rwt_entropy_decode_coeffs_i32(
    const uint8_t *in_buf,
    size_t in_size,
    int32_t *out_coeffs,
    size_t count)
{
    if (!in_buf || (count > 0 && !out_coeffs)) return RWT_ERR_INVALID_ARG;
    if (in_size < RWT_HUFF4_BASE_HEADER_SIZE) return RWT_ERR_CORRUPT;

    if (in_buf[0] != RWT_STREAM_MODE_HUFF4) return RWT_ERR_CORRUPT;

    uint32_t num_tokens = get_u32_le(in_buf + 1);
    uint32_t extra_len = get_u32_le(in_buf + 5);
    uint8_t num_nonzero = in_buf[9];

    if (count == 0) {
        return (num_tokens == 0) ? RWT_OK : RWT_ERR_CORRUPT;
    }
    if (num_nonzero == 0 || num_nonzero > RWT_ALPHABET_HBD) return RWT_ERR_CORRUPT;
    if (num_tokens > count) return RWT_ERR_CORRUPT;

    size_t header_sz = RWT_HUFF4_BASE_HEADER_SIZE + (size_t)num_nonzero * 2u + RWT_LANES * 4u;
    if (header_sz > in_size) return RWT_ERR_CORRUPT;

    uint8_t lens[RWT_ALPHABET_HBD];
    memset(lens, 0, sizeof(lens));

    size_t rp = RWT_HUFF4_BASE_HEADER_SIZE;
    uint8_t last_sym = 0;
    bool has_zrun = false;
    if (num_nonzero == 1) {
        uint8_t sym = in_buf[rp++];
        uint8_t lv = in_buf[rp++];
        if (sym >= RWT_ALPHABET_HBD || lv != 0u) return RWT_ERR_CORRUPT;
        last_sym = sym;
    } else {
        uint32_t kraft = 0;
        for (uint8_t n = 0; n < num_nonzero; n++) {
            uint8_t sym = in_buf[rp++];
            uint8_t lv = in_buf[rp++];
            if (sym >= RWT_ALPHABET_HBD || lv == 0u || lv > RWT_HUFF_MAX_BITS || lens[sym] != 0u) {
                return RWT_ERR_CORRUPT;
            }
            lens[sym] = lv;
            kraft += (1u << (RWT_HUFF_MAX_BITS - lv));
            last_sym = sym;
            if (sym >= RWT_HYB_ZRUN_BASE_I32) has_zrun = true;
        }
        if (kraft != RWT_HUFF_LUT_SIZE) return RWT_ERR_CORRUPT;
    }

    uint32_t lane_bytes[RWT_LANES];
    uint64_t total_lane_bytes = 0;
    for (int l = 0; l < RWT_LANES; l++) {
        lane_bytes[l] = get_u32_le(in_buf + rp);
        rp += 4;
        total_lane_bytes += lane_bytes[l];
    }
    if ((uint64_t)header_sz + total_lane_bytes + (uint64_t)extra_len > (uint64_t)in_size) {
        return RWT_ERR_CORRUPT;
    }

    const uint8_t *lane_ptr[RWT_LANES];
    const uint8_t *lane_end[RWT_LANES];
    const uint8_t *cur = in_buf + rp;
    for (int l = 0; l < RWT_LANES; l++) {
        lane_ptr[l] = cur;
        lane_end[l] = cur + lane_bytes[l];
        cur = lane_end[l];
    }
    const uint8_t *extra_ptr = cur;

    if (num_nonzero == 1) {
        for (int l = 0; l < RWT_LANES; l++) {
            if (lane_bytes[l] != 0u) return RWT_ERR_CORRUPT;
        }
        if (last_sym == 0) {
            if (num_tokens != count) return RWT_ERR_CORRUPT;
            memset(out_coeffs, 0, count * sizeof(int32_t));
            return RWT_OK;
        }
        if (last_sym >= RWT_HYB_ZRUN_BASE_I32) {
            memset(out_coeffs, 0, count * sizeof(int32_t));
            size_t extra_byte_pos = 0;
            uint64_t bit_acc = 0;
            int bit_cnt = 0;
            int r = (int)last_sym - (int)(RWT_HYB_ZRUN_BASE_I32 - 1u);
            size_t out_pos = 0;
            for (uint32_t t = 0; t < num_tokens; t++) {
                uint32_t extra = 0;
                if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, r, &extra)) {
                    return RWT_ERR_CORRUPT;
                }
                uint32_t run = (1u << r) + extra;
                if (run > count - out_pos) return RWT_ERR_CORRUPT;
                out_pos += run;
            }
            return (out_pos == count) ? RWT_OK : RWT_ERR_CORRUPT;
        }
        if (num_tokens != count) return RWT_ERR_CORRUPT;
        int eb = RWT_HYB_EB[last_sym];
        if (eb == 0) {
            int32_t val = (int32_t)RWT_ZIGZAG8[last_sym];
            for (size_t i = 0; i < count; i++) {
                out_coeffs[i] = val;
            }
            return RWT_OK;
        }
        size_t extra_byte_pos = 0;
        uint64_t bit_acc = 0;
        int bit_cnt = 0;
        uint32_t base = RWT_HYB_BASE[last_sym];
        for (size_t i = 0; i < count; i++) {
            uint32_t extra = 0;
            if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, eb, &extra)) {
                return RWT_ERR_CORRUPT;
            }
            uint32_t z = base + extra;
            out_coeffs[i] = zigzag_decode_i32(z);
        }
        return RWT_OK;
    }

    uint16_t lut[RWT_HUFF_LUT_SIZE];
    huff_build_decode_lut(lens, RWT_ALPHABET_HBD, lut);

    if (has_zrun) {
        memset(out_coeffs, 0, count * sizeof(int32_t));
    }

    size_t extra_byte_pos = 0;
    uint64_t bit_acc = 0;
    int bit_cnt = 0;
    size_t out_pos = 0;
    uint32_t t = 0;

    const uint8_t *p0 = lane_ptr[0], *p1 = lane_ptr[1], *p2 = lane_ptr[2], *p3 = lane_ptr[3];
    const uint8_t *end0 = lane_end[0], *end1 = lane_end[1], *end2 = lane_end[2], *end3 = lane_end[3];
    uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int cnt0 = 0, cnt1 = 0, cnt2 = 0, cnt3 = 0;
    uint8_t sym_buf[RWT_HUFF_SYM_BATCH];

    while (t + 4 <= num_tokens) {
        uint32_t chunk = num_tokens - t;
        if (chunk > RWT_HUFF_SYM_BATCH) chunk = RWT_HUFF_SYM_BATCH;
        chunk &= ~3u;

        uint32_t k = 0;
        size_t min_b = (size_t)(end0 - p0);
        size_t b1 = (size_t)(end1 - p1); if (b1 < min_b) min_b = b1;
        size_t b2 = (size_t)(end2 - p2); if (b2 < min_b) min_b = b2;
        size_t b3 = (size_t)(end3 - p3); if (b3 < min_b) min_b = b3;

        uint32_t max_steps16 = chunk >> 4;
        uint32_t safe_steps16 = 0;
        if (min_b >= 8u) {
            size_t s = (min_b - 8u) / 7u + 1u;
            safe_steps16 = (s > (size_t)max_steps16) ? max_steps16 : (uint32_t)s;
        }
        uint32_t safe_chunk = safe_steps16 << 4;

        for (; k < safe_chunk; k += 16) {
            acc0 |= get_u64_le(p0) << cnt0; int adv0 = (63 - cnt0) >> 3; p0 += adv0; cnt0 += adv0 << 3;
            acc1 |= get_u64_le(p1) << cnt1; int adv1 = (63 - cnt1) >> 3; p1 += adv1; cnt1 += adv1 << 3;
            acc2 |= get_u64_le(p2) << cnt2; int adv2 = (63 - cnt2) >> 3; p2 += adv2; cnt2 += adv2 << 3;
            acc3 |= get_u64_le(p3) << cnt3; int adv3 = (63 - cnt3) >> 3; p3 += adv3; cnt3 += adv3 << 3;

            uint16_t e0, e1, e2, e3;
            int l0, l1, l2, l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 0] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 1] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 2] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 3] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 4] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 5] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 6] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 7] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 8] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 9] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 10] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 11] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;

            e0 = lut[acc0 & RWT_HUFF_LUT_MASK]; sym_buf[k + 12] = (uint8_t)(e0 >> 8); l0 = (int)(e0 & RWT_HUFF_LUT_LEN_MASK); acc0 >>= l0; cnt0 -= l0;
            e1 = lut[acc1 & RWT_HUFF_LUT_MASK]; sym_buf[k + 13] = (uint8_t)(e1 >> 8); l1 = (int)(e1 & RWT_HUFF_LUT_LEN_MASK); acc1 >>= l1; cnt1 -= l1;
            e2 = lut[acc2 & RWT_HUFF_LUT_MASK]; sym_buf[k + 14] = (uint8_t)(e2 >> 8); l2 = (int)(e2 & RWT_HUFF_LUT_LEN_MASK); acc2 >>= l2; cnt2 -= l2;
            e3 = lut[acc3 & RWT_HUFF_LUT_MASK]; sym_buf[k + 15] = (uint8_t)(e3 >> 8); l3 = (int)(e3 & RWT_HUFF_LUT_LEN_MASK); acc3 >>= l3; cnt3 -= l3;
        }
        while (k < chunk) {
            if (!huff_decode_one(lut, &p0, end0, &acc0, &cnt0, &sym_buf[k + 0]) ||
                !huff_decode_one(lut, &p1, end1, &acc1, &cnt1, &sym_buf[k + 1]) ||
                !huff_decode_one(lut, &p2, end2, &acc2, &cnt2, &sym_buf[k + 2]) ||
                !huff_decode_one(lut, &p3, end3, &acc3, &cnt3, &sym_buf[k + 3])) {
                return RWT_ERR_CORRUPT;
            }
            k += 4;
        }

        uint32_t j = 0;
        while (j + 4 <= chunk) {
            uint8_t a0 = sym_buf[j + 0];
            uint8_t a1 = sym_buf[j + 1];
            uint8_t a2 = sym_buf[j + 2];
            uint8_t a3 = sym_buf[j + 3];

            if (RWT_LIKELY(((a0 | a1 | a2 | a3) < RWT_HYB_DIRECT_MAX) && count - out_pos >= 4u)) {
                out_coeffs[out_pos + 0] = (int32_t)RWT_ZIGZAG8[a0];
                out_coeffs[out_pos + 1] = (int32_t)RWT_ZIGZAG8[a1];
                out_coeffs[out_pos + 2] = (int32_t)RWT_ZIGZAG8[a2];
                out_coeffs[out_pos + 3] = (int32_t)RWT_ZIGZAG8[a3];
                out_pos += 4;
                j += 4;
                continue;
            }
            if (RWT_LIKELY(a0 < RWT_HYB_ZRUN_BASE_I32 && a1 < RWT_HYB_ZRUN_BASE_I32 &&
                           a2 < RWT_HYB_ZRUN_BASE_I32 && a3 < RWT_HYB_ZRUN_BASE_I32 &&
                           count - out_pos >= 4u)) {
                int eb0 = RWT_HYB_EB[a0];
                int eb1 = RWT_HYB_EB[a1];
                int eb2 = RWT_HYB_EB[a2];
                int eb3 = RWT_HYB_EB[a3];
                int sh1 = eb0;
                int sh2 = sh1 + eb1;
                int sh3 = sh2 + eb2;
                int tot = sh3 + eb3;
                if (RWT_LIKELY(tot <= 56)) {
                    if (bit_cnt < tot) {
                        refill_bits_64(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt);
                    }
                    if (RWT_LIKELY(bit_cnt >= tot)) {
                        uint64_t bits = bit_acc;
                        uint32_t z0 = RWT_HYB_BASE[a0] + (uint32_t)(bits & RWT_BIT_MASK[eb0]);
                        uint32_t z1 = RWT_HYB_BASE[a1] + (uint32_t)((bits >> sh1) & RWT_BIT_MASK[eb1]);
                        uint32_t z2 = RWT_HYB_BASE[a2] + (uint32_t)((bits >> sh2) & RWT_BIT_MASK[eb2]);
                        uint32_t z3 = RWT_HYB_BASE[a3] + (uint32_t)((bits >> sh3) & RWT_BIT_MASK[eb3]);
                        bit_acc = bits >> tot;
                        bit_cnt -= tot;

                        out_coeffs[out_pos + 0] = zigzag_decode_i32(z0);
                        out_coeffs[out_pos + 1] = zigzag_decode_i32(z1);
                        out_coeffs[out_pos + 2] = zigzag_decode_i32(z2);
                        out_coeffs[out_pos + 3] = zigzag_decode_i32(z3);
                        out_pos += 4;
                        j += 4;
                        continue;
                    }
                }
            }
            for (int u = 0; u < 4; u++, j++) {
                uint8_t sym = sym_buf[j];
                if (sym < RWT_HYB_ZRUN_BASE_I32) {
                    if (out_pos >= count) return RWT_ERR_CORRUPT;
                    int eb = RWT_HYB_EB[sym];
                    uint32_t z = RWT_HYB_BASE[sym];
                    if (eb > 0) {
                        uint32_t extra = 0;
                        if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, eb, &extra)) {
                            return RWT_ERR_CORRUPT;
                        }
                        z += extra;
                    }
                    out_coeffs[out_pos++] = zigzag_decode_i32(z);
                } else {
                    int r = (int)sym - (int)(RWT_HYB_ZRUN_BASE_I32 - 1u);
                    uint32_t extra = 0;
                    if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, r, &extra)) {
                        return RWT_ERR_CORRUPT;
                    }
                    uint32_t run = (1u << r) + extra;
                    if (run > count - out_pos) return RWT_ERR_CORRUPT;
                    out_pos += run;
                }
            }
        }
        t += chunk;
    }

    lane_ptr[0] = p0; lane_ptr[1] = p1; lane_ptr[2] = p2; lane_ptr[3] = p3;
    uint64_t lane_acc[RWT_LANES] = {acc0, acc1, acc2, acc3};
    int lane_cnt[RWT_LANES] = {cnt0, cnt1, cnt2, cnt3};

    for (; t < num_tokens; t++) {
        uint32_t lane = t & (RWT_LANES - 1u);
        uint8_t sym = 0;
        if (!huff_decode_one(lut, &lane_ptr[lane], lane_end[lane], &lane_acc[lane], &lane_cnt[lane], &sym)) {
            return RWT_ERR_CORRUPT;
        }

        if (sym < RWT_HYB_ZRUN_BASE_I32) {
            if (out_pos >= count) return RWT_ERR_CORRUPT;
            int eb = RWT_HYB_EB[sym];
            uint32_t z = RWT_HYB_BASE[sym];
            if (eb > 0) {
                uint32_t extra = 0;
                if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, eb, &extra)) {
                    return RWT_ERR_CORRUPT;
                }
                z += extra;
            }
            out_coeffs[out_pos++] = zigzag_decode_i32(z);
        } else {
            int r = (int)sym - (int)(RWT_HYB_ZRUN_BASE_I32 - 1u);
            uint32_t extra = 0;
            if (!read_bits(extra_ptr, extra_len, &extra_byte_pos, &bit_acc, &bit_cnt, r, &extra)) {
                return RWT_ERR_CORRUPT;
            }
            uint32_t run = (1u << r) + extra;
            if (run > count - out_pos) return RWT_ERR_CORRUPT;
            out_pos += run;
        }
    }

    if (out_pos != count) return RWT_ERR_CORRUPT;
    for (int l = 0; l < RWT_LANES; l++) {
        if (lane_ptr[l] != lane_end[l] || lane_cnt[l] > 7) {
            return RWT_ERR_CORRUPT;
        }
        if (lane_cnt[l] > 0 && (lane_acc[l] & ((1ULL << lane_cnt[l]) - 1ULL)) != 0ULL) {
            return RWT_ERR_CORRUPT;
        }
    }
    return RWT_OK;
}
