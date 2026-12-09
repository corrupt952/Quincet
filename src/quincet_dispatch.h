/* SPDX-License-Identifier: Apache-2.0 OR MIT */
#ifndef QUINCET_DISPATCH_H
#define QUINCET_DISPATCH_H

#include "quincet.h"

typedef struct {
    const char *backend;
    void (*init)(void);
    size_t (*max_compressed_size)(int, int, int, int);
    int (*get_info)(const uint8_t *, size_t, QuincetInfo *);
    size_t (*encode)(const uint8_t *, int, int, int, int, uint8_t *, size_t, QuincetStats *);
    int (*decode)(const uint8_t *, size_t, uint8_t *, size_t);
    int (*decode_tile)(const uint8_t *, size_t, int, int, uint8_t *);
    int (*decode_crop)(const uint8_t *, size_t, int, int, int, int, uint8_t *);
} QncCodec;

extern const QncCodec qnc_baseline;
extern const QncCodec qnc_avx2;
const QncCodec *qnc_select_codec(void);

#ifdef QUINCET_IMPLEMENTATION
#if QUINCET_USE_AVX2
#define QNC_BACKEND "AVX2"
#elif QUINCET_USE_BMI2
#define QNC_BACKEND "BMI2"
#elif QUINCET_USE_NEON
#define QNC_BACKEND "ARM64-NEON"
#else
#define QNC_BACKEND "SCALAR"
#endif
#define QNC_CODEC_INITIALIZER { QNC_BACKEND, quincet_init, quincet_max_compressed_size, quincet_get_info, \
                                quincet_encode, quincet_decode, quincet_decode_tile, quincet_decode_crop }
#endif

#endif
